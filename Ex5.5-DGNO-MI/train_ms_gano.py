"""Train one eight-stage MS-GaNO on independently paired inputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from common import ROOT, configuration, prepare_inputs, Quadrature, write_csv
from model import MIONet
from galerkin import train_projection, prepare, errors
from spectral_reference import solve


def residual_loss(m, x, metric, load, pts, dual):
    """Negative mean weak residual divided by each basis energy norm."""
    b = m.features(x)
    v, g = m.trunk.spatial(pts)
    norm = ((b @ g.T) * metric).norm(dim=1)
    score = load @ v
    if dual is not None:
        score = score - dual @ g
    return -((b * score).sum(1) / norm).mean()


def optimize_graph(m, x, metric, load, pts, dual, c, steps):
    if steps < 6:
        raise ValueError("CUDA graph training requires at least six steps.")
    dev = x.device
    lr = torch.tensor(c.lr, device=dev)
    rate = lr.clone()
    opt = torch.optim.Adam(
        m.parameters(), lr=rate, fused=dev.type == "cuda", capturable=dev.type == "cuda"
    )

    def loss():
        idx = torch.randint(len(x), (c.batch,), device=dev)
        return residual_loss(
            m, x[idx], metric[idx], load[idx], pts, None if dual is None else dual[idx]
        )

    # Keep this positive scale fixed throughout the stage.
    scale = loss().detach().abs().clamp_min(1e-10)

    def step():
        opt.zero_grad(set_to_none=True)
        l = loss()
        (l / scale).backward()
        opt.step()
        return l

    if dev.type == "cpu":
        for it in range(steps):
            if it >= 5:
                rate.copy_(lr * (0.5 + 0.5 * np.cos(np.pi * it / steps)))
            last = step()
        return last.item()
    # Standard fused Adam, capture for lower CUDA launch overhead.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        last = step()
    for it in range(5, steps):
        rate.copy_(lr * (0.5 + 0.5 * np.cos(np.pi * it / steps)))
        graph.replay()
    return last.item()


def refine(m, x, metric, load, pts, dual, c):
    """L-BFGS on the complete training set, with chunked gradient accumulation."""
    opt = torch.optim.LBFGS(
        m.parameters(), max_iter=c.lbfgs_steps, history_size=10, line_search_fn="strong_wolfe"
    )

    def objective(backward):
        total = x.new_zeros(())
        for start in range(0, len(x), c.batch):
            part = slice(start, start + c.batch)
            loss = residual_loss(
                m, x[part], metric[part], load[part], pts, None if dual is None else dual[part]
            )
            term = loss * (len(x[part]) / len(x))
            total += term.detach()
            if backward:
                (term / scale).backward()
        return total

    with torch.no_grad():
        scale = objective(False).abs().clamp_min(1e-10)

    def closure():
        opt.zero_grad(set_to_none=True)
        return objective(True) / scale

    opt.step(closure)
    with torch.no_grad():
        return objective(False).item()


def train(c, out, device, pair, inputs):
    torch.manual_seed(c.seed)
    torch.set_num_threads(4)
    x = inputs.to(device)
    q = Quadrature(c.train_grid, *pair, "cpu")
    q.points = q.points.to(device)
    metric = q.metric.float().to(device)
    load = q.weighted_rho.float().to(device)
    bases = []
    # Commit after a complete stage. A partial stage can be replayed from
    # the preceding RNG snapshot, since each new stage has a fresh Adam.
    snapshot = out / "progress.pt"
    rows = []
    if snapshot.exists():
        saved = torch.load(snapshot, map_location="cpu", weights_only=True)
        if saved["device"] != device:
            raise ValueError("Resume on the original device type")
        rows = saved["rows"]
        for j in range(len(rows)):
            previous = MIONet(c, j + 1).double()
            previous.load_state_dict(
                torch.load(out / f"basis_{j+1:02d}.pt", map_location="cpu", weights_only=True)
            )
            previous.to(device).eval()
            bases.append(prepare(previous, x, q))
        torch.set_rng_state(saved["cpu"])
        if device == "cuda":
            torch.cuda.set_rng_state(saved["cuda"])
    t = perf_counter() - (rows[-1][-1] if rows else 0.0)
    for j in range(len(rows), c.stages):
        stage = j + 1
        m = MIONet(c, stage).to(device)
        dual = train_projection(bases, q) if bases else None
        optimize_graph(m, x.float(), metric, load, q.points.float(), dual, c, c.steps)
        loss = refine(m, x.float(), metric, load, q.points.float(), dual, c)
        del dual
        if not np.isfinite(loss):
            raise ArithmeticError(f"Nonfinite residual at stage {stage}")
        m.double().eval()
        bases.append(prepare(m, x, q))
        path = out / f"basis_{stage:02d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save({k: v.cpu() for k, v in m.state_dict().items()}, tmp)
        tmp.replace(path)
        rows.append([stage, loss, perf_counter() - t])
        torch.save(
            dict(
                rows=rows,
                device=device,
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
            ),
            out / "progress.tmp",
        )
        (out / "progress.tmp").replace(snapshot)
        print(f"Stage {stage}  residual loss {loss:.6e}  elapsed {rows[-1][-1]:.1f}s", flush=True)
        if device == "cuda":
            torch.cuda.empty_cache()
    return rows


@torch.no_grad()
def evaluate(c, out, device, history, splits, inputs):
    """Build references only after training. No solution labels enter optimization."""
    models = []
    for stage in range(1, c.stages + 1):
        model = MIONet(c, stage).double()
        model.load_state_dict(
            torch.load(out / f"basis_{stage:02d}.pt", map_location="cpu", weights_only=True)
        )
        models.append(model.to(device).eval())
    rows = [dict(stage=j, loss=loss, seconds=seconds) for j, loss, seconds in history]
    for split, pair in splits.items():
        # Use the same evaluation grid on every split without storing all fields at once.
        relative = []
        max_bound = 0.0
        for start in range(0, len(pair[0]), 384):
            part = slice(start, start + 384)
            block = tuple(a[part] for a in pair)
            q = Quadrature(c.eval_grid, *block, "cpu")
            q.points = q.points.to(device)
            x = inputs[split][part].to(device)
            bases = [prepare(m, x, q) for m in models]
            coeff, bounds = solve(*block)
            relative.append(errors(bases, q, q.reference_values(coeff)))
            max_bound = max(max_bound, float(bounds.max()))
            del q, x, bases
        means = np.concatenate(relative, axis=1).mean(axis=1)
        if not np.isfinite(means).all():
            raise ArithmeticError(f"Invalid relative error for {split}")
        for row, mean in zip(rows, means):
            row[split] = mean
        print(f"{split} mean relative L2 errors: {means}", flush=True)
        print(f"Maximum reference error bound: {max_bound:.3e}", flush=True)
    write_csv(out / "stage_errors.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--output", type=Path)
    p.add_argument("--smoke", action="store_true", help="Run a small eight-stage check")
    args = p.parse_args()
    c = configuration(args.seed, args.smoke)
    splits, inputs = prepare_inputs(c)
    root = args.output or ROOT / ("smoke_runs" if args.smoke else "runs")
    out = root / f"seed_{c.seed}"
    out.mkdir(parents=True, exist_ok=True)
    settings = out / "settings.json"
    if settings.exists():
        if json.loads(settings.read_text()) != vars(c):
            p.error("Configuration differs from the saved run. Choose a fresh --output.")
        if (out / "stage_errors.csv").is_file():
            print(f"Already complete: {out}")
            return
    elif any(out.iterdir()):
        p.error("Output folder is not empty. Choose a fresh --output.")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Try --device cpu --smoke.")
    settings.write_text(json.dumps(vars(c), indent=2))
    history = train(c, out, args.device, splits["train"], inputs["train"])
    evaluate(c, out, args.device, history, splits, inputs)
    print(f"Saved {out / 'stage_errors.csv'}")


if __name__ == "__main__":
    main()
