"""Unsupervised five-stage MS-GaNO training on the disk."""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch

from network import Basis, N_POD, gaussian, project, quadrature, wall

ROOT = Path(__file__).resolve().parent
SEED = 42
N_TRAIN = 128
STAGES = 5
ADAM_STEPS = 3000
ADAM_LR = 1e-3
LBFGS_STEPS = 100


def fit(net, z, x, w, f, prev):
    boundary = wall(x)
    wf, wg = f * w, prev * w

    def objective():
        v, g = net.evaluate(z, x, boundary)
        work = (v * wf).sum(1) - (g * wg).sum((0, 2))
        energy = (g.square() * w).sum((0, 2))
        return -(work / energy.clamp_min(torch.finfo(energy.dtype).tiny).sqrt()).mean()

    with torch.no_grad():
        initial = objective().item()

    optimizer = torch.optim.Adam(net.parameters(), lr=ADAM_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=ADAM_STEPS)
    for step in range(1, ADAM_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 600 == 0:
            print("Adam", step, loss.item(), flush=True)

    with torch.no_grad():
        adam = objective().item()
        best = {k: v.clone() for k, v in net.state_dict().items()}

    optimizer = torch.optim.LBFGS(
        net.parameters(), lr=1.0, max_iter=LBFGS_STEPS,
        tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        final = objective().item()
        if not math.isfinite(final) or final > adam:
            net.load_state_dict(best)
            final = adam
    if not math.isfinite(final) or final >= 0:
        raise RuntimeError("Stage optimization failed")
    return initial, adam, final


def train(seed, device, out):
    out.mkdir(exist_ok=True, parents=True)
    if (out / "model.pt").exists():
        raise FileExistsError(out)

    torch.manual_seed(seed)
    x, w = quadrature()
    widths = np.random.default_rng(seed).uniform(0.6, 1.0, N_TRAIN)
    sigma = torch.as_tensor(widths, dtype=torch.float32)
    f = gaussian(x, sigma)

    # Fit the weighted POD once using only the training sources.
    _, _, vt = torch.linalg.svd(f * w.sqrt(), full_matrices=False)
    encoder = vt[:N_POD].T * w.sqrt()[:, None]
    z = f @ encoder
    x, w, f, z = [a.to(device) for a in (x, w, f, z)]
    prev = f.new_zeros((2, *f.shape))
    bases, states = [], []

    for stage in range(1, STAGES + 1):
        net = Basis(stage).to(device=device, dtype=torch.float32)
        print("Disk stage", stage, flush=True)
        start = time.perf_counter()
        initial, adam, final = fit(net, z, x, w, f, prev)
        net.eval().requires_grad_(False)
        with torch.no_grad():
            bases.append(net.evaluate(z, x, wall(x)))
            _, prev, gram = project(bases, f, w)
            cond = torch.linalg.cond(gram).max().item()

        states.append(net.cpu().state_dict())
        row = dict(stage=stage, initial=initial, adam=adam, final=final,
                   cond_max=cond, seconds=time.perf_counter() - start)
        print(row, flush=True)
        with (out / "training.csv").open("w" if stage == 1 else "a", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=row)
            if stage == 1:
                writer.writeheader()
            writer.writerow(row)

        checkpoint = dict(states=states, domain="disk", encoder=encoder, sigma=sigma,
                          seed=seed, schedule=[(ADAM_STEPS, ADAM_LR, LBFGS_STEPS)] * STAGES)
        torch.save(checkpoint, out / ("model.pt" if stage == STAGES else "partial.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    train(args.seed, args.device, args.output / "disk")

