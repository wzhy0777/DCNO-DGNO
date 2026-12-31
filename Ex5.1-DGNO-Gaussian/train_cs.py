"""Five-stage MS-GaNO (DGNO) for 2D Poisson potential (Example 5.1):
- Stage-dependent architecture: W = W0 + 20*(s-1), p = 120 + 20*(s-1) (default L=4, W0=70), sin(z) activation
- Unsupervised training with pure Adam and exact Eq. (4.3) variational residual loss
- Branch input: 10x10 cell-center sensor evaluations of original density rho(s_l)
- Training widths: 100 i.i.d. uniform samples in [1, 5]
- Training quadrature: Gauss-Legendre 150 -> 150 -> 200 -> 250 -> 300 per axis
- Test inference & evaluation: Algorithm 2 Gauss-Legendre 400x400 quadrature
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from deeponet import DeepONet, MLP, boundary_factor, init_weights, set_seed
from generate_branch_inputs_train import (
    generate_branch_inputs_train,
    generate_gauss_points,
    generate_sensor_points,
)
from generate_branch_inputs_test import evaluate_spmm_on_points

DEFAULT_GRIDS = (150, 150, 200, 250, 300)
DEFAULT_STEPS = (2000, 3000, 3000, 3000, 3000)
L = 16.0
N_TEST_GL = 400
EVAL_CHUNK = 10000
SEED = 42
TRAIN_SAMPLE_SEED = 142


def eval_bases_and_grads(basis_models, branch_tensor, trunk_input_pts):
    wall, dw = boundary_factor(trunk_input_pts)
    pairs = [
        model.values_and_gradient(branch_tensor, trunk_input_pts, wall, dw)
        for model in basis_models
    ]
    values, gradients = zip(*pairs)
    return torch.stack(values, 1), torch.stack(gradients, 1).permute(2, 1, 3, 0).contiguous()


@torch.no_grad()
def frozen(models, branch_in, points, weights, cache=None):
    """Evaluate and energy-normalize completed basis operators (Algorithm 2, line 9)."""
    values, gradients = eval_bases_and_grads(models, branch_in, points)
    energy = (gradients.square().sum(-1) * weights).sum(-1).sqrt()
    if not torch.all(torch.isfinite(energy) & (energy > 0)):
        raise ValueError("Basis energy must be finite and positive")
    values = values / energy[..., None]
    gradients = gradients / energy[..., None, None]
    if cache is None:
        return values, gradients
    return torch.cat((cache[0], values), 1), torch.cat((cache[1], gradients), 1)


def solve_coeffs_for_batch(psi_vals, grad_vals, f_vals, gauss_weights):
    """Solve the Galerkin projection system K(f) beta(f) = F(f) (Eq. 4.4)."""
    gradients = grad_vals.flatten(2)
    weighted = (grad_vals * gauss_weights[None, None, :, None]).flatten(2)
    matrix = weighted @ gradients.transpose(1, 2)
    load = psi_vals @ (f_vals * gauss_weights).unsqueeze(-1)
    return torch.linalg.solve(matrix, load).squeeze(-1)


def loss_function(deeponet, branch_in, f_values, grad_u_prev, trunk_pts, Wq):
    """Empirical variational residual loss (Eq. 4.3)."""
    quad_weights = Wq
    psi_new, grad_new = eval_bases_and_grads([deeponet], branch_in, trunk_pts)
    psi_new = psi_new[:, 0, :]
    grad_new = grad_new[:, 0, :, :]

    inner_f_psi = torch.sum(f_values * psi_new * quad_weights[None, :], dim=1)
    inner_grad_u_grad_psi = torch.sum(
        torch.sum(grad_u_prev * grad_new, dim=-1) * quad_weights[None, :],
        dim=1,
    )
    numerator = inner_f_psi - inner_grad_u_grad_psi
    energy_sq = torch.sum(
        torch.sum(grad_new**2, dim=-1) * quad_weights[None, :],
        dim=1,
    )
    return -(numerator / torch.sqrt(energy_sq + 1e-12)).mean()


def single(x, device):
    return torch.from_numpy(np.asarray(x)).float().to(device)


def points(x, y, device):
    return single(np.stack([x.ravel(), y.ravel()], axis=-1), device)


def training_data(nq, n_sensor, device):
    x, y, w, f, rho_sensors, alphas = generate_branch_inputs_train(
        L, nq, sample_num=100, n_sensor=n_sensor, train_seed=TRAIN_SAMPLE_SEED
    )
    return alphas, rho_sensors, (points(x, y, device), single(w.ravel(), device), single(f, device))


def test_data_gl(widths, n_sensor, device, n_gl=N_TEST_GL):
    """Prepare test set rho(s_l) sensor inputs and 400x400 Gauss-Legendre projection/eval data."""
    Xs, Ys = generate_sensor_points(L, n_sensor)
    Xq, Yq, Wq, _, _ = generate_gauss_points(L, L, n_gl)

    rho_sensors, f_gl, corr_gl, exact_gl = [], [], [], []
    for alpha in widths:
        rho_sensors.append(np.exp(-(Xs**2 + Ys**2) / alpha**2).ravel())
        _, _, f, phi_mm, exact = evaluate_spmm_on_points(4, alpha, Xq, Yq)
        f_gl.append(f.ravel())
        corr_gl.append(phi_mm.ravel())
        exact_gl.append(exact.ravel())

    gl_data = {
        "pts": points(Xq, Yq, device),
        "w": single(Wq.ravel(), device),
        "f": np.stack(f_gl).astype(np.float32),
        "corr": np.stack(corr_gl).astype(np.float64),
        "exact": np.stack(exact_gl).astype(np.float64),
    }
    return np.asarray(widths), np.stack(rho_sensors), gl_data


def stage_arch(stage: int, w0: int, p0: int):
    """Width and latent dimension schedule: W = W0 + 20*(s-1), p = p0 + 20*(s-1)."""
    return w0 + 20 * (stage - 1), p0 + 20 * (stage - 1)


def new_model(stage, m_sensors, device, args):
    width, p = stage_arch(stage, args.w0, args.p0)

    def network(dim):
        net = MLP(dim, p, width, args.d)
        if stage > 1:
            net = net.to(device)
        net.apply(init_weights)
        return net

    return DeepONet(network(m_sensors), network(2)).to(device)


def previous_gradient(cache, grid):
    pts, w, f = grid
    if cache is None:
        return torch.zeros(f.shape[0], pts.shape[0], 2, device=f.device)
    v, g = cache
    alpha = solve_coeffs_for_batch(v, g, f, w)
    return torch.einsum("bm,bmnd->bnd", alpha, g)


def fit(model, stage, steps, branch_in, grid, previous, loss_writer):
    pts, w, f = grid
    opt = torch.optim.Adam(
        model.parameters(),
        lr=0.01 if stage == 1 else (0.0001 if stage == 5 else 0.001),
        weight_decay=0.0 if stage == 1 else 1e-9,
    )
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = loss_function(model, branch_in, f, previous, pts, w)
        loss.backward()
        opt.step()
        if step == 1 or step % 250 == 0 or step == steps:
            value = loss.item()
            if not np.isfinite(value):
                raise FloatingPointError(f"Nonfinite loss at stage {stage}, step {step}")
            loss_writer.writerow([stage, step, value])
            print(f"Stage {stage} step {step}/{steps} loss {value:.9e}", flush=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def evaluate_test_gl(models, branch_in, gl_data, chunk_size=EVAL_CHUNK):
    """Algorithm 2 Part II: Gauss-Legendre 400x400 Galerkin projection and weighted relative L2 error."""
    device = branch_in.device
    B = branch_in.shape[0]
    M = len(models)
    pts_q = gl_data["pts"]
    w_q = gl_data["w"]
    f_np = gl_data["f"]
    corr_np = gl_data["corr"]
    exact_np = gl_data["exact"]
    N_q = pts_q.shape[0]

    branches = [m.branch(branch_in) for m in models]

    K_raw = torch.zeros((B, M, M), dtype=torch.float64, device=device)
    F_raw = torch.zeros((B, M), dtype=torch.float64, device=device)

    for start in range(0, N_q, chunk_size):
        end = min(start + chunk_size, N_q)
        nc = end - start
        p_chunk = pts_q[start:end]
        w_chunk = w_q[start:end].double()
        f_chunk = torch.from_numpy(f_np[:, start:end]).to(device=device, dtype=torch.float64)
        wall, dw = boundary_factor(p_chunk)

        v_chunk = torch.empty((B, M, nc), dtype=torch.float64, device=device)
        g_chunk = torch.empty((B, M, nc, 2), dtype=torch.float64, device=device)
        for j, (m, br) in enumerate(zip(models, branches)):
            tr, tr_grad = m.trunk.values_and_gradient(p_chunk)
            v = br @ tr.T
            dv = br @ tr_grad.transpose(-1, -2)
            v_chunk[:, j, :] = (v * wall).double()
            g = dv * wall + v * dw
            g_chunk[:, j, :, :] = g.permute(1, 2, 0).double()

        g_flat = g_chunk.flatten(2)
        gw_flat = (g_chunk * w_chunk[None, None, :, None]).flatten(2)
        K_raw += gw_flat @ g_flat.transpose(1, 2)
        F_raw += (v_chunk @ (f_chunk * w_chunk[None, :]).unsqueeze(-1)).squeeze(-1)

    energy = torch.diagonal(K_raw, dim1=1, dim2=2).sqrt()
    if not torch.all(torch.isfinite(energy) & (energy > 0)):
        raise ValueError("GL basis energy must be finite and positive")

    K_norm = K_raw / (energy[:, :, None] * energy[:, None, :])
    F_norm = F_raw / energy
    beta = torch.linalg.solve(K_norm, F_norm.unsqueeze(-1)).squeeze(-1)
    coeff_raw = beta / energy

    num_sq = torch.zeros(B, dtype=torch.float64, device=device)
    den_sq = torch.zeros(B, dtype=torch.float64, device=device)
    for start in range(0, N_q, chunk_size):
        end = min(start + chunk_size, N_q)
        p_chunk = pts_q[start:end]
        w_chunk = w_q[start:end].double()
        corr_chunk = torch.from_numpy(corr_np[:, start:end]).to(device=device, dtype=torch.float64)
        exact_chunk = torch.from_numpy(exact_np[:, start:end]).to(device=device, dtype=torch.float64)
        wall, _ = boundary_factor(p_chunk)

        pred_u = torch.zeros((B, end - start), dtype=torch.float64, device=device)
        for j, (m, br) in enumerate(zip(models, branches)):
            tr = m.trunk(p_chunk)
            v = ((br @ tr.T) * wall).double()
            pred_u += coeff_raw[:, j : j + 1] * v
        diff = pred_u + corr_chunk - exact_chunk
        num_sq += (diff.square() * w_chunk[None, :]).sum(1)
        den_sq += (exact_chunk.square() * w_chunk[None, :]).sum(1)

    err_gl = (num_sq.sqrt() / den_sq.sqrt()).cpu().numpy()
    if not np.isfinite(err_gl).all():
        raise FloatingPointError("Nonfinite total potential error")
    return err_gl


def run(args):
    set_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grids = tuple(args.grids)
    steps_plan = tuple(args.steps)
    if len(grids) != 5 or len(steps_plan) != 5:
        raise ValueError("--grids and --steps must each have 5 integers")

    m_sensors = args.n_sensor * args.n_sensor
    out = args.output or Path("runs") / (
        ("smoke-" if args.smoke else "full-") + time.strftime("%Y%m%d-%H%M%S")
    )
    out.mkdir(parents=True, exist_ok=False)
    model_dir = out / "models"
    model_dir.mkdir()
    print(
        f"Output: {out.resolve()}  Device: {device}  Smoke: {args.smoke}  "
        f"L={args.d}, W0={args.w0}, p0={args.p0}  Sensors: {args.n_sensor}x{args.n_sensor}={m_sensors} (rho)  "
        f"TrainGL: {grids}  TestGL: {N_TEST_GL}x{N_TEST_GL}",
        flush=True,
    )

    t_prep = time.perf_counter()
    alphas_train, rho_sensors_train, grid = training_data(grids[0], args.n_sensor, device)
    Xs, Ys = generate_sensor_points(L, args.n_sensor)
    np.savez(out / "sensor_grid.npz", Xs=Xs, Ys=Ys, n_sensor=args.n_sensor, L=L)

    alphas_test, rho_sensors_test, test_gl = test_data_gl(
        np.random.RandomState(SEED).uniform(1.0, 5.0, 50), args.n_sensor, device
    )
    assert not np.intersect1d(alphas_train.astype("f"), alphas_test.astype("f")).size
    print(f"Data preparation finished in {time.perf_counter() - t_prep:.2f}s", flush=True)

    np.savetxt(out / "train_alphas.csv", alphas_train, delimiter=",", header="alpha", comments="")
    np.savetxt(out / "test_alphas.csv", alphas_test, delimiter=",", header="alpha", comments="")
    train_in = single(rho_sensors_train, device)
    test_in = single(rho_sensors_test, device)

    models, cache = [], None
    total_params = 0
    with (
        (out / "summary.csv").open("w", newline="") as sf,
        (out / "sample_errors.csv").open("w", newline="") as ef,
        (out / "loss.csv").open("w", newline="") as lf,
    ):
        summary, errors, losses = map(csv.writer, (sf, ef, lf))
        summary.writerow(
            ["stage", "W", "p", "GL_per_axis", "steps", "test_rel_L2_GL400", "seconds", "peak_allocated_MiB"]
        )
        errors.writerow(["stage", "alpha", "test_rel_L2_GL400"])
        losses.writerow(["stage", "step", "loss"])

        for stage, (nq, budget) in enumerate(zip(grids, steps_plan), 1):
            width, p = stage_arch(stage, args.w0, args.p0)
            steps = 2 if args.smoke else budget
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            if stage > 1 and nq != grids[stage - 2]:
                cache = None
                alphas_next, rho_sens_next, grid = training_data(nq, args.n_sensor, device)
                np.testing.assert_array_equal(alphas_train, alphas_next)
                np.testing.assert_allclose(rho_sensors_train, rho_sens_next, atol=1e-12)
                cache = frozen(models, train_in, grid[0], grid[1])
                print(f"Rebuilt {len(models)} frozen bases on {nq} x {nq}", flush=True)

            previous = previous_gradient(cache, grid)
            assert previous.shape == (100, nq * nq, 2)
            model_init = new_model(stage, m_sensors, device, args)
            total_params += sum(p_t.numel() for p_t in model_init.parameters())
            model = fit(model_init, stage, steps, train_in, grid, previous, losses)
            del previous
            models.append(model)
            torch.save(model.state_dict(), model_dir / f"stage_{stage}.pt")
            if stage < len(grids) and grids[stage] == nq:
                cache = frozen([model], train_in, grid[0], grid[1], cache)
            else:
                cache = None

            test_err = evaluate_test_gl(models, test_in, test_gl)
            mean_test_err = float(test_err.mean())
            errors.writerows((stage, a, e) for a, e in zip(alphas_test, test_err))

            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
            summary.writerow([stage, width, p, nq, steps, mean_test_err, elapsed, peak])
            for f in (sf, ef, lf):
                f.flush()
            print(
                f"Stage {stage}/5 (W={width}, p={p}) GL {nq}x{nq} | "
                f"test_rel_L2_GL400 {mean_test_err:.6e} | {elapsed:.1f}s peak {peak:.0f}MiB",
                flush=True,
            )
    print(f"Total trainable parameters across 5 stages: {total_params:,}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=int, default=4, help="Hidden layers per MLP (L)")
    parser.add_argument("--w0", type=int, default=70, help="Base hidden width W0")
    parser.add_argument("--p0", type=int, default=120, help="Base latent dimension p0")
    parser.add_argument("--n-sensor", type=int, default=10, help="Sensors per axis (cell centers)")
    parser.add_argument(
        "--grids",
        type=int,
        nargs=5,
        default=list(DEFAULT_GRIDS),
        help="Training Gauss-Legendre points per axis for stages 1..5",
    )
    parser.add_argument(
        "--steps",
        type=int,
        nargs=5,
        default=list(DEFAULT_STEPS),
        help="Adam optimization steps for stages 1..5",
    )
    parser.add_argument("--output", type=Path, help="Output directory")
    parser.add_argument("--smoke", action="store_true", help="Quick 2-step verification per stage")
    run(parser.parse_args())
