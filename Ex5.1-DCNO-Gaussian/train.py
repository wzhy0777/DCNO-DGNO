"""Train Example 5.1 5-stage MS-CoNO with stage-dependent first-trunk-layer sine activation.

Configuration:
    - Problem: -Delta phi(x, y) = exp(-(x^2 + y^2) / alpha^2) on [-12, 12]^2, alpha ~ U[1, 5].
    - Branch sensors: 10 x 10 uniform grid in [-6, 6]^2 (100 sensors).
    - Training set: 100 samples from U[1, 5] with train_seed=46 on 110 x 110 grid.
    - Test set: 50 samples from U[1, 5] with test_seed=44 on 150 x 150 grid.
    - 5 stages: L=4, W_s = 70 + 20*(s-1), p_s = 120 + 20*(s-1), a_s = 1 + 0.5*(s-1).
    - Residual scaling: standard RMS norm beta_{s-1} = ||e_{s-1}||.
    - Budget per stage: 7000 Adam steps + 1000 L-BFGS evaluations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data import (
    combine_bases,
    grid_points,
    make_split_from_widths,
    per_sample_relative_l2,
    sample_widths,
)
from model import make_basis, set_seed


NUM_STAGES = 5
ADAM_STEPS = (7000, 7000, 7000, 7000, 7000)
LBFGS_EVALUATIONS = (1000, 1000, 1000, 1000, 1000)
STAGE_LRS = (1e-3, 5e-4, 5e-4, 1e-3, 2e-3)


def fit_basis(
    model: torch.nn.Module,
    branch: torch.Tensor,
    trunk: torch.Tensor,
    target: torch.Tensor,
    lr: float,
    adam_steps: int,
    lbfgs_evaluations: int,
    lbfgs_tol_grad: float = 1e-11,
    lbfgs_tol_change: float = 0.0,
) -> dict:
    """Train one stage with Adam followed by L-BFGS (strong Wolfe line search)."""

    def data_loss() -> torch.Tensor:
        return (model(branch, trunk) - target).square().mean()

    adam = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(adam_steps):
        adam.zero_grad(set_to_none=True)
        data_loss().backward()
        adam.step()

    if not lbfgs_evaluations:
        with torch.no_grad():
            return {"adam_steps": adam_steps, "lbfgs_evaluations": 0, "loss": data_loss().item()}

    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=lbfgs_evaluations,
        max_eval=lbfgs_evaluations,
        history_size=25,
        tolerance_grad=lbfgs_tol_grad,
        tolerance_change=lbfgs_tol_change,
        line_search_fn="strong_wolfe",
    )
    closure_calls = 0

    def closure() -> torch.Tensor:
        nonlocal closure_calls
        closure_calls += 1
        optimizer.zero_grad(set_to_none=True)
        loss = data_loss()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        final_loss = data_loss().item()
    return {
        "adam_steps": adam_steps,
        "lbfgs_evaluations": closure_calls,
        "loss": final_loss,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 5-stage MS-CoNO (Example 5.1).")
    parser.add_argument("--d", type=int, choices=(1, 2, 3, 4), default=4, help="hidden layer count L (default: 4)")
    parser.add_argument("--n", type=int, choices=(10, 30, 50, 70), default=70, help="base width W0 (default: 70)")
    parser.add_argument("--nx", type=int, default=110, help="training grid side length (default: 110)")
    parser.add_argument("--test-grid", type=int, default=150, help="test grid side length (default: 150)")
    parser.add_argument("--seed", type=int, default=42, help="model initialization seed (default: 42)")
    parser.add_argument("--train-seed", type=int, default=46, help="training width seed (default: 46)")
    parser.add_argument("--test-seed", type=int, default=44, help="test width seed (default: 44)")
    parser.add_argument("--sensor-side", type=int, default=10, help="branch sensor points per axis (default: 10)")
    parser.add_argument(
        "--sensor-half-width",
        type=float,
        default=6.0,
        help="branch sensors span [-half_width, half_width]^2 (default: 6.0)",
    )
    parser.add_argument("--adam-steps", type=int, nargs=NUM_STAGES, default=ADAM_STEPS)
    parser.add_argument("--lbfgs-evaluations", type=int, nargs=NUM_STAGES, default=LBFGS_EVALUATIONS)
    parser.add_argument("--stage-lrs", type=float, nargs=NUM_STAGES, default=STAGE_LRS)
    parser.add_argument("--lbfgs-tol-grad", type=float, default=1e-11)
    parser.add_argument("--lbfgs-tol-change", type=float, default=0.0)
    parser.add_argument(
        "--tol",
        type=float,
        default=None,
        help="optional Algorithm 1 stopping tolerance eps on beta_{s-1}*sqrt(Loss_s) (default: run all stages)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results_seed42"))
    parser.add_argument("--overwrite", action="store_true", help="allow writing into an existing output directory")
    args = parser.parse_args()

    if args.nx < 2 or args.test_grid < 2 or min(*args.adam_steps, *args.lbfgs_evaluations) < 0:
        parser.error("use grids >= 2 and nonnegative optimizer budgets")
    if args.sensor_side < 2 or not 0.0 < args.sensor_half_width <= 12.0:
        parser.error("use at least two sensors per axis and sensor_half_width in (0, 12]")
    if args.tol is not None and args.tol < 0.0:
        parser.error("--tol must be nonnegative")
    return args


def main() -> None:
    args = parse_args()
    sensors = grid_points(args.sensor_side, args.sensor_side, args.sensor_half_width, args.sensor_half_width)
    branch_input_dim = len(sensors)

    start = perf_counter()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "stage_1.pt").exists() and not args.overwrite:
        raise FileExistsError(f"{output} already contains checkpoints; pass --overwrite or use a fresh directory.")

    print(
        f"Using {device} with stage-dependent sine on first trunk layer, seed {args.seed}, results in {output}",
        flush=True,
    )
    print(
        f"Branch input: {branch_input_dim} function values on a {args.sensor_side}x{args.sensor_side} "
        f"sensor grid in [-{args.sensor_half_width:g}, {args.sensor_half_width:g}]^2",
        flush=True,
    )

    train_widths = sample_widths(100, 1.0, 5.0, args.train_seed)
    test_widths = sample_widths(50, 1.0, 5.0, args.test_seed)
    assert not np.intersect1d(train_widths, test_widths).size, "Train/test width overlap!"

    branch, trunk, labels = make_split_from_widths(args.nx, train_widths, sensors, device)
    train_norms = labels.norm(dim=1)

    test_branch, test_trunk, test_ref = make_split_from_widths(args.test_grid, test_widths, sensors, device)
    test_norms = test_ref.norm(dim=1)

    train_values: list[torch.Tensor] = []
    test_values: list[torch.Tensor] = []
    scales: list[float] = []
    stages: list[dict] = []

    for stage in range(1, NUM_STAGES + 1):
        stage_start = perf_counter()
        first_trunk_freq = 1.0 + 0.5 * (stage - 1)
        lr = args.stage_lrs[stage - 1]

        model, config = make_basis(
            args.n, args.d, stage, device, branch_input_dim, first_trunk_freq
        )
        if stage == 1:
            residual = labels
        else:
            previous = combine_bases(train_values, scales)
            residual = labels - previous

        scale = residual.square().mean().sqrt().item()
        target = residual / scale

        fit_info = fit_basis(
            model,
            branch,
            trunk,
            target,
            lr,
            args.adam_steps[stage - 1],
            args.lbfgs_evaluations[stage - 1],
            lbfgs_tol_grad=args.lbfgs_tol_grad,
            lbfgs_tol_change=args.lbfgs_tol_change,
        )

        scales.append(scale)
        with torch.no_grad():
            train_values.append(model(branch, trunk))
            train_pred = combine_bases(train_values, scales)
            residual_rms = (labels - train_pred).square().mean().sqrt().item()
            train_errors = per_sample_relative_l2(train_pred, labels, train_norms)

            test_values.append(model(test_branch, test_trunk))
            test_pred = combine_bases(test_values, scales)
            test_errors = per_sample_relative_l2(test_pred, test_ref, test_norms)

        torch.save(
            {"state_dict": model.state_dict(), "config": config, "scale": scale},
            output / f"stage_{stage}.pt",
        )

        row = {
            "stage": stage,
            "first_trunk_frequency": first_trunk_freq,
            "width": config["width"],
            "latent_dim": config["latent_dim"],
            "parameters": sum(p.numel() for p in model.parameters()),
            "lr": lr,
            "scale": scale,
            "train_rms": scale * (fit_info["loss"] ** 0.5),
            "residual_rms": residual_rms,
            "fit": fit_info,
            "seconds": perf_counter() - stage_start,
            "train_mean_relative_l2": train_errors.mean().item(),
            "test_mean_relative_l2": test_errors.mean().item(),
            "test_std_relative_l2": test_errors.std(unbiased=True).item(),
            "test_median_relative_l2": test_errors.median().item(),
            "test_max_relative_l2": test_errors.max().item(),
        }
        stages.append(row)
        print(
            f"Stage {stage}/{NUM_STAGES} (W={row['width']}, p={row['latent_dim']}, freq={first_trunk_freq:g}) | "
            f"Train rel L2: {row['train_mean_relative_l2']:.6e} | "
            f"Test rel L2: {row['test_mean_relative_l2']:.6e} (max: {row['test_max_relative_l2']:.6e}) | "
            f"{row['seconds']:.1f}s",
            flush=True,
        )
        if args.tol is not None and row["train_rms"] <= args.tol:
            print(
                f"Stopping criterion met at stage {stage}: "
                f"beta_{{s-1}}*sqrt(Loss_s) = {row['train_rms']:.6e} <= {args.tol:.6e}",
                flush=True,
            )
            break

    summary = {
        "device": str(device),
        "dtype": "float32",
        "activation": "stage-dependent sine on first trunk layer",
        "tol": args.tol,
        "stage_lrs": list(args.stage_lrs),
        "lbfgs_tol_grad": args.lbfgs_tol_grad,
        "lbfgs_tol_change": args.lbfgs_tol_change,
        "train_data_seed": args.train_seed,
        "test_data_seed": args.test_seed,
        "train_widths": train_widths.tolist(),
        "test_widths": test_widths.tolist(),
        "train_grid": args.nx,
        "test_grid": args.test_grid,
        "branch_input": "function_values",
        "branch_input_dim": branch_input_dim,
        "sensor_side": args.sensor_side,
        "sensor_half_width": args.sensor_half_width,
        "sensor_coordinates": sensors.tolist(),
        "seed": args.seed,
        "base_width": args.n,
        "depth": args.d,
        "parameters": sum(row["parameters"] for row in stages),
        "adam_steps": sum(row["fit"]["adam_steps"] for row in stages),
        "lbfgs_evaluations": sum(row["fit"]["lbfgs_evaluations"] for row in stages),
        "training_seconds": sum(row["seconds"] for row in stages),
        "total_seconds": perf_counter() - start,
        "stages": stages,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Total training time: {summary['training_seconds']:.3f} s", flush=True)


if __name__ == "__main__":
    main()
