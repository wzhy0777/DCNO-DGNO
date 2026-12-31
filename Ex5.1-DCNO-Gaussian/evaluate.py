"""Evaluate saved multi-stage MS-CoNO checkpoints safely using weights_only=True."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data import combine_bases, make_split_from_widths, per_sample_relative_l2, sample_widths
from model import model_from_config


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained 5-stage MS-CoNO run.")
    parser.add_argument("run_dir", type=Path, help="Directory containing summary.json and stage_*.pt")
    parser.add_argument("--test-grid", type=int, default=None, help="Override test grid points per axis")
    parser.add_argument("--test-seed", type=int, default=None, help="Evaluate on a new np.random.seed(seed) U(1,5) split")
    parser.add_argument("--n-test", type=int, default=50, help="Number of test samples when --test-seed is set")
    parser.add_argument("--save-csv", type=Path, default=None, help="Optional path to save per-sample errors")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    sensors = np.asarray(summary["sensor_coordinates"], dtype=np.float64)
    test_grid = args.test_grid or summary["test_grid"]

    if args.test_seed is not None:
        widths = sample_widths(args.n_test, 1.0, 5.0, args.test_seed)
    else:
        widths = np.asarray(summary["test_widths"], dtype=np.float64)

    branch, trunk, reference = make_split_from_widths(test_grid, widths, sensors, device)
    ref_norms = reference.norm(dim=1)

    stage_files = sorted(run_dir.glob("stage_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not stage_files:
        raise FileNotFoundError(f"No stage_*.pt checkpoints found in {run_dir}")

    outputs: list[torch.Tensor] = []
    scales: list[float] = []
    columns: dict[str, np.ndarray] = {"alpha": widths}

    for stage_file in stage_files:
        ckpt = torch.load(stage_file, map_location=device, weights_only=True)
        model = model_from_config(ckpt["config"], device=device).eval()
        model.load_state_dict(ckpt["state_dict"])
        outputs.append(model(branch, trunk))
        scales.append(float(ckpt["scale"]))

        pred = combine_bases(outputs, scales)
        errors = per_sample_relative_l2(pred, reference, ref_norms).cpu().numpy()
        stage_idx = ckpt["config"]["stage"]
        columns[f"stage_{stage_idx}_rel_l2"] = errors
        print(
            f"Stage {stage_idx} | Mean rel L2: {errors.mean():.6e} | "
            f"Std: {errors.std(ddof=1) if len(errors) > 1 else 0.0:.6e} | "
            f"Median: {np.median(errors):.6e} | Max: {errors.max():.6e}"
        )

    if args.save_csv is not None:
        args.save_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(columns.keys())
        with args.save_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(fieldnames)
            for row in zip(*(columns[k] for k in fieldnames)):
                writer.writerow(row)
        print(f"Saved per-sample errors to {args.save_csv.resolve()}")


if __name__ == "__main__":
    main()
