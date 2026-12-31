"""Example 5.2: four-stage DCNO for the multiquadric kernel.

Use a CUDA-enabled PyTorch build for GPU training and inference.
Run from this directory:
    python -m pip install -r requirements.txt
    python main.py
    python main.py --seeds 42 43 44 45 46

The SOE training set uses 96 uniform draws on [1, 5] (seed 42) and
201 boundary-refined points. All four stages use the same 2,000 test
inputs (seed 46) and 513 uniform points. No pretrained weights are needed.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import roots_legendre

from dcno import A_REFERENCE, project, train

ROOT = Path(__file__).resolve().parent
TEST_SEED = 46


def test_grid():
    beta = np.random.default_rng(TEST_SEED).uniform(1, 5, 2000)
    assert np.unique(beta.astype(np.float32)).size == 2000
    return beta, np.linspace(0, 1, 513, dtype=np.float64)


def reference(beta, x, order=120):
    """Gauss-Legendre quadrature after y = x + a sinh(t), split at y = x."""
    nodes, weights = roots_legendre(order)
    result = np.zeros((len(beta), len(x)), dtype=np.float64)
    for sign, distance in [(-1, x), (1, 1 - x)]:
        half = np.arcsinh(distance / A_REFERENCE) / 2
        y = x[:, None] + sign * A_REFERENCE * np.sinh(half[:, None] * (nodes + 1))
        squared = (y - 0.5) ** 2
        for i in range(0, len(beta), 32):
            values = np.exp(-beta[i:i + 32, None, None] * squared)
            result[i:i + 32] += (values @ weights) * half
    return result


def evaluate(stages, beta, x, exact):
    device = next(stages[0][1].parameters()).device
    b = torch.tensor(beta[:, None], dtype=torch.float32, device=device)
    points = torch.tensor(x[:, None], dtype=torch.float32, device=device)
    norms = np.linalg.norm(exact, axis=1)
    errors = []
    for k in range(1, len(stages) + 1):
        prediction = project(stages[:k], b, points).cpu().numpy().astype(np.float64)
        errors.append(np.mean(np.linalg.norm(prediction - exact, axis=1) / norms))
    if not np.isfinite(errors).all():
        raise ArithmeticError("Non-finite test error")

    # Time a full batch with inputs and outputs on the selected device.
    for _ in range(10):
        project(stages, b, points)
    synchronize(device)
    times = []
    for _ in range(100):
        start = time.perf_counter()
        project(stages, b, points)
        synchronize(device)
        times.append(1000 * (time.perf_counter() - start))
    return errors, np.mean(times, dtype=np.float32)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "train.mat")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Training seeds")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable. Install CUDA-enabled PyTorch or use --device cpu.")
        torch.backends.cuda.matmul.allow_tf32 = False
        hardware = torch.cuda.get_device_name(device)
    else:
        hardware = "CPU, one thread"
    if not args.data.is_file():
        parser.error(f"Training data missing: {args.data}. Restore the bundled file or supply --data PATH.")
    torch.set_num_threads(1)
    beta, x = test_grid()
    print(f"{hardware}, {len(beta)} test inputs, {len(x)} points, a={A_REFERENCE}")
    exact = reference(beta, x)
    rows = []
    for seed in args.seeds:
        print(f"Training seed {seed}", flush=True)
        synchronize(device)
        start = time.perf_counter()
        stages = train(args.data, seed, device=device)
        synchronize(device)
        seconds = time.perf_counter() - start
        errors, ms = evaluate(stages, beta, x, exact)
        rows.append([*errors, seconds, ms])
        print("Mean relative L2 by stage:", " ".join(f"{v:.8e}" for v in errors))
        print(f"Training (no checkpoint I/O): {seconds:.4f} s, inference: {ms:.4f} ms/batch")
    if len(rows) > 1:
        errors_by_seed = np.asarray([row[:-2] for row in rows], dtype=np.float64)
        times_by_seed = np.asarray([row[-2:] for row in rows], dtype=np.float32)
        print("Across seeds: stages 1-4 relative L2, training (s), inference (ms)")
        print("Mean:", errors_by_seed.mean(axis=0), times_by_seed.mean(axis=0))
        print("Sample SD:", errors_by_seed.std(axis=0, ddof=1), times_by_seed.std(axis=0, ddof=1))


if __name__ == "__main__":
    main()

