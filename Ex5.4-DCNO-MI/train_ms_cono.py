"""Seven-stage MS-CoNO for Example 5.4 with trunk first-layer scales 8 + 2(s - 1)."""

import argparse
import csv
import inspect
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from common import (
    HALF_BOX, TRUNK_SCALES, MLP, cartesian_reference, check_reference,
    draw_kernels, draw_sources, generators, grid, hash_samples, kernel_values,
    measure, paired_reference, save_json, seed_streams, source_values, statistics,
)


ADAM_STEPS = (12000, 6500, 6500, 6500, 6500, 8500, 8500)
LBFGS_STEPS = (600, 4500, 4500, 4500, 4500, 5500, 5500)


@torch.no_grad()
def update_train_residual(model, residual, beta, sources, kernels, points, batch_size):
    for start in range(0, len(sources), batch_size):
        batch = slice(start, start + batch_size)
        residual[batch] -= beta * model(sources[batch], kernels, points, cartesian=True)


class MIONet(nn.Module):
    def __init__(self, stage):
        super().__init__()
        width, rank = 256, 112
        self.source = MLP(121, width, 1, rank, "tanh", 0.003, True)
        self.kernel = MLP(121, width, 1, rank, "tanh", 0.2, True)
        scale = TRUNK_SCALES[stage]
        self.trunk = MLP(2, width, 1, rank, "sin", 8, first_scale=scale)
        nn.init.uniform_(self.trunk.hidden[0].bias, -math.pi / scale, math.pi / scale)
        for network in (self.source, self.kernel, self.trunk):
            nn.init.xavier_uniform_(network.output.weight, gain=rank ** (-1 / 6))

    def forward(self, source, kernel, points, cartesian=False):
        source_features = self.source(source)
        kernel_features = self.kernel(kernel)
        if cartesian:
            source_features = source_features[:, None, :]
        return (source_features * kernel_features) @ self.trunk(points).T


def fit_stage(model, sources, kernels, points, target, adam_steps, lbfgs_steps, generator):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, adam_steps, eta_min=0.00002)
    for step in range(adam_steps):
        i, j, k = (torch.randperm(len(values), device=points.device, generator=generator)[:size]
                   for values, size in ((sources, 48), (kernels, 16), (points, 512)))
        labels = target[i[:, None, None], j[None, :, None], k[None, None, :]]
        optimizer.zero_grad(set_to_none=True)
        prediction = model(sources[i], kernels[j], points[k], cartesian=True)
        loss = (prediction - labels).square().mean()
        loss.backward()
        optimizer.step()
        schedule.step()
        if (step + 1) % 1000 == 0:
            print(f"  Adam {step + 1}/{adam_steps}, normalized batch MSE {loss.item():.3e}", flush=True)

    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=lbfgs_steps, history_size=60,
                                  tolerance_grad=1e-11, tolerance_change=1e-15, line_search_fn="strong_wolfe")

    def mse():
        return (model(sources, kernels, points, cartesian=True) - target).square().sum() / target.numel()

    with torch.no_grad():
        initial_mse = mse().item()
    scale = 1 / max(initial_mse, 1e-12)
    evaluations = 0

    def closure():
        nonlocal evaluations
        optimizer.zero_grad(set_to_none=True)
        loss = scale * mse()
        loss.backward()
        evaluations += 1
        if evaluations % 1000 == 0:
            print(f"  L-BFGS evaluation {evaluations}, normalized MSE {(loss / scale).item():.3e}", flush=True)
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        final_mse = mse().item()
    iterations = optimizer.state[next(model.parameters())]["n_iter"]
    print(f"  L-BFGS {iterations}/{lbfgs_steps}, normalized MSE {final_mse:.3e}", flush=True)
    return {"adam_steps": adam_steps, "lbfgs_iterations": iterations, "lbfgs_evaluations": evaluations,
            "lbfgs_initial_mse": initial_mse, "lbfgs_final_mse": final_mse}


def overlap(first_sources, first_kernels, second_sources, second_kernels):
    first_coefficients = first_sources[0].reshape(len(first_sources[0]), -1)
    second_coefficients = second_sources[0].reshape(len(second_sources[0]), -1)
    return {"sources": len(set(map(tuple, first_coefficients)) & set(map(tuple, second_coefficients))),
            "kernels": len(set(map(tuple, first_kernels)) & set(map(tuple, second_kernels)))}


def run(args):
    output = args.output or Path("smoke_runs" if args.smoke else "runs") / f"seed_{args.seed}"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this run but PyTorch cannot see a GPU.")
    torch.set_float32_matmul_precision("highest")
    counts = {"train_sources": 384, "train_kernels": 48, "train_grid": 20, "eval_grid": 100,
              "validation": 96, "test": 256, "confirmation": 512}
    adam_steps, lbfgs_steps = ADAM_STEPS, LBFGS_STEPS
    if args.smoke:
        counts = {"train_sources": 12, "train_kernels": 6, "train_grid": 8, "eval_grid": 12,
                  "validation": 6, "test": 8, "confirmation": 10}
        adam_steps = lbfgs_steps = (1,) * len(TRUNK_SCALES)
    seeds = seed_streams(args.seed)
    config = {"seed": args.seed, "random_streams": seeds, "smoke": args.smoke, "device": args.device,
              "dtype": "float32", "trunk_scales": list(TRUNK_SCALES), "adam_steps": list(adam_steps),
              "lbfgs_steps": list(lbfgs_steps), **counts}
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Existing run has a different configuration: {output}")
    else:
        if any(path.name != "config.tmp" for path in output.iterdir()):
            raise ValueError(f"Missing configuration in a nonempty output directory: {output}")
        save_json(config_path, config)
    completion_path = output / "complete.json"
    if completion_path.is_file():
        print(f"Seed {args.seed} is already complete in {output}.", flush=True)
        return
    history_path = output / "training.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    if [entry["stage"] for entry in history] != list(range(1, len(history) + 1)) or len(history) > len(TRUNK_SCALES):
        raise ValueError(f"Invalid stage history: {history_path}")

    source_rng, kernel_rng = generators(seeds["training"], 2)
    train_sources = draw_sources(source_rng, counts["train_sources"])
    train_kernels = draw_kernels(kernel_rng, counts["train_kernels"], 0)
    sensor_points = grid(11)

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float32, device=device)

    def standardizer(values):
        mean = values.mean(axis=0)
        return mean, np.eye(values.shape[1]) / np.sqrt(np.mean((values - mean) ** 2))

    source_mean, source_scale = standardizer(source_values(train_sources, sensor_points))
    kernel_mean, kernel_scale = standardizer(kernel_values(train_kernels, sensor_points))

    def sensors(sources, kernels):
        return (tensor((source_values(sources, sensor_points) - source_mean) @ source_scale),
                tensor((kernel_values(kernels, sensor_points) - kernel_mean) @ kernel_scale))

    np.savez(output / "sensor_normalization.npz", points=sensor_points, source_mean=source_mean, source_scale=source_scale,
             kernel_mean=kernel_mean, kernel_scale=kernel_scale)
    source_inputs, kernel_inputs = sensors(train_sources, train_kernels)
    train_grid = grid(counts["train_grid"])
    train_points = tensor(train_grid / HALF_BOX)
    residual = tensor(cartesian_reference(train_sources, train_kernels, train_grid))
    eval_grid = grid(counts["eval_grid"])
    eval_points = tensor(eval_grid / HALF_BOX)
    weights = np.ones(counts["eval_grid"])
    weights[[0, -1]] = 0.5
    weights = torch.as_tensor(np.sqrt(np.outer(weights, weights).ravel()), dtype=torch.float64, device=device)

    def make_split(sources, kernels):
        source, kernel = sensors(sources, kernels)
        reference = torch.as_tensor(paired_reference(sources, kernels, eval_grid), dtype=torch.float64, device=device)
        return source, kernel, reference, torch.zeros_like(reference)

    val_source_rng, val_kernel_rng = generators(seeds["validation"], 2)
    val_sources = draw_sources(val_source_rng, counts["validation"])
    val_kernels = draw_kernels(val_kernel_rng, counts["validation"], 0)
    validation = make_split(val_sources, val_kernels)

    @torch.no_grad()
    def advance(model, beta, split):
        source, kernel, reference, prediction = split
        for start in range(0, len(source), 32):
            batch = slice(start, start + 32)
            prediction[batch] += beta * model(source[batch], kernel[batch], eval_points).double()
        return measure(prediction, reference, weights)

    # Checkpoints are produced in this run directory and contain weights and a scalar beta.
    load_options = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}

    def load_stage(index):
        checkpoint = torch.load(output / f"stage_{index + 1:02}.pt", map_location=device, **load_options)
        model = MIONet(index).to(device)
        model.load_state_dict(checkpoint["model"])
        return model, checkpoint["beta"]

    reference_error = check_reference()
    print(f"Seed {args.seed}, device {device}, reference check {reference_error:.3e}", flush=True)
    previous_model = None
    for index, (adam, lbfgs) in enumerate(zip(adam_steps, lbfgs_steps)):
        if index < len(history):
            model, beta = load_stage(index)
        else:
            print(f"Stage {index + 1}, trunk scale {TRUNK_SCALES[index]}", flush=True)
            torch.manual_seed(seeds["initialization_by_stage"][index])
            generator = torch.Generator(device=device).manual_seed(seeds["batches_by_stage"][index])
            model = MIONet(index).to(device)
            if previous_model is not None:
                # Warm-start a separate correction with zero initial output.
                # The preceding model retains its trained weights and sine scale.
                model.load_state_dict(previous_model.state_dict())
                nn.init.zeros_(model.source.output.weight)
                nn.init.zeros_(model.source.output.bias)
            beta = (torch.linalg.vector_norm(residual) / math.sqrt(residual.numel())).item()
            if beta == 0:
                raise RuntimeError(f"The residual vanished before completing stage {index + 1}.")
            started = time.perf_counter()
            optimization = fit_stage(model, source_inputs, kernel_inputs, train_points, residual / beta, adam, lbfgs, generator)

        update_train_residual(model, residual, beta, source_inputs, kernel_inputs, train_points, 48)
        validation_errors = advance(model, beta, validation)
        if index == len(history):
            entry = {"stage": index + 1, "trunk_scale": TRUNK_SCALES[index], "beta": beta,
                     "train_residual_rms": (torch.linalg.vector_norm(residual) / math.sqrt(residual.numel())).item(),
                     "validation": statistics(validation_errors), "seconds": time.perf_counter() - started,
                     "optimization": optimization}
            checkpoint = output / f"stage_{index + 1:02}.pt"
            pending = checkpoint.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "beta": beta}, pending)
            pending.replace(checkpoint)
            history.append(entry)
            save_json(history_path, history)
            print(f"  Validation mean relative L2 {entry['validation']['mean']:.4e}", flush=True)
        previous_model = model

    source_rng, kernel_rng, shifted_rng, extrapolated_rng = generators(seeds["test"], 4)
    test_sources = draw_sources(source_rng, counts["test"])
    test_kernels = draw_kernels(kernel_rng, counts["test"], 0)
    confirm_source_rng, confirm_kernel_rng = generators(seeds["confirmation"], 2)
    confirm_sources = draw_sources(confirm_source_rng, counts["confirmation"])
    confirm_kernels = draw_kernels(confirm_kernel_rng, counts["confirmation"], 0)
    samples = {"training": (train_sources, train_kernels), "validation": (val_sources, val_kernels),
               "test": (test_sources, test_kernels), "confirmation": (confirm_sources, confirm_kernels)}
    overlaps = {name: overlap(*samples["training"], *samples[name]) for name in ("validation", "test", "confirmation")}
    if any(value for group in overlaps.values() for value in group.values()):
        raise RuntimeError(f"Unexpected duplicate functions between training and evaluation: {overlaps}")
    splits = {"id": make_split(test_sources, test_kernels),
              "source_ood": make_split(draw_sources(shifted_rng, counts["test"], shift=True), test_kernels),
              "kernel_ood": make_split(test_sources, draw_kernels(extrapolated_rng, counts["test"], 0, extrapolate=True)),
              "confirmation": make_split(confirm_sources, confirm_kernels)}
    chosen = min(history, key=lambda entry: entry["validation"]["mean"])["stage"]
    results = []
    per_sample = {name: [] for name in splits}
    for index, entry in enumerate(history):
        model, beta = load_stage(index)
        row = {"stage": index + 1, "trunk_scale": TRUNK_SCALES[index], "validation": entry["validation"]}
        for name, split in splits.items():
            values = advance(model, beta, split)
            per_sample[name].append(values)
            row[name] = statistics(values)
        results.append(row)
        print(f"Stage {index + 1} test ID {row['id']['mean']:.4e}, confirmation {row['confirmation']['mean']:.4e}", flush=True)
    summary = {"seed": args.seed, "validation_selected_stage": chosen, "stages": results,
               "training_overlap": overlaps, "sample_sha256": {name: hash_samples(*values) for name, values in samples.items()},
               "reference_check_relative_l2": reference_error, "training_seconds": sum(entry["seconds"] for entry in history)}
    save_json(output / "results.json", summary)
    with (output / "stage_errors.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        names = ("validation", *splits)
        writer.writerow(["stage", "trunk_scale", *names])
        writer.writerows([row["stage"], row["trunk_scale"], *(row[name]["mean"] for name in names)] for row in results)
    np.savez(output / "per_sample_relative_l2.npz", **{name: np.stack(values) for name, values in per_sample.items()})
    save_json(completion_path, {"seed": args.seed, "stages": len(results), "smoke": args.smoke})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for this run (default: 42)")
    parser.add_argument("--output", type=Path, help="Override the default output directory")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Tiny seven-stage runtime check")
    run(parser.parse_args())
