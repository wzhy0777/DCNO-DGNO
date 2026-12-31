"""Sampling, sensor scaling, quadrature and run metadata."""

import csv
import json
from argparse import Namespace
from pathlib import Path
import torch
import numpy as np
from spectral_reference import sample_inputs, gauss_rule, evaluate_inputs, evaluate_solution

ROOT = Path(__file__).resolve().parent


def configuration(seed, smoke=False):
    config = json.loads((ROOT / "config.json").read_text())
    if smoke:
        config.update(
            n=32, test=8, train_grid=18, eval_grid=24, steps=10, lbfgs_steps=2, batch=8
        )
    return Namespace(**config, seed=seed, smoke=smoke)


def prepare_inputs(c):
    """Fit input normalization statistics on training sensors and share them across splits."""
    splits = sample_inputs(c.seed, (c.n, c.test))
    axis = np.linspace(0, 1, 11)
    values = {name: field_values(*pair, axis) for name, pair in splits.items()}
    kappa_train, rho_train = values["train"]
    c.kappa_mean_from_train = float(np.mean(kappa_train))
    c.kappa_std_from_train = float(np.std(kappa_train))
    c.rho_scale_from_train = float(np.sqrt(np.mean(rho_train**2)))
    if not np.isfinite(c.kappa_std_from_train) or c.kappa_std_from_train <= 0:
        raise ValueError("Training kappa std must be finite and positive.")
    if not np.isfinite(c.rho_scale_from_train) or c.rho_scale_from_train <= 0:
        raise ValueError("Training rho RMS must be finite and positive.")
    inputs = {}
    for name, (k, r) in values.items():
        z = np.column_stack(
            ((k - c.kappa_mean_from_train) / c.kappa_std_from_train, r / c.rho_scale_from_train)
        )
        inputs[name] = torch.from_numpy(z)
    return splits, inputs


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def field_values(kappa, rho, axis):
    fields = [evaluate_inputs(a, b, axis, axis) for a, b in zip(kappa, rho)]
    coefficient, source = zip(*fields)
    return np.stack(coefficient).reshape(len(fields), -1), np.stack(source).reshape(len(fields), -1)


class Quadrature:
    def __init__(self, count, kappa_coefficients, rho_coefficients, device):
        self.axis, self.weights_1d = gauss_rule(count)
        xy = np.stack(np.meshgrid(self.axis, self.axis, indexing="ij"), axis=-1)
        kappa, rho = field_values(kappa_coefficients, rho_coefficients, self.axis)
        weights = np.outer(self.weights_1d, self.weights_1d).ravel()
        self.points = torch.as_tensor(xy.reshape(-1, 2), device=device)
        self.metric = torch.as_tensor(np.sqrt(kappa * weights).repeat(2, axis=1), device=device)
        self.weighted_rho = torch.as_tensor(rho * weights, device=device)

    def reference_values(self, coefficients):
        return np.stack([evaluate_solution(c, self.axis, self.axis).ravel() for c in coefficients])
