"""Shared data, Gaussian convolution reference, network layers and metrics."""

import hashlib
import json
import math

import numpy as np
import torch
from torch import nn


HALF_BOX = 8.0
MODE_COUNT = 4
TRUNK_SCALES = (8, 10, 12, 14, 16, 18, 20)


def grid(size):
    axis = np.linspace(-HALF_BOX, HALF_BOX, size)
    return np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)


def draw_sources(rng, count, shift=False):
    modes = np.arange(1, MODE_COUNT + 1)
    decay = (modes[:, None] ** 2 + modes[None, :] ** 2) ** -0.5
    coefficients = rng.uniform(-1, 1, (count, MODE_COUNT, MODE_COUNT)) * decay
    translations = rng.uniform(2, 4, (count, 2)) * rng.choice([-1, 1], (count, 2)) if shift else np.zeros((count, 2))
    return coefficients, translations


def sine_factors(points, translations):
    frequencies = np.arange(1, MODE_COUNT + 1) * np.pi / (2 * HALF_BOX)
    phase = (points[None, :, :] - translations[:, None, :] + HALF_BOX)[..., None]
    values = np.sin(phase * frequencies)
    return values[:, :, 0], values[:, :, 1], frequencies


def source_values(sources, points):
    coefficients, translations = sources
    sx, sy, _ = sine_factors(points, translations)
    return np.einsum("bpi,bij,bpj->bp", sx, coefficients, sy, optimize=True)


def kernel_values(kernels, points):
    variance = kernels[:, 0, None] ** 2
    distance_squared = np.sum((points[None, :, :] - kernels[:, None, 1:]) ** 2, axis=-1)
    return np.exp(-0.5 * distance_squared / variance) / (2 * np.pi * variance)


def paired_reference(sources, kernels, points):
    coefficients, translations = sources
    sx, sy, frequencies = sine_factors(points, translations + kernels[:, 1:])
    attenuation = np.exp(-0.5 * (kernels[:, :1] * frequencies) ** 2)
    return np.einsum("bpi,bij,bpj->bp", sx * attenuation[:, None, :], coefficients,
                     sy * attenuation[:, None, :], optimize=True)


def cartesian_reference(sources, kernels, points):
    coefficients, translations = sources
    fields = [paired_reference((coefficients, translations), np.broadcast_to(kernel, (len(coefficients), 3)), points)
              for kernel in kernels]
    return np.stack(fields, axis=1)


def check_reference():
    rng = np.random.default_rng(54)
    nodes, weights = np.polynomial.hermite.hermgauss(48)
    offsets = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 2)
    weights = np.outer(weights, weights).ravel() / np.pi
    points = rng.uniform(-HALF_BOX, HALF_BOX, (16, 2))
    sources = draw_sources(rng, 3, shift=True)
    kernels = np.array([[1.0, 0.0, 0.0], [2.0, -0.8, 0.3], [2.5, 0.4, -0.6]])
    reference = paired_reference(sources, kernels, points)
    integral = []
    for index, (sigma, x_center, y_center) in enumerate(kernels):
        samples = points[:, None] - [x_center, y_center] + math.sqrt(2) * sigma * offsets
        source = tuple(values[index:index + 1] for values in sources)
        values = source_values(source, samples.reshape(-1, 2)).reshape(len(points), -1)
        integral.append(values @ weights)
    error = np.linalg.norm(reference - integral) / np.linalg.norm(reference)
    if error > 1e-12:
        raise RuntimeError(f"Independent Gauss–Hermite reference check failed: {error:.3e}")
    return float(error)


class MLP(nn.Module):
    def __init__(self, input_dim, width, depth, rank, activation, scale, normalized_tanh=False, first_scale=None):
        super().__init__()
        self.hidden = nn.ModuleList(nn.Linear(dim, width) for dim in [input_dim] + [width] * (depth - 1))
        self.output = nn.Linear(width, rank)
        self.activation = torch.sin if activation == "sin" else torch.tanh
        self.scale = scale
        self.layer_scales = (scale if first_scale is None else first_scale,) + (scale,) * (depth - 1)
        self.divisor = scale if activation == "tanh" and normalized_tanh else 1.0
        for index, layer in enumerate(self.hidden):
            if activation == "sin":
                bound = 1 / layer.in_features if index == 0 else math.sqrt(6 / layer.in_features) / scale
                nn.init.uniform_(layer.weight, -bound, bound)
            else:
                gain = 1 / scale if index and not normalized_tanh else 1
                nn.init.xavier_uniform_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def features(self, x):
        for layer, scale in zip(self.hidden, self.layer_scales):
            x = self.activation(scale * layer(x)) / self.divisor
        return x

    def forward(self, x):
        return self.output(self.features(x))


def measure(prediction, target, weights):
    err = torch.linalg.vector_norm((prediction - target) * weights, dim=-1)
    norm = torch.linalg.vector_norm(target * weights, dim=-1)
    return (err / norm).cpu().numpy()


def statistics(values):
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(np.max(values))}


def draw_kernels(rng, count, center_range, extrapolate=False):
    sigma = rng.uniform(1, 2, (count, 1))
    if extrapolate:
        sigma = np.concatenate((rng.uniform(0.75, 0.95, (count // 2, 1)),
                                rng.uniform(2.05, 2.5, (count - count // 2, 1))))
        rng.shuffle(sigma, axis=0)
    centers = rng.uniform(-center_range, center_range, (count, 2))
    return np.concatenate((sigma, centers), axis=-1)


def save_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def seed_streams(seed):
    domains = ("initialization", "batches", "training", "validation", "test", "confirmation")
    seeds = {name: int(child.generate_state(1, dtype=np.uint64)[0])
             for name, child in zip(domains, np.random.SeedSequence(seed).spawn(len(domains)))}
    for name in ("initialization", "batches"):
        seeds[f"{name}_by_stage"] = [int(child.generate_state(1, dtype=np.uint64)[0])
                                     for child in np.random.SeedSequence(seeds[name]).spawn(len(TRUNK_SCALES))]
    return seeds


def generators(seed, count):
    return [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(count)]


def hash_samples(sources, kernels):
    fingerprint = hashlib.sha256()
    for values in (*sources, kernels):
        fingerprint.update(np.asarray(values, dtype="<f8", order="C").tobytes())
    return fingerprint.hexdigest()
