"""Analytical dataset generation and evaluation metrics for the 2D Poisson benchmark."""

from __future__ import annotations

import numpy as np
import scipy.special as sp
import torch


def analytical_solution(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Exact solution of -Delta phi = exp(-(x^2 + y^2) / alpha^2) in 2D."""
    r2 = x**2 + y**2
    gamma_e = 0.5772156649015328
    result = np.zeros_like(x, dtype=np.float64)
    mask = r2 > 1e-12
    result[mask] = -alpha**2 / 4.0 * (-sp.expi(-r2[mask] / alpha**2) + np.log(r2[mask]))
    result[~mask] = alpha**2 / 4.0 * (gamma_e - 2.0 * np.log(alpha))
    return result


def grid_points(nx: int, ny: int, lx: float, ly: float) -> np.ndarray:
    """Uniform Cartesian grid on [-lx, lx] x [-ly, ly] including endpoints."""
    x, y = np.meshgrid(np.linspace(-lx, lx, nx), np.linspace(-ly, ly, ny))
    return np.stack((x.ravel(), y.ravel()), axis=-1)


def sample_widths(n_samples: int, lower: float, upper: float, seed: int) -> np.ndarray:
    """Sample Gaussian width parameters alpha uniformly from [lower, upper] using a fixed seed."""
    return np.random.RandomState(seed).uniform(lower, upper, size=n_samples)


def make_split_from_widths(
    grid_side: int,
    widths: np.ndarray,
    sensors: np.ndarray,
    device: torch.device,
    domain_half_width: float = 12.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build float32 branch/trunk tensors and reference fields for given widths."""
    points = grid_points(grid_side, grid_side, domain_half_width, domain_half_width)
    sensor_radius_sq = np.sum(sensors**2, axis=1)
    sensor_values = np.exp(-sensor_radius_sq[None, :] / (widths[:, None] ** 2))
    fields = np.stack([analytical_solution(points[:, 0], points[:, 1], float(w)) for w in widths])
    branch = torch.as_tensor(sensor_values, dtype=torch.float32, device=device)
    trunk = torch.as_tensor(points, dtype=torch.float32, device=device)
    reference = torch.as_tensor(fields, dtype=torch.float32, device=device)
    return branch, trunk, reference


def combine_bases(basis_values: list[torch.Tensor], scales: list[float]) -> torch.Tensor:
    """Combine multi-stage basis predictions weighted by stage scales."""
    values = torch.stack(basis_values, dim=1)
    weights = torch.tensor(
        scales[: len(basis_values)], dtype=values.dtype, device=values.device
    ).expand(values.shape[0], -1)
    return torch.einsum("bm,bmn->bn", weights, values)


def per_sample_relative_l2(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    reference_norm: torch.Tensor,
) -> torch.Tensor:
    """Compute per-sample discrete relative L2 error."""
    error_norm = torch.sqrt(torch.sum((prediction - reference) ** 2, dim=1))
    return error_norm / reference_norm
