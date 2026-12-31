"""Double-precision reference solutions for Example 5.5."""

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import csr_matrix, kron


INPUT_MODES = 4
KAPPA_AMPLITUDE = 0.6
SPLIT_NAMES = ("train", "test")
_INPUT_INDICES = np.arange(1, INPUT_MODES + 1, dtype=np.float64)
RHO_MODE_SCALE = 1.0 / np.sqrt(_INPUT_INDICES[:, None] ** 2 + _INPUT_INDICES[None, :] ** 2)
KAPPA_MODE_SCALE = KAPPA_AMPLITUDE * RHO_MODE_SCALE / RHO_MODE_SCALE.sum()


def sample_inputs(seed, counts):
    """Draw independent fields, returning cosine and unnormalized sine coefficients."""
    if len(counts) != len(SPLIT_NAMES) or min(counts) < 1:
        raise ValueError(
            "Provide positive sample counts for the train and test splits."
        )
    split_seeds = np.random.SeedSequence(seed).spawn(len(SPLIT_NAMES))
    samples = {}
    for split, count, split_seed in zip(SPLIT_NAMES, counts, split_seeds):
        kappa_seed, rho_seed = split_seed.spawn(2)
        shape = (count, INPUT_MODES, INPUT_MODES)
        kappa = np.random.default_rng(kappa_seed).uniform(-0.5, 0.5, size=shape)
        rho = np.random.default_rng(rho_seed).uniform(-0.5, 0.5, size=shape)
        samples[split] = (kappa * KAPPA_MODE_SCALE, rho * RHO_MODE_SCALE)
    return samples


def gauss_rule(size):
    """One-dimensional Gauss–Legendre nodes and weights on [0, 1]."""
    nodes, weights = leggauss(size)
    return (nodes + 1.0) / 2.0, weights / 2.0


def _angles(points, count):
    return np.multiply.outer(points, np.pi * np.arange(1, count + 1))


def evaluate_inputs(kappa_coefficients, rho_coefficients, x, y):
    """Evaluate the input fields on the tensor grid with axes x and y."""
    kappa_x = np.cos(_angles(x, kappa_coefficients.shape[0]))
    kappa_y = np.cos(_angles(y, kappa_coefficients.shape[1]))
    rho_x = np.sin(_angles(x, rho_coefficients.shape[0]))
    rho_y = np.sin(_angles(y, rho_coefficients.shape[1]))
    return 1.0 + kappa_x @ kappa_coefficients @ kappa_y.T, rho_x @ rho_coefficients @ rho_y.T


def evaluation_matrix(points, order):
    """Evaluate the L2-normalized sine basis at a one-dimensional point set."""
    return np.sqrt(2.0) * np.sin(_angles(points, order))


def evaluate_solution(coefficients, x, y):
    """Evaluate the reference expansion on arbitrary tensor-grid coordinates."""
    sine_x = evaluation_matrix(x, coefficients.shape[0])
    sine_y = evaluation_matrix(y, coefficients.shape[1])
    return sine_x @ coefficients @ sine_y.T


class SineGalerkin:
    """Separable Dirichlet basis with exact modal integration of the stiffness."""

    def __init__(self, order, kappa_modes=INPUT_MODES):
        if order < 1 or kappa_modes < 1:
            raise ValueError("The spectral order and coefficient mode count must be positive.")
        self.order = order
        self.kappa_modes = kappa_modes
        frequencies = np.pi * np.arange(1, order + 1, dtype=np.float64)
        diagonal = frequencies[:, None] ** 2 + frequencies[None, :] ** 2
        self.diagonal = diagonal.reshape(-1, 1)
        self.corrections = self._coefficient_matrices(frequencies)

    def _coefficient_matrices(self, frequencies):
        modes = np.arange(1, self.order + 1)
        differences = np.abs(modes[:, None] - modes[None, :])
        sums = modes[:, None] + modes[None, :]
        derivative_scale = np.outer(frequencies, frequencies)
        mass, stiffness = [], []
        for mode in range(1, self.kappa_modes + 1):
            difference_match = (differences == mode).astype(np.float64)
            sum_match = (sums == mode).astype(np.float64)
            mass.append(csr_matrix((difference_match - sum_match) / 2.0))
            stiffness.append(csr_matrix(derivative_scale * (difference_match + sum_match) / 2.0))
        return tuple(
            kron(stiff_x, mass_y, format="csr") + kron(mass_x, stiff_y, format="csr")
            for mass_x, stiff_x in zip(mass, stiffness)
            for mass_y, stiff_y in zip(mass, stiffness)
        )


class StrongResidual:
    """Evaluate the differential residual independently of stiffness assembly."""

    def __init__(self, order, kappa_modes=INPUT_MODES):
        # The residual has sine modes up to order + kappa_modes in each dimension.
        # The discrete sine orthogonality on the interior grid integrates its square.
        size = order + kappa_modes
        self.spacing = 1.0 / (size + 1)
        self.points = self.spacing * np.arange(1, size + 1)
        self.sine = evaluation_matrix(self.points, order)
        frequencies = np.pi * np.arange(1, order + 1)
        self.derivative = np.sqrt(2.0) * np.cos(_angles(self.points, order)) * frequencies
        self.eigenvalues = frequencies[:, None] ** 2 + frequencies[None, :] ** 2
        self.kappa_cosine = np.cos(_angles(self.points, kappa_modes))
        self.kappa_derivative = -np.sin(_angles(self.points, kappa_modes)) * (
            np.pi * np.arange(1, kappa_modes + 1)
        )

    def error_bound(self, a, b, coefficients):
        dphi_x = self.derivative @ coefficients @ self.sine.T
        dphi_y = self.sine @ coefficients @ self.derivative.T
        minus_laplacian = self.sine @ (self.eigenvalues * coefficients) @ self.sine.T
        cosine, derivative = self.kappa_cosine, self.kappa_derivative
        kappa = 1.0 + cosine @ a @ cosine.T
        kappa_x = derivative @ a @ cosine.T
        kappa_y = cosine @ a @ derivative.T
        rho_x = np.sin(_angles(self.points, b.shape[0]))
        rho_y = np.sin(_angles(self.points, b.shape[1]))
        rho = rho_x @ b @ rho_y.T
        residual = rho - kappa * minus_laplacian + kappa_x * dphi_x + kappa_y * dphi_y
        residual_norm = self.spacing * np.linalg.norm(residual)
        # The first Dirichlet eigenvalue of the unit square is 2*pi**2.
        kappa_lower_bound = 1.0 - np.abs(a).sum()
        absolute_error_bound = residual_norm / (2.0 * np.pi**2 * kappa_lower_bound)
        solution_norm_lower_bound = np.linalg.norm(coefficients) - absolute_error_bound
        if solution_norm_lower_bound > 0.0:
            relative_error_bound = absolute_error_bound / solution_norm_lower_bound
        else:
            relative_error_bound = np.inf if absolute_error_bound else 0.0
        return relative_error_bound


@lru_cache(None)
def solver():
    return SineGalerkin(32), StrongResidual(32)


def solve(a, b):
    """Batched fixed-point solve using the diagonal Poisson preconditioner."""
    s, checkref = solver()
    sol = []
    for i in range(0, len(a), 64):
        bb = b[i : i + 64]
        aa = a[i : i + 64].reshape(len(bb), -1)
        rhs = np.zeros((32, 32, len(bb)))
        rhs[:4, :4] = bb.transpose(1, 2, 0) * 0.5
        rhs = rhs.reshape(-1, len(bb))
        D = s.diagonal
        y = rhs / D
        for _ in range(18):
            res = rhs.copy()
            for w, C in zip(aa.T, s.corrections):
                res -= (C @ y) * w
            y = res / D
        sol.extend(y.T.reshape(-1, 32, 32))
    bounds = np.array([checkref.error_bound(k, r, z) for k, r, z in zip(a, b, sol)])
    if not np.max(bounds) < 1.0e-9:
        raise ArithmeticError("Reference error bound exceeds tolerance")
    return np.array(sol), bounds
