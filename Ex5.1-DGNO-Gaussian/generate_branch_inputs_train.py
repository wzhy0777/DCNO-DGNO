"""Training data utilities: Gauss-Legendre nodes, cell-center sensors, and moment-matching source."""
import numpy as np


def generate_gauss_points(Lx: float, Ly: float, nq: int):
    """Generate 2D Gauss-Legendre quadrature nodes and weights on [-Lx, Lx] x [-Ly, Ly]."""
    x1d, w1d = np.polynomial.legendre.leggauss(nq)
    x = x1d * Lx
    y = x1d * Ly

    Wx, Wy = np.meshgrid(w1d * Lx, w1d * Ly, indexing="ij")
    W2d = Wx * Wy
    Xq, Yq = np.meshgrid(x, y, indexing="ij")
    return Xq, Yq, W2d, x, y


def generate_sensor_points(L: float, n_sensor: int):
    """Generate n_sensor x n_sensor equal-square cell centers on [-L, L]^2."""
    dx = 2.0 * L / n_sensor
    c1d = -L + (np.arange(n_sensor) + 0.5) * dx
    Xs, Ys = np.meshgrid(c1d, c1d, indexing="ij")
    return Xs, Ys


def sample_train_alphas(sample_num: int = 100, seed: int = 142) -> np.ndarray:
    """Sample training widths independently from U(1, 5)."""
    rng = np.random.RandomState(seed)
    return np.sort(rng.uniform(1.0, 5.0, sample_num))


def moment_matching_source(m: int, sigma: float, X: np.ndarray, Y: np.ndarray, sigma_g: float = 2.0):
    """Compute density rho, moment-matching auxiliary density rho_mm, and residual f = rho - rho_mm."""
    r2 = X**2 + Y**2
    rho = np.exp(-r2 / sigma**2)

    # Full-space analytical moments of exp(-r^2 / sigma^2) up to order 4.
    mass = np.pi * sigma**2
    variance = sigma**2 / 2.0
    moments = {(i, j): 0.0 for i in range(5) for j in range(5 - i)}
    moments[(0, 0)] = mass
    moments[(2, 0)] = moments[(0, 2)] = mass * variance
    moments[(4, 0)] = moments[(0, 4)] = 3.0 * mass * variance**2
    moments[(2, 2)] = mass * variance**2

    coefficients = {(0, 0): moments[(0, 0)]}
    if m >= 1:
        coefficients[(1, 0)] = -moments[(1, 0)]
        coefficients[(0, 1)] = -moments[(0, 1)]
    if m >= 2:
        coefficients[(2, 0)] = (moments[(2, 0)] - sigma_g**2 * coefficients[(0, 0)]) / 2.0
        coefficients[(1, 1)] = moments[(1, 1)]
        coefficients[(0, 2)] = (moments[(0, 2)] - sigma_g**2 * coefficients[(0, 0)]) / 2.0
    if m >= 3:
        coefficients[(3, 0)] = (-moments[(3, 0)] - 3.0 * sigma_g**2 * coefficients[(1, 0)]) / 6.0
        coefficients[(2, 1)] = (-moments[(2, 1)] - sigma_g**2 * coefficients[(0, 1)]) / 2.0
        coefficients[(1, 2)] = (-moments[(1, 2)] - sigma_g**2 * coefficients[(1, 0)]) / 2.0
        coefficients[(0, 3)] = (-moments[(0, 3)] - 3.0 * sigma_g**2 * coefficients[(0, 1)]) / 6.0
    if m >= 4:
        coefficients[(4, 0)] = (
            moments[(4, 0)] - 3.0 * sigma_g**4 * coefficients[(0, 0)] - 12.0 * sigma_g**2 * coefficients[(2, 0)]
        ) / 24.0
        coefficients[(3, 1)] = (moments[(3, 1)] - 3.0 * sigma_g**2 * coefficients[(1, 1)]) / 6.0
        coefficients[(2, 2)] = (
            moments[(2, 2)]
            - sigma_g**4 * coefficients[(0, 0)]
            - 2.0 * sigma_g**2 * (coefficients[(2, 0)] + coefficients[(0, 2)])
        ) / 4.0
        coefficients[(1, 3)] = (moments[(1, 3)] - 3.0 * sigma_g**2 * coefficients[(1, 1)]) / 6.0
        coefficients[(0, 4)] = (
            moments[(0, 4)] - 3.0 * sigma_g**4 * coefficients[(0, 0)] - 12.0 * sigma_g**2 * coefficients[(0, 2)]
        ) / 24.0

    def gaussian_derivative(x, y, deriv_x, deriv_y):
        G = 1.0 / (2.0 * np.pi * sigma_g**2) * np.exp(-(x**2 + y**2) / (2.0 * sigma_g**2))
        if deriv_x == 0 and deriv_y == 0:
            return G

        def hermite(n, t):
            if n == 0:
                return 1.0
            if n == 1:
                return t
            if n == 2:
                return t**2 - 1.0
            if n == 3:
                return t**3 - 3.0 * t
            if n == 4:
                return t**4 - 6.0 * t**2 + 3.0
            return t * hermite(n - 1, t) - (n - 1) * hermite(n - 2, t)

        scale = 1.0 / sigma_g
        hx = (-scale) ** deriv_x * hermite(deriv_x, x * scale) if deriv_x > 0 else 1.0
        hy = (-scale) ** deriv_y * hermite(deriv_y, y * scale) if deriv_y > 0 else 1.0
        return hx * hy * G

    rho_mm = np.zeros_like(X, dtype=float)
    for (i, j), gamma in coefficients.items():
        if abs(gamma) > 1e-12:
            rho_mm += gamma * gaussian_derivative(X, Y, i, j)

    f = rho - rho_mm
    return rho, rho_mm, f, coefficients


def generate_branch_inputs_train(
    L: float,
    nq: int,
    sample_num: int = 100,
    n_sensor: int = 10,
    train_seed: int = 142,
):
    """Build quadrature source terms f(x_q) and sensor evaluations rho(s_l) for training."""
    Xq, Yq, Wq, _, _ = generate_gauss_points(L, L, nq)
    Xs, Ys = generate_sensor_points(L, n_sensor)
    alphas = sample_train_alphas(sample_num, seed=train_seed)

    f_values = np.zeros((sample_num, nq * nq), dtype=float)
    rho_sensors = np.zeros((sample_num, n_sensor * n_sensor), dtype=float)
    for i, alpha in enumerate(alphas):
        _, _, f_q, _ = moment_matching_source(4, alpha, Xq, Yq)
        rho_s = np.exp(-(Xs**2 + Ys**2) / alpha**2)
        f_values[i, :] = f_q.ravel()
        rho_sensors[i, :] = rho_s.ravel()

    return Xq, Yq, Wq, f_values, rho_sensors, alphas
