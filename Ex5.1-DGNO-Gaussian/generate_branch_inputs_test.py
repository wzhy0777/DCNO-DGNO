"""Analytical moment-matching potential phi_mm and exact 2D Poisson potential for evaluation."""
import numpy as np
import scipy.special as sp
from generate_branch_inputs_train import moment_matching_source


def W_function(x: np.ndarray, y: np.ndarray, sigma_g: float) -> np.ndarray:
    """Analytical convolution W(x) = (K * G)(x) for the 2D Poisson kernel and Gaussian G."""
    r = np.sqrt(x**2 + y**2)
    mask = r < 1e-10
    result = np.zeros_like(r, dtype=float)

    r_valid = r[~mask]
    if len(r_valid) > 0:
        term = r_valid**2 / (2.0 * sigma_g**2)
        result[~mask] = -1.0 / (4.0 * np.pi) * (sp.exp1(term) + 2.0 * np.log(r_valid))

    if np.any(mask):
        gamma_e = 0.5772156649015328
        result[mask] = -1.0 / (4.0 * np.pi) * (-gamma_e + np.log(2.0 * sigma_g**2))

    return result


def W_derivative(x, y, deriv_x: int, deriv_y: int, sigma_g: float) -> np.ndarray:
    """Analytical partial derivatives of W(x, y) for orders (0,0), (2,0), (0,2), (4,0), (0,4), (2,2)."""
    if (deriv_x, deriv_y) == (0, 0):
        return W_function(np.asarray(x), np.asarray(y), sigma_g)

    x = np.asarray(x)
    y = np.asarray(y)
    r2 = x**2 + y**2
    r = np.sqrt(r2)
    mask = r < 1e-10
    result = np.zeros_like(r, dtype=float)

    sigma2 = sigma_g**2
    exp_term = np.exp(-r2 / (2.0 * sigma2))

    if np.any(~mask):
        xv = x[~mask]
        yv = y[~mask]
        rv = r[~mask]
        r2v = r2[~mask]
        expv = exp_term[~mask]

        if (deriv_x, deriv_y) == (2, 0):
            result[~mask] = (
                expv
                * (
                    -xv**2 * (yv**2 - sigma2 * (np.exp(r2v / (2 * sigma2)) - 1))
                    - sigma2 * yv**2 * (np.exp(r2v / (2 * sigma2)) - 1)
                    - xv**4
                )
                / (2 * np.pi * rv**4 * sigma2)
            )
        elif (deriv_x, deriv_y) == (0, 2):
            result[~mask] = (
                expv
                * (
                    -xv**2 * (sigma2 * (np.exp(r2v / (2 * sigma2)) - 1) + yv**2)
                    + sigma2 * yv**2 * (np.exp(r2v / (2 * sigma2)) - 1)
                    - yv**4
                )
                / (2 * np.pi * rv**4 * sigma2)
            )
        elif (deriv_x, deriv_y) == (4, 0):
            result[~mask] = (
                expv
                * (
                    xv**4
                    * (
                        6 * sigma2**3 * (np.exp(r2v / (2 * sigma2)) - 1)
                        - yv**6
                        + 12 * sigma2 * yv**4
                        + 15 * sigma2**2 * yv**2
                    )
                    + 3
                    * sigma2
                    * xv**2
                    * yv**2
                    * (
                        -12 * sigma2**2 * (np.exp(r2v / (2 * sigma2)) - 1)
                        + 2 * yv**4
                        + 5 * sigma2 * yv**2
                    )
                    + 6 * sigma2**3 * yv**4 * (np.exp(r2v / (2 * sigma2)) - 1)
                    - xv**10
                    - 3 * xv**8 * yv**2
                    - 3 * xv**6 * (yv**2 - sigma2) ** 2
                    - 3 * sigma2**2 * yv**6
                )
                / (2 * np.pi * rv**8 * sigma2**3)
            )
        elif (deriv_x, deriv_y) == (0, 4):
            result[~mask] = (
                expv
                * (
                    -3
                    * xv**4
                    * (
                        -2 * sigma2**3 * (np.exp(r2v / (2 * sigma2)) - 1)
                        + yv**6
                        - 4 * sigma2 * yv**4
                        - 5 * sigma2**2 * yv**2
                    )
                    - 3
                    * xv**2
                    * yv**2
                    * (
                        12 * sigma2**3 * (np.exp(r2v / (2 * sigma2)) - 1)
                        + yv**6
                        - 2 * sigma2 * yv**4
                        - 5 * sigma2**2 * yv**2
                    )
                    - yv**4
                    * (
                        -6 * sigma2**3 * (np.exp(r2v / (2 * sigma2)) - 1)
                        + yv**6
                        + 3 * sigma2**2 * yv**2
                    )
                    - xv**6 * (3 * sigma2**2 + yv**4 - 6 * sigma2 * yv**2)
                )
                / (2 * np.pi * rv**8 * sigma2**3)
            )
        elif (deriv_x, deriv_y) == (2, 2):
            result[~mask] = (
                expv
                * (
                    -3
                    * xv**4
                    * (
                        2 * sigma2**3 * (np.exp(r2v / (2 * sigma2)) - 1)
                        + yv**6
                        + 2 * sigma2 * yv**4
                        + 5 * sigma2**2 * yv**2
                    )
                    - xv**2
                    * yv**2
                    * (
                        -36 * sigma2**3 * (np.exp(r2v / (2 * sigma2)) - 1)
                        + yv**6
                        + 2 * sigma2 * yv**4
                        + 15 * sigma2**2 * yv**2
                    )
                    + sigma2
                    * yv**4
                    * (
                        -6 * sigma2**2 * (np.exp(r2v / (2 * sigma2)) - 1)
                        + yv**4
                        + 3 * sigma2 * yv**2
                    )
                    + xv**8 * (sigma2 - yv**2)
                    + xv**6 * (3 * sigma2**2 - 3 * yv**4 - 2 * sigma2 * yv**2)
                )
                / (2 * np.pi * rv**8 * sigma2**3)
            )
        else:
            raise ValueError(f"Unsupported derivative order: {(deriv_x, deriv_y)}")

    if np.any(mask):
        if (deriv_x, deriv_y) in [(2, 0), (0, 2)]:
            result[mask] = -1.0 / (4.0 * np.pi * sigma2)
        elif (deriv_x, deriv_y) in [(4, 0), (0, 4)]:
            result[mask] = 3.0 / (8.0 * np.pi * sigma2**2)
        elif (deriv_x, deriv_y) == (2, 2):
            result[mask] = 1.0 / (8.0 * np.pi * sigma2**2)
        else:
            raise ValueError(f"Unsupported derivative order at origin: {(deriv_x, deriv_y)}")

    return result


def analytical_solution(x: np.ndarray, y: np.ndarray, sigma: float) -> np.ndarray:
    """Exact solution of Example 5.1: 2D Poisson potential of exp(-(x^2+y^2)/sigma^2)."""
    r2 = x**2 + y**2
    gamma_e = 0.5772156649015328
    safe_r2 = np.where(r2 < 1e-12, 1e-12, r2)
    result = np.zeros_like(x, dtype=float)
    mask = r2 > 1e-12
    result[mask] = -(sigma**2) / 4.0 * (-sp.expi(-r2[mask] / sigma**2) + np.log(safe_r2[mask]))
    result[~mask] = (sigma**2) / 4.0 * (gamma_e - 2.0 * np.log(sigma))
    return result


def evaluate_spmm_on_points(m: int, sigma: float, X: np.ndarray, Y: np.ndarray, sigma_g: float = 2.0):
    """Evaluate residual source f, analytical correction phi_mm, and exact potential on arbitrary (X, Y)."""
    rho, rho_mm, f, coefficients = moment_matching_source(m, sigma, X, Y, sigma_g=sigma_g)

    phi_mm = np.zeros_like(X, dtype=float)
    for (i, j), gamma in coefficients.items():
        if abs(gamma) > 1e-12:
            phi_mm += gamma * W_derivative(X, Y, i, j, sigma_g)

    phi_exact = analytical_solution(X, Y, sigma)
    return rho, rho_mm, f, phi_mm, phi_exact
