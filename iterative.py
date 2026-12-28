"""Iterative methods: Jacobi, Gauss-Seidel, SOR."""

import numpy as np

TOLERANCE = 1e-6
MAX_SWEEPS = 100
OMEGA = 1.1


def residual_inf(A, x, b):
    """||b - Ax||_inf: the largest absolute error in one equation."""
    return np.linalg.norm(b - A @ x, np.inf)


def jacobi_sweep(A, b, x_old):
    """Every new value uses ONLY the old vector."""
    n = len(b)
    x_new = np.zeros(n)
    for i in range(n):
        sum_others = A[i] @ x_old - A[i, i] * x_old[i]
        x_new[i] = (b[i] - sum_others) / A[i, i]
    return x_new


def gauss_seidel_sweep(A, b, x_old):
    """A new value is used as soon as it is computed."""
    x = x_old.copy()
    for i in range(len(b)):
        sum_others = A[i] @ x - A[i, i] * x[i]  # x[j] is already new for j < i
        x[i] = (b[i] - sum_others) / A[i, i]
    return x


def sor_sweep(A, b, x_old, omega=OMEGA):
    """Gauss-Seidel value, then move further from the old value (omega > 1)."""
    x = x_old.copy()
    for i in range(len(b)):
        sum_others = A[i] @ x - A[i, i] * x[i]
        gauss_seidel_value = (b[i] - sum_others) / A[i, i]
        x[i] = (1 - omega) * x[i] + omega * gauss_seidel_value
    return x


def run_iterative(A, b, sweep):
    """Start from zero (not a sweep). Stop when residual < tolerance or after 100 sweeps."""
    x = np.zeros(len(b))
    for sweeps in range(1, MAX_SWEEPS + 1):
        x = sweep(A, b, x)
        residual = residual_inf(A, x, b)
        if residual < TOLERANCE:
            return x, residual, sweeps, "converged"
    return x, residual, MAX_SWEEPS, "max_iter"


def jacobi(A, b):
    return run_iterative(A, b, jacobi_sweep)


def gauss_seidel(A, b):
    return run_iterative(A, b, gauss_seidel_sweep)


def sor(A, b):
    return run_iterative(A, b, sor_sweep)
