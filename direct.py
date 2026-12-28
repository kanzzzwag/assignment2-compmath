"""Direct methods: determinant, Cramer's rule, Gaussian elimination, Gauss-Jordan."""

import numpy as np


def determinant(M):
    """Cofactor expansion along the first row (recursive)."""
    n = M.shape[0]
    if n == 1:
        return M[0, 0]
    total = 0.0
    for j in range(n):
        minor = np.delete(np.delete(M, 0, axis=0), j, axis=1)  # remove row 0 and column j
        total += (-1) ** j * M[0, j] * determinant(minor)
    return total


def cramer(A, b):
    """x_i = det(A_i) / det(A), where A_i is A with column i replaced by b."""
    det_A = determinant(A)
    if det_A == 0:
        raise ValueError("det(A) = 0, Cramer's rule cannot be used")
    x = np.zeros(len(b))
    for i in range(len(b)):
        A_i = A.copy()  # copy, so A itself is not changed
        A_i[:, i] = b
        x[i] = determinant(A_i) / det_A
    return x


def swap_pivot_row(M, c, k, show_steps=False):
    """Partial pivoting: move the row with the largest |value| in column k to row k."""
    pivot_row = k + np.argmax(np.abs(M[k:, k]))
    if pivot_row != k:
        M[[k, pivot_row]] = M[[pivot_row, k]]
        c[[k, pivot_row]] = c[[pivot_row, k]]
        if show_steps:
            print(f"  Swap rows {k + 1} and {pivot_row + 1}")


def print_augmented(M, c):
    for i in range(len(c)):
        print("    [" + "".join(f"{v:11.6f}" for v in M[i]) + f" | {c[i]:10.6f} ]")


def back_substitution(U, c):
    """Solve U x = c for upper triangular U, from the last row up."""
    n = len(c)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (c[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def gaussian_elimination(A, b, show_steps=False):
    """Make the matrix upper triangular, then back substitution."""
    U, c = A.copy(), b.copy()
    n = len(c)
    for k in range(n - 1):
        swap_pivot_row(U, c, k, show_steps)
        # Eliminate the entries below the pivot
        for i in range(k + 1, n):
            m = U[i, k] / U[k, k]
            if show_steps:
                print(f"  m{i + 1}{k + 1} = {U[i, k]:g} / {U[k, k]:g} = {m:.6f}")
            U[i, :] -= m * U[k, :]
            c[i] -= m * c[k]
        if show_steps:
            print(f"  After step {k + 1}:")
            print_augmented(U, c)
    return back_substitution(U, c)


def gauss_jordan(A, b):
    """Make the matrix the identity; then the right side is the solution."""
    M, c = A.copy(), b.copy()
    n = len(c)
    for k in range(n):
        swap_pivot_row(M, c, k)
        # Scale the pivot row so the pivot becomes 1
        pivot = M[k, k]
        M[k, :] /= pivot
        c[k] /= pivot
        # Eliminate column k in all other rows, above and below
        for i in range(n):
            if i != k:
                factor = M[i, k]
                M[i, :] -= factor * M[k, :]
                c[i] -= factor * c[k]
    return c
