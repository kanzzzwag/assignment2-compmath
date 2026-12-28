"""
Computational Mathematics, Assignment 2: Linear systems and matrix methods.
Team T5: Batyrkhan Kanapiya, Meirkhan Kulantayev, Yersultan Sansyzbay.
Run: python main.py  (solves P1-P5, prints results, writes results.csv, runs the checks)
"""

import csv
import json
import math

import numpy as np

from checks import check_results
from direct import cramer, gaussian_elimination, gauss_jordan, print_augmented
from iterative import jacobi, gauss_seidel, sor, gauss_seidel_sweep, residual_inf
from matrix_methods import newton_schulz_inverse, jacobi_rotation_eigen

CSV_FILE = "results.csv"

DIRECT_METHODS = [("Cramer", cramer), ("Gaussian elimination", gaussian_elimination),
                  ("Gauss-Jordan", gauss_jordan)]
ITERATIVE_METHODS = [("Jacobi", jacobi), ("Gauss-Seidel", gauss_seidel), ("SOR (omega=1.1)", sor)]


def get_linear_systems():
    """P1, P2, P3 as (name, A, b)."""
    return [
        ("P1", np.array([[1, 1, 1], [2, -3, 4], [3, 4, 5]], dtype=float),
         np.array([9, 13, 40], dtype=float)),
        ("P2", np.array([[10, 1, 1], [2, 10, 1], [2, 2, 10]], dtype=float),
         np.array([12, 13, 14], dtype=float)),
        ("P3", np.array([[5, 1, 1, 1], [1, 7, 1, 1], [1, 1, 6, 1], [1, 1, 1, 4]], dtype=float),
         np.array([4, 12, -5, -6], dtype=float)),
    ]


B = np.array([[1, 10, 1], [2, 0, 1], [3, 3, 2]], dtype=float)  # P4
C = np.array([[5, 0, 1], [0, -2, 0], [1, 0, 5]], dtype=float)   # P5


def make_row(problem, method, result, residual, updates, status):
    return {"problem": problem, "method": method, "result": result,
            "residual": residual, "updates": updates, "status": status}


def solve_linear_systems():
    """All six methods on P1-P3: 18 rows."""
    rows = []
    for name, A, b in get_linear_systems():
        for method_name, method in DIRECT_METHODS:
            x = method(A, b)
            rows.append(make_row(name, method_name, x.tolist(), residual_inf(A, x, b), "", "completed"))
        for method_name, method in ITERATIVE_METHODS:
            x, residual, sweeps, status = method(A, b)
            rows.append(make_row(name, method_name, x.tolist(), residual, sweeps, status))
    return rows


def write_csv(rows):
    """Vectors, matrices and eigenpairs are stored as JSON text."""
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["problem", "method", "result", "residual", "updates", "status"])
        for r in rows:
            writer.writerow([r["problem"], r["method"], json.dumps(r["result"]),
                             f"{r['residual']:.6e}", r["updates"], r["status"]])


def vector_text(v):
    return "[" + ", ".join(f"{value:.6g}" for value in v) + "]"


def print_matrix(M):
    for row in M:
        print("    [" + "".join(f"{value:13.8f}" for value in row) + " ]")


def print_linear_table(rows):
    print(f"{'Problem':<8}{'Method':<22}{'Solution x':<42}{'Residual':<12}{'Sweeps':<8}Status")
    for r in rows:
        print(f"{r['problem']:<8}{r['method']:<22}{vector_text(r['result']):<42}"
              f"{r['residual']:<12.3e}{str(r['updates']):<8}{r['status']}")


def print_diagonal_dominance():
    print("\nDiagonal dominance: |a_ii| vs sum of |a_ij|, j != i")
    for name, A, b in get_linear_systems():
        diagonal = np.abs(np.diag(A))
        others = np.sum(np.abs(A), axis=1) - diagonal
        verdict = "strictly dominant" if np.all(diagonal > others) else "NOT dominant"
        pairs = ", ".join(f"{d:g} vs {o:g}" for d, o in zip(diagonal, others))
        print(f"  {name}: {pairs} -> {verdict}")


def print_hand_checks():
    name, A, b = get_linear_systems()[1]  # P2
    print("\nHAND CHECK 1: Gaussian elimination on P2")
    print_augmented(A, b)
    x = gaussian_elimination(A, b, show_steps=True)
    print(f"  Back substitution: x = {vector_text(x)}")

    print("\nHAND CHECK 2: first Gauss-Seidel sweep on P2 from (0, 0, 0)")
    x = gauss_seidel_sweep(A, b, np.zeros(3))
    print(f"  x = {x[0]:.6f}, y = {x[1]:.6f}, z = {x[2]:.6f}, residual = {residual_inf(A, x, b):.6e}")


def main():
    # P1-P3
    rows = solve_linear_systems()
    print_linear_table(rows)
    print_diagonal_dominance()
    print_hand_checks()

    # P4
    X, residual, updates, status = newton_schulz_inverse(B)
    print("\nP4: inverse of B, Newton-Schulz order three (option A)")
    print_matrix(X)
    print(f"  ||I - BX||_inf = {residual:.6e}, updates = {updates}, status = {status}")
    rows.append(make_row("P4", "Newton-Schulz", X.tolist(), residual, updates, status))

    # P5
    Q, D, theta, eigenpairs, dominant, residual = jacobi_rotation_eigen(C)
    print(f"\nP5: one Jacobi rotation in the (1,3) plane (option B), theta = {math.degrees(theta):g} degrees")
    print("  Q =")
    print_matrix(Q)
    print("  Q^T C Q =")
    print_matrix(D)
    for i, (lam, v) in enumerate(eigenpairs):
        print(f"  lambda{i + 1} = {lam:.6f}, v{i + 1} = {vector_text(v)}")
    print(f"  Dominant: lambda = {dominant[0]:.6f}, v = {vector_text(dominant[1])}")
    print(f"  Residual max ||Cv - lambda v||_2 = {residual:.6e}")
    p5_result = {
        "Q": Q.tolist(),
        "QtCQ": D.tolist(),
        "eigenpairs": [{"lambda": lam, "vector": v.tolist()} for lam, v in eigenpairs],
        "dominant": {"lambda": dominant[0], "vector": dominant[1].tolist()},
    }
    rows.append(make_row("P5", "Jacobi rotation", p5_result, residual, 1, "completed"))

    write_csv(rows)
    print(f"\nWrote {len(rows)} rows to {CSV_FILE}")

    direct_names = [name for name, method in DIRECT_METHODS]
    direct_rows = [r for r in rows if r["method"] in direct_names]
    check_results(get_linear_systems(), direct_rows, B, X, C,
                  [lam for lam, v in eigenpairs], CSV_FILE)


if __name__ == "__main__":
    main()
