"""Check our results with numpy.linalg. This is the ONLY file that uses solve/det/inv/eig."""

import csv

import numpy as np

from direct import determinant


def report(label, ok):
    print(f"  {label:<55} {'PASS' if ok else 'FAIL'}")
    return ok


def check_results(systems, direct_rows, B, X, C, eigenvalues, csv_file):
    print("\nCHECK WITH numpy.linalg")
    results = []
    for name, A, b in systems:
        results.append(report(f"{name} determinant vs np.linalg.det", np.isclose(determinant(A), np.linalg.det(A))))

    solutions = {name: np.linalg.solve(A, b) for name, A, b in systems}
    for row in direct_rows:
        ok = np.allclose(row["result"], solutions[row["problem"]])
        results.append(report(f"{row['problem']} {row['method']} vs np.linalg.solve", ok))

    results.append(report("P4 inverse vs np.linalg.inv", np.allclose(X, np.linalg.inv(B), atol=1e-6)))
    numpy_values = sorted(np.linalg.eig(C)[0].real)
    results.append(report("P5 eigenvalues vs np.linalg.eig", np.allclose(sorted(eigenvalues), numpy_values)))

    with open(csv_file, newline="", encoding="utf-8") as f:
        count = len(list(csv.DictReader(f)))
    results.append(report(f"{csv_file} has {count} data rows (expected 20)", count == 20))

    print("ALL CHECKS PASS" if all(results) else "SOME CHECKS FAIL")
