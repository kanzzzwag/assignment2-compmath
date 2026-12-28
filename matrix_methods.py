"""P4: inverse by Newton-Schulz (option A). P5: eigenpairs by one Jacobi rotation (option B)."""

import math

import numpy as np

TOLERANCE = 1e-6
MAX_UPDATES = 100


def newton_schulz_inverse(B):
    """X_new = X (I + R + R^2) with R = I - BX."""
    I = np.eye(B.shape[0])
    norm_1 = np.max(np.sum(np.abs(B), axis=0))    # largest absolute column sum
    norm_inf = np.max(np.sum(np.abs(B), axis=1))  # largest absolute row sum
    X = B.T / (norm_1 * norm_inf)                 # this start makes ||R|| < 1
    updates = 0
    while True:
        R = I - B @ X
        residual = np.max(np.sum(np.abs(R), axis=1))
        if residual < TOLERANCE:
            return X, residual, updates, "converged"
        if updates == MAX_UPDATES:
            return X, residual, updates, "max_iter"
        X = X @ (I + R + R @ R)
        updates += 1


def jacobi_rotation_eigen(C, p=0, q=2):
    """One rotation in the (p, q) plane, here (1,3), that makes C_pq and C_qp zero."""
    # tan(2 theta) = 2 C_pq / (C_pp - C_qq); C_pp = C_qq gives 45 degrees
    theta = 0.5 * math.atan2(2 * C[p, q], C[p, p] - C[q, q])
    Q = np.eye(C.shape[0])
    Q[p, p] = Q[q, q] = math.cos(theta)
    Q[p, q] = -math.sin(theta)
    Q[q, p] = math.sin(theta)
    D = Q.T @ C @ Q

    # Diagonal entry i pairs with column i of Q
    eigenpairs = [(D[i, i], Q[:, i].copy()) for i in range(C.shape[0])]
    dominant = max(eigenpairs, key=lambda pair: abs(pair[0]))
    residual = max(np.linalg.norm(C @ v - lam * v, 2) for lam, v in eigenpairs)
    return Q, D, theta, eigenpairs, dominant, residual
