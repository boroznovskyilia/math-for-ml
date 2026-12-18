import numpy as np
from numpy.typing import ArrayLike, NDArray


def lstsq_normal(a: ArrayLike, b: ArrayLike) -> NDArray:
    a = np.asarray(a)
    b = np.asarray(b)
    return np.linalg.solve(a.T @ a, a.T @ b)


def lstsq_qr(a: ArrayLike, b: ArrayLike) -> NDArray:
    a = np.asarray(a)
    b = np.asarray(b)
    q, r = np.linalg.qr(a)
    return np.linalg.solve(r, q.T @ b)


def lstsq_svd(a: ArrayLike, b: ArrayLike) -> NDArray:
    a = np.asarray(a)
    b = np.asarray(b)
    U, S, Vh = np.linalg.svd(a, full_matrices=False)
    
    tol = np.finfo(S.dtype).eps * max(a.shape[0], a.shape[1]) * S.max()
    
    mask = S > tol
    S_inv = np.zeros_like(S)
    S_inv[mask] = 1 / S[mask]
    
    return Vh.T @ (S_inv * (U.T @ b))