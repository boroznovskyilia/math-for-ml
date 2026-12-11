import numpy as np
from numpy.typing import ArrayLike, NDArray


def l1(v: ArrayLike) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.sum(np.abs(v)))


def l2(v: ArrayLike) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.sqrt(np.sum(v ** 2)))


def l_inf(v: ArrayLike) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.max(np.abs(v)))


def cosine(v1: ArrayLike, v2: ArrayLike) -> float:
    """Косинусное сходство. Для нулевого вектора результат равен NaN."""
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    length1, length2 = l2(v1), l2(v2)
    if length1 == 0 or length2 == 0:
        return np.nan
    return float(np.dot(v1 / length1, v2 / length2))


def pairwise_cos(X: ArrayLike) -> NDArray[np.float64]:
    X = np.asarray(X, dtype=np.float64)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    X_norm = X / norm
    X_dot = X_norm @ X_norm.T
    return 1 - X_dot
    
