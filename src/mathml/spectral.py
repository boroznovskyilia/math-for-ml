import numpy as np
from numpy.typing import NDArray
from scipy.sparse import spmatrix, sparray


def power_iteration(A: NDArray, x: NDArray, tol=1e-5, max_iter=10**5) -> NDArray:
    x_norm = np.linalg.norm(x)

    if x_norm == 0:
        return None

    x_old = x / x_norm

    for _ in range(max_iter):
        x_new = A @ x_old
        x_norm = np.linalg.norm(x_new)

        if x_norm == 0:
            return None

        x_new = x_new / x_norm

        if min(np.linalg.norm(x_new - x_old),
               np.linalg.norm(x_new + x_old)) < tol:
            return x_new

        x_old = x_new

    return None


def page_rank(
    A: spmatrix | sparray,
    alpha: float = 0.85,
    tol: float = 1e-5,
    max_iter: int = 10**5,
) -> NDArray[np.float64] | None:
    n = A.shape[0]
    r_old = np.full(n, 1 / n)

    out_degree = np.asarray(A.sum(axis=0)).ravel()
    dangling = out_degree == 0
    out_degree[dangling] = 1

    P = A.multiply(1 / out_degree).tocsr()

    for _ in range(max_iter):
        dangling_mass = r_old[dangling].sum()

        r_new = alpha * (P @ r_old + dangling_mass / n) + (1 - alpha) / n

        if np.linalg.norm(r_new - r_old, ord=1) < n * tol:
            return r_new

        r_old = r_new

    return None