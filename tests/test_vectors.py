from statistics import median
from timeit import repeat

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from mathml.vectors import cosine, l1, l2, l_inf, pairwise_cos


@pytest.mark.parametrize(("norm", "order"), [(l1, 1), (l2, 2), (l_inf, np.inf)])
def test_norm_matches_numpy(norm, order):
    vector = [-4.5, 0.0, 2.0]
    expected = np.linalg.norm(vector, ord=order)
    np.testing.assert_allclose(norm(vector), expected, atol=1e-9, rtol=0)


def test_cosine_matches_scipy():
    v1 = [-4.5, 0.0, 2.0]
    v2 = [1.0, 3.0, -0.5]
    expected = 1 - cdist([v1], [v2], metric="cosine")[0, 0]
    np.testing.assert_allclose(cosine(v1, v2), expected, atol=1e-9, rtol=0)


def pairwise_cos_loop(X):
    rows = X / np.linalg.norm(X, axis=1, keepdims=True)
    distances = np.empty((len(rows), len(rows)))
    for i, u in enumerate(rows):
        for j, v in enumerate(rows):
            distances[i, j] = 1 - (u @ v)
    return distances


def test_pairwise_cos_benchmark_1000x1000():
    X = np.random.default_rng(42).standard_normal((1000, 1000))
    expected = cdist(X, X, metric="cosine")

    # Первый вызов каждой реализации служит прогревом и проверкой результата.
    for implementation in (pairwise_cos, pairwise_cos_loop):
        np.testing.assert_allclose(implementation(X), expected, atol=1e-9, rtol=0)

    matrix_ms = 1000 * median(repeat(lambda: pairwise_cos(X), repeat=5, number=1))
    loop_ms = 1000 * median(repeat(lambda: pairwise_cos_loop(X), repeat=5, number=1))
    print(f"pairwise_cos — {matrix_ms:.2f} мс")
    print(f"Двойной цикл — {loop_ms:.2f} мс")
    print(f"Ускорение — {loop_ms / matrix_ms:.1f}×")
