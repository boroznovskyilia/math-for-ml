import numpy as np
import pytest

from mathml.lstsq import lstsq_normal, lstsq_qr, lstsq_svd


@pytest.fixture
def well_conditioned_system():
    rng = np.random.default_rng(42)
    a = rng.standard_normal((100, 5))
    b = rng.standard_normal(a.shape[0])
    expected = np.linalg.lstsq(a, b, rcond=None)[0]
    return a, b, expected


@pytest.mark.parametrize("solver", [lstsq_normal, lstsq_qr, lstsq_svd])
def test_lstsq_matches_numpy(solver, well_conditioned_system):
    a, b, expected = well_conditioned_system
    actual = solver(a, b)

    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
