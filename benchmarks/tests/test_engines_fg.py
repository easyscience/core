import numpy as np
import pytest

from benchmarks.harness.engines_fg import jacobian_for
from benchmarks.harness.workloads import WORKLOADS


@pytest.mark.parametrize('name', ['quadratic', 'gaussian', 'synthetic-10'])
def test_analytic_jacobian_matches_finite_differences_of_the_native_model(name):
    w = WORKLOADS[name]()
    p = np.array([q.value for q in w.native_parameters], dtype=float)
    expected = np.empty((len(w.x), p.size))
    for i in range(p.size):
        step = 1e-6 * max(1.0, abs(p[i]))
        up, down = p.copy(), p.copy()
        up[i] += step
        down[i] -= step
        expected[:, i] = (w.native_fit_function(w.x, up) - w.native_fit_function(w.x, down)) / (2 * step)
    np.testing.assert_allclose(jacobian_for(w)(p), expected, rtol=1e-5, atol=1e-7)


def test_workloads_without_a_jacobian_return_none():
    assert jacobian_for(WORKLOADS['qens-10']()) is None
