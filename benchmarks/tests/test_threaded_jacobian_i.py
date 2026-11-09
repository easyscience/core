import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from benchmarks.harness.threaded_jacobian_i import FORMS_NOGIL
from benchmarks.harness.threaded_jacobian_i import fit_builtin
from benchmarks.harness.threaded_jacobian_i import fit_threaded
from benchmarks.harness.threaded_jacobian_i import forward_jacobian
from benchmarks.harness.threaded_jacobian_i import measure
from benchmarks.spikes.d_compiled.run_d import SIGMA
from benchmarks.spikes.d_compiled.run_d import _data


def _residual_for(function, x, y):
    return lambda p: (function(x, p) - y) / SIGMA


@pytest.fixture(scope='module')
def cell():
    return _data(3, 400)  # x, y, start: 9 parameters


def test_forward_jacobian_equals_scipys_two_point_jacobian(cell):
    x, y, start = cell
    residual = _residual_for(FORMS_NOGIL['numba_nogil'], x, y)
    expected = approx_derivative(residual, start, method='2-point')  # scipy's own routine (private module, pinned scipy)
    got = forward_jacobian(residual, start, residual(start), pool=None)
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_threaded_jacobian_is_bitwise_equal_to_the_serial_one(cell):
    from concurrent.futures import ThreadPoolExecutor

    x, y, start = cell
    residual = _residual_for(FORMS_NOGIL['numba_nogil'], x, y)
    f0 = residual(start)
    with ThreadPoolExecutor(max_workers=4) as pool:
        threaded = forward_jacobian(residual, start, f0, pool=pool)
    np.testing.assert_array_equal(threaded, forward_jacobian(residual, start, f0, pool=None))


@pytest.mark.parametrize('workers', [1, 2, 4])
def test_threaded_fit_equals_the_builtin_two_point_fit(cell, workers):
    x, y, start = cell
    function = FORMS_NOGIL['numba_nogil']
    reference = fit_builtin(function, x, y, start)
    row = fit_threaded(function, x, y, start, workers)
    assert reference['converged'] and row['converged']
    assert row['nfev'] == reference['nfev']
    np.testing.assert_allclose(row['chi2'], reference['chi2'], rtol=1e-6)
    np.testing.assert_allclose(row['p'], reference['p'], rtol=1e-4, atol=1e-8)


def test_jacobian_callback_reuses_the_residual_it_just_computed(cell):
    x, y, start = cell
    calls = []

    def function(xx, p):
        calls.append(1)
        return FORMS_NOGIL['numba_nogil'](xx, p)

    row = fit_threaded(function, x, y, start, workers=1)
    # one residual per evaluation plus n columns per Jacobian: a recomputed f0 would add one call per Jacobian
    assert len(calls) <= row['nfev'] + row['njev'] * start.size


def test_measure_rows_have_speedup_against_the_builtin_fit_and_an_equal_flag():
    rows = measure(k=3, n=400, forms=('numba_nogil',), worker_counts=(1, 2), repeats=1)
    assert [r['workers'] for r in rows] == [0, 1, 2]  # 0 = scipy's built-in differences
    assert rows[0]['speedup'] == pytest.approx(1.0)
    assert all(r['equal'] is True for r in rows)


def test_forms_that_start_their_own_thread_team_are_not_in_the_in_process_loop():
    from benchmarks.harness.threaded_jacobian_i import ALL_FORMS
    from benchmarks.harness.threaded_jacobian_i import OWN_POOL_FORMS

    assert not set(OWN_POOL_FORMS) & set(FORMS_NOGIL)
    assert set(OWN_POOL_FORMS) <= set(ALL_FORMS)
