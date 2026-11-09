import numpy as np
import pytest

from benchmarks.harness.independent_fits_i import DRIVERS
from benchmarks.harness.independent_fits_i import build_fitters
from benchmarks.harness.independent_fits_i import fit_bare
from benchmarks.harness.independent_fits_i import fit_prebuilt
from benchmarks.harness.independent_fits_i import measure
from benchmarks.harness.scipp_curve_fit import make_data
from easyscience import global_object


@pytest.fixture(autouse=True)
def _clean():
    global_object.registry.clear()


@pytest.fixture(scope='module')
def data():
    return make_data(6)[:3]


def test_pool_over_bare_least_squares_equals_the_serial_loop_exactly(data):
    serial = fit_bare(*data, workers=1)
    pooled = fit_bare(*data, workers=4)
    np.testing.assert_array_equal(pooled, serial)


def test_pool_over_prebuilt_fitters_equals_the_serial_run_of_the_same_fitters(data):
    serial = fit_prebuilt(*data, workers=1)
    global_object.registry.clear()
    pooled = fit_prebuilt(*data, workers=4)
    np.testing.assert_allclose(pooled, serial, rtol=1e-12)


def test_bare_and_fitter_paths_agree_on_the_fitted_values(data):
    np.testing.assert_allclose(fit_prebuilt(*data, workers=1), fit_bare(*data, workers=1), rtol=1e-4)


def test_fitted_values_recover_the_true_width_at_the_largest_q(data):
    energy, y, sigma = data
    values = fit_bare(energy, y, sigma, workers=2)
    assert values.shape == (6, 3)
    assert values[-1, 2] == pytest.approx(make_data(6)[3][-1], rel=0.25)  # the first Q's width is below the resolution


def test_a_failing_fit_raises_instead_of_being_swallowed_by_the_pool(data):
    energy, y, sigma = data
    bad = y.copy()
    bad[2, :] = np.nan
    with pytest.raises(Exception):
        fit_bare(energy, bad, sigma, workers=4)


def test_build_fitters_returns_one_fitter_and_parameter_set_per_q(data):
    fitters = build_fitters(*data)
    assert len(fitters) == 6 and all(len(parameters) == 3 for _, parameters in fitters)


def test_measure_rows_have_equal_flag_and_speedup_against_serial_of_the_same_kind():
    rows = measure(n_q=6, worker_counts=(1, 2), repeats=1)
    assert {r['driver'] for r in rows} == set(DRIVERS)
    for r in rows:
        assert r['equal'] is True
        if r['workers'] == 1:
            assert r['speedup'] == pytest.approx(1.0)


def test_measure_refuses_a_worker_list_that_does_not_start_with_the_serial_reference():
    with pytest.raises(ValueError, match='start with 1'):
        measure(n_q=4, worker_counts=(2, 4), repeats=1)
