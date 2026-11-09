"""
Equality of the compiled Gaussian-sum forms with the NumPy form, and the guards of ``run_d``
(skipped until the extensions are built: ``python -m benchmarks.spikes.d_compiled.build``).
"""

import numpy as np
import pytest

forms = pytest.importorskip('benchmarks.spikes.d_compiled.forms', reason='extensions or numba missing (fast-spike-env)')
run_d = pytest.importorskip('benchmarks.spikes.d_compiled.run_d')

CASES = [(1, 1), (1, 1000), (11, 1000), (33, 5001), (333, 100)]
OTHERS = [n for n in forms.FORMS if n != 'numpy_loop']


def _data(k, n, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n)
    p = np.empty(3 * k)
    p[0::3], p[1::3], p[2::3] = rng.uniform(0.5, 1.5, k), rng.uniform(0.0, 1.0, k), rng.uniform(0.02, 0.2, k)
    return x, p


@pytest.mark.parametrize('name', OTHERS)
@pytest.mark.parametrize('k,n', CASES)
def test_form_equals_numpy_loop(name, k, n):
    # the fast-math forms may reassociate sums and use a vectorised exp: still required to agree to 1e-10
    x, p = _data(k, n)
    reference = forms.FORMS['numpy_loop'](x, p)
    np.testing.assert_allclose(forms.FORMS[name](x, p), reference, rtol=1e-10, atol=1e-12 * max(1.0, np.abs(reference).max()))


@pytest.mark.parametrize('name', list(forms.FORMS))
def test_forms_do_not_modify_inputs_and_return_a_fresh_float64_array(name):
    x, p = _data(11, 200)
    x0, p0 = x.copy(), p.copy()
    out = forms.FORMS[name](x, p)
    assert out.dtype == np.float64 and out.shape == x.shape
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(p, p0)


@pytest.mark.parametrize('name', [n for n in forms.FORMS if n.startswith(('cython', 'numba'))])
def test_compiled_forms_accept_non_contiguous_input(name):
    _, p = _data(11, 400)
    contiguous = np.linspace(0, 1, 800)[::2].copy()
    view = np.linspace(0, 1, 800)[::2]  # same values, strided
    np.testing.assert_allclose(forms.FORMS[name](view, p), forms.FORMS['numpy_loop'](contiguous, p), rtol=1e-10)


def test_pilot_is_a_known_form():
    assert forms.PILOT in forms.FORMS


# --- guards of the runner ---
def _row(chi2=100.0, p=(1.0, 2.0), converged=True):
    return dict(chi2=chi2, p=list(p), converged=converged)


def test_check_equal_accepts_equal_fits_and_names_the_reason_otherwise():
    reference = _row()
    assert run_d.check_equal(reference, _row(chi2=100.0 * (1 + 1e-8))) is None
    assert 'chi2' in run_d.check_equal(reference, _row(chi2=101.0))
    assert 'values' in run_d.check_equal(reference, _row(p=(1.0, 2.1)))
    assert 'cap' in run_d.check_equal(reference, _row(converged=False))
    assert 'reference' in run_d.check_equal(_row(converged=False), _row())


def test_estimate_counts_the_jacobian_calls_that_scipys_nfev_does_not():
    n_params = 99
    assert run_d.max_nfev(n_params) == 40 * 100
    # one counted residual evaluation is followed by up to n_params finite-difference calls (observed: nfev=125 took 40 s)
    assert run_d.estimate_fit_seconds(0.02, n_params) == pytest.approx(0.02 * run_d.max_nfev(n_params) * (n_params + 1))


@pytest.mark.parametrize('k', [1, 11, 33, 333])
def test_truth_gaussians_are_well_separated(k):
    p = run_d.truth(k)
    spacing = 1.0 / k
    assert p[2::3].max() <= 0.2 * spacing  # width is at most a fifth of the spacing: neighbours barely overlap
    assert len(p) == 3 * k


def test_fit_cells_have_ten_times_more_points_than_parameters():
    assert all(n >= 10 * 3 * k for k, n in run_d.FIT_CELLS)


def test_emit_appends_one_json_line_per_row(tmp_path):
    out = tmp_path / 'rows.jsonl'
    run_d.emit(str(out), {'a': 1})
    run_d.emit(str(out), {'b': [1, 2]})
    assert out.read_text().splitlines() == ['{"a": 1}', '{"b": [1, 2]}']


def test_model_call_handles_single_and_multi_dataset_workloads():
    from types import SimpleNamespace

    p0 = np.array([2.0])
    single = SimpleNamespace(multi=False, native_fit_function=lambda x, p: x * p[0], x=np.array([1.0, 2.0]))
    multi = SimpleNamespace(multi=True, native_fit_function=[lambda x, p: x + p[0], lambda x, p: x * p[0]],
                            x=[np.array([1.0]), np.array([3.0])])
    np.testing.assert_array_equal(run_d.model_call(single, p0)(), [2.0, 4.0])
    first, second = run_d.model_call(multi, p0)()
    np.testing.assert_array_equal(first, [3.0])
    np.testing.assert_array_equal(second, [6.0])


def test_reliability_flag_rejects_a_wide_spread():
    assert run_d.is_reliable(1.0, 0.1)
    assert not run_d.is_reliable(1.0, 0.5)


def test_time_call_full_reports_cpu_use_and_reliability_keys():
    result = run_d.time_call_full(lambda: sum(range(10_000)), budget=0.05)
    assert set(result) == {'median_s', 'spread_s', 'reliable', 'cpu_per_wall'}
    assert result['median_s'] > 0 and result['cpu_per_wall'] > 0


def test_actual_threads_follows_the_configured_count_for_parallel_forms_and_is_one_for_serial_ones():
    assert forms.actual_threads('numpy_loop') == 1
    assert forms.actual_threads('cython_exact') == 1
    assert forms.actual_threads('scipp_vectorised') is None
    assert forms.actual_threads('cython_exact_openmp') >= 1
    assert forms.actual_threads('numba_fastmath_parallel') >= 1


def test_system_snapshot_has_the_expected_keys():
    assert {'governor', 'mean_mhz', 'n_cpus', 'load_1min'} <= set(run_d.system_snapshot())  # grew in system_state.py


def test_cpus_for_uses_one_cpu_per_core_first_then_siblings():
    assert run_d.cpus_for(1, 12) == {0}
    assert run_d.cpus_for(6, 12) == {0, 2, 4, 6, 8, 10}
    assert run_d.cpus_for(12, 12) == set(range(12))
    assert run_d.cpus_for(99, 12) == set(range(12))
