import numpy as np
import pytest

from easyscience import Fitter

from benchmarks.harness.workloads import WORKLOADS
from benchmarks.harness.workloads import dependent_heavy
from benchmarks.harness.workloads import multi_detector
from benchmarks.harness.workloads import synthetic


@pytest.mark.parametrize('n_free', [10, 100, 1000])
def test_synthetic_free_parameter_count(n_free):
    assert len(synthetic(n_free).obj.get_free_parameters()) == n_free


def test_dependent_heavy_counts():
    w = dependent_heavy(10, 100)
    assert len(w.obj.get_free_parameters()) == 10
    dependents = [p for p in w.obj.get_all_parameters() if not p.independent]
    assert len(dependents) == 100


def test_multi_detector_shapes():
    w = multi_detector(4)
    assert len(w.x) == len(w.y) == len(w.weights) == len(w.fit_function) == 4
    for x, y, wt in zip(w.x, w.y, w.weights):
        assert x.shape == y.shape == wt.shape


def test_deterministic():
    np.testing.assert_array_equal(synthetic(10, seed=3).y, synthetic(10, seed=3).y)


def test_synthetic_small_fit_succeeds():
    w = synthetic(10)
    result = Fitter(w.obj, w.fit_function).fit(w.x, w.y, weights=w.weights)
    assert result.success


def test_registry_names():
    assert set(WORKLOADS) == {
        'synthetic-10', 'synthetic-100', 'synthetic-1000',
        'dependent-10x100', 'dependent-100x1000', 'multi-4', 'multi-64',
        'quadratic', 'gaussian', 'qens-10', 'qens-40', 'qens-qtb-40',
    }


def test_dependents_follow_free_parameters():
    """The dependent-heavy workload really exercises the cascade (review: this was unverified)."""
    w = dependent_heavy(10, 100)
    free, dependents = w.obj.c0000, w.obj.d0000
    free.value = 1.25
    assert dependents.value == pytest.approx(2.5)


@pytest.mark.parametrize('n', [3, 12])
def _native_matches_legacy(w):
    p = np.array([q.value for q in w.native_parameters])
    if w.multi:
        for model, native, x in zip(w.fit_function, w.native_fit_function, w.x):
            np.testing.assert_allclose(native(x, p), model(x), rtol=1e-12)
    else:
        np.testing.assert_allclose(w.native_fit_function(w.x, p), w.fit_function(w.x), rtol=1e-12)


@pytest.mark.parametrize('name', ['synthetic-10', 'quadratic', 'gaussian', 'multi-4', 'qens-10', 'qens-qtb-40'])
def test_native_function_matches_legacy_model(name):
    """Native f(x, p), p in native_parameters order, equals the Parameter-reading model at the start values."""
    w = WORKLOADS[name]()
    assert w.native_fit_function is not None
    _native_matches_legacy(w)


@pytest.mark.parametrize('name', ['synthetic-10', 'quadratic', 'gaussian', 'multi-4', 'qens-10', 'qens-qtb-40'])
def test_native_parameters_are_exactly_the_free_parameters(name):
    w = WORKLOADS[name]()
    objs = w.obj if w.multi else [w.obj]
    free = {q.unique_name for o in objs for q in o.get_free_parameters()}
    assert {q.unique_name for q in w.native_parameters} == free
    assert len(w.native_parameters) == len(free) == w.n_free


def test_no_native_function_for_dependent_heavy():
    assert dependent_heavy(3, 5).native_fit_function is None


def test_qens_widths_are_dependent_and_follow_D():
    w = WORKLOADS['qens-10']()
    model = w.obj[0]
    before = model.gamma000.value
    model.D.value = model.D.value * 2
    assert model.gamma000.value != before


def test_qtb_workload_has_the_stated_structure():
    w = WORKLOADS['qens-qtb-40']()
    assert len(w.x) == 40 and w.n_free == 45 and len(w.native_parameters) == 45
    attached = {p.unique_name: p for m in w.obj for p in m.get_all_parameters() if not p.independent}
    assert len(attached) == 20 + 2  # widths per (Q, T) and shifts per field; D_T and tau_T are reached through their dependency maps
    middle = {s.unique_name for p in attached.values() for s in p._dependency_map.values() if not s.independent}
    assert len(middle) == 4 + 4  # D_T and tau_T per temperature: the second level of the chain


def test_qtb_dependents_follow_the_free_parameters_through_three_levels():
    w = WORKLOADS['qens-qtb-40']()
    slope = w.native_parameters[2]
    attached = {p.unique_name: p for m in w.obj for p in m.get_all_parameters() if not p.independent}
    before = {k: v.value for k, v in attached.items()}
    slope.value = 1.2  # reaches D_T and tau_T (a diamond) and from them every width
    changed = sum(before[k] != attached[k].value for k in before)
    assert changed == 5 * 3  # the widths of 5 Q values at the 3 temperatures below the reference; the field shifts do not depend on it


# --- Test K: which parameters each spectrum reads ---
QENS_NAMES = ['qens-10', 'qens-40', 'qens-qtb-40']


def probe_uses(workload, p, rel=1e-3):
    """Perturb each parameter and mark the spectra whose output changes."""
    uses = np.zeros((len(workload.x), len(p)), bool)
    base = [f(x, p) for f, x in zip(workload.native_fit_function, workload.x)]
    for j in range(len(p)):
        shifted = p.copy()
        shifted[j] += rel * max(1.0, abs(p[j]))
        for i, (f, x) in enumerate(zip(workload.native_fit_function, workload.x)):
            uses[i, j] = np.any(f(x, shifted) != base[i])
    return uses


@pytest.mark.parametrize('name', QENS_NAMES)
def test_declared_pattern_covers_the_probed_pattern(name):
    w = WORKLOADS[name]()
    start = np.array([q.value for q in w.native_parameters])
    other = start * np.random.default_rng(3).uniform(0.7, 1.3, start.size)
    for p in (start, other):
        assert np.all(probe_uses(w, p) <= w.native_uses)  # declaring more than needed is allowed, less is not


@pytest.mark.parametrize('name', QENS_NAMES)
def test_a_too_sparse_pattern_is_detected(name):
    w = WORKLOADS[name]()
    start = np.array([q.value for q in w.native_parameters])
    too_sparse = w.native_uses.copy()
    too_sparse[0, 0] = False  # the first shared parameter is read by spectrum 0
    assert not np.all(probe_uses(w, start) <= too_sparse)


@pytest.mark.parametrize('name', QENS_NAMES)
def test_declared_matrix_shape_matches_workload(name):
    w = WORKLOADS[name]()
    assert w.native_uses.shape == (len(w.x), len(w.native_parameters)) and w.native_uses.dtype == bool
