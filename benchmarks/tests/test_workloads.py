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
    }


def test_dependents_follow_free_parameters():
    """The dependent-heavy workload really exercises the cascade (review: this was unverified)."""
    w = dependent_heavy(10, 100)
    free, dependents = w.obj.c0000, w.obj.d0000
    free.value = 1.25
    assert dependents.value == pytest.approx(2.5)


@pytest.mark.parametrize('n', [3, 12])
def test_native_function_matches_legacy_model(n):
    """Native f(x, p) with p in get_free_parameters() order equals the Parameter-reading model."""
    w = synthetic(n)
    assert w.native_fit_function is not None
    p = np.array([q.value for q in w.obj.get_free_parameters()])
    np.testing.assert_array_equal(w.native_fit_function(w.x, p), w.fit_function(w.x))


def test_no_native_function_for_dependents_and_multi():
    assert dependent_heavy(3, 5).native_fit_function is None
    assert multi_detector(2).native_fit_function is None
