import numpy as np
import pytest

pytest.importorskip('pymc')
pytest.importorskip('dynesty')

from benchmarks.harness.posterior import linear_design
from benchmarks.harness.posterior import linear_posterior
from benchmarks.harness.sampling_h import BACKENDS
from benchmarks.harness.sampling_h import meets_criterion
from benchmarks.harness.sampling_h import prepare
from benchmarks.harness.sampling_h import run_backend
from benchmarks.harness.workloads import WORKLOADS
from easyscience import global_object


@pytest.fixture(autouse=True)
def _clean():
    global_object.registry.clear()


def test_linear_workload_reference_is_the_exact_posterior():
    problem = prepare('quadratic')
    w = WORKLOADS['quadratic']()
    mean, cov = linear_posterior(linear_design(w), w.y, w.weights)
    assert problem.reference_kind == 'exact'
    np.testing.assert_allclose(problem.mean, mean, rtol=1e-10)
    np.testing.assert_allclose(problem.std, np.sqrt(np.diag(cov)), rtol=1e-10)


def test_prior_box_is_20_sigma_around_the_mean_when_a_bound_is_infinite_and_the_bounds_when_finite():
    unbounded = prepare('quadratic')
    np.testing.assert_allclose(unbounded.box_low, unbounded.mean - 20 * unbounded.std)
    np.testing.assert_allclose(unbounded.box_high, unbounded.mean + 20 * unbounded.std)
    bounded = prepare('synthetic-10')
    np.testing.assert_allclose(bounded.box_low, -10.0)
    np.testing.assert_allclose(bounded.box_high, 10.0)


def test_criterion_is_mean_within_a_tenth_sigma_and_std_within_ten_percent():
    assert meets_criterion(dict(max_mean_error_sigma=0.1, std_ratio_min=0.9, std_ratio_max=1.1))
    assert not meets_criterion(dict(max_mean_error_sigma=0.11, std_ratio_min=1.0, std_ratio_max=1.0))
    assert not meets_criterion(dict(max_mean_error_sigma=0.0, std_ratio_min=0.89, std_ratio_max=1.0))
    assert not meets_criterion(dict(max_mean_error_sigma=0.0, std_ratio_min=1.0, std_ratio_max=1.11))


def test_log_likelihood_differences_equal_the_negative_nllf_differences_of_the_bumps_problem():
    from easyscience.fitting.minimizers.bumps_utils import build_curve_problem
    from easyscience.fitting.samplers import DreamSampler

    problem = prepare('gaussian')
    w = WORKLOADS['gaussian']()
    sampler = DreamSampler(w.obj, w.fit_function)
    bumps_problem, _, _ = build_curve_problem(sampler, w.x, w.y, w.weights)
    rng = np.random.default_rng(0)
    start = np.array([p.value for p in w.native_parameters])
    points = [start * rng.uniform(0.9, 1.1, size=start.size) for _ in range(3)]
    nllf = []
    for point in points:
        bumps_problem.setp(point)
        nllf.append(bumps_problem.nllf())
    ours = [problem.log_likelihood(point) for point in points]
    np.testing.assert_allclose(np.diff(ours), -np.diff(nllf), rtol=1e-9)


@pytest.mark.parametrize('backend, budget', [('dream_stock', 1000), ('dream_fast', 1000), ('dynesty', 100), ('pymc', 600)])
def test_every_backend_returns_draws_by_parameters_near_the_exact_mean_in_native_order(backend, budget):
    problem = prepare('quadratic')
    run = run_backend(backend, problem, budget, seed=0)
    assert run.samples.shape[1] == 3 and np.isfinite(run.samples).all()
    assert run.seconds > 0
    assert run.weights is None or len(run.weights) == len(run.samples)
    weights = np.ones(len(run.samples)) if run.weights is None else run.weights
    mean = weights @ run.samples / weights.sum()
    assert np.max(np.abs(mean - problem.mean) / problem.std) < 4.0  # tiny budgets: only the order and scale are checked here


def test_the_backend_list_is_the_four_in_the_plan():
    assert set(BACKENDS) == {'dream_stock', 'dream_fast', 'dynesty', 'pymc'}


def test_long_run_reference_agrees_with_the_exact_posterior_on_a_linear_workload():
    from benchmarks.harness.sampling_h import set_long_run_reference

    exact = prepare('quadratic')
    problem = prepare('quadratic')
    problem.mean = problem.std = None
    set_long_run_reference(problem, dream_samples=16000, nlive=200)  # small budgets: this checks the bookkeeping, not precision
    assert problem.reference_kind.startswith('long_run')
    np.testing.assert_allclose((problem.mean - exact.mean) / exact.std, 0.0, atol=0.5)
    np.testing.assert_allclose(problem.std / exact.std, 1.0, atol=0.2)
