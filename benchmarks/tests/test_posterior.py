import numpy as np
import pytest

from benchmarks.harness.posterior import accuracy
from benchmarks.harness.posterior import effective_sample_size
from benchmarks.harness.posterior import kish_effective_sample_size
from benchmarks.harness.posterior import linear_design
from benchmarks.harness.posterior import linear_posterior
from benchmarks.harness.workloads import WORKLOADS


def test_linear_posterior_matches_the_normal_equations_on_a_tiny_problem():
    design = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    y = np.array([1.0, 3.0, 5.0])  # exactly y = 1 + 2 t
    mean, cov = linear_posterior(design, y, weights=np.array([2.0, 2.0, 2.0]))
    np.testing.assert_allclose(mean, [1.0, 2.0], atol=1e-12)
    np.testing.assert_allclose(cov, np.linalg.inv(4.0 * design.T @ design), rtol=1e-12)


@pytest.mark.parametrize('name', ['quadratic', 'synthetic-10'])
def test_linear_design_reproduces_the_native_model(name):
    w = WORKLOADS[name]()
    p = np.array([q.value for q in w.native_parameters])
    np.testing.assert_allclose(linear_design(w) @ p, w.native_fit_function(w.x, p), rtol=1e-12)


def test_ess_of_independent_samples_is_about_n():
    samples = np.random.default_rng(0).normal(size=(20000, 2))
    ess = effective_sample_size(samples)
    assert ess == pytest.approx([20000, 20000], rel=0.15)


def test_ess_of_an_ar1_chain_matches_the_closed_form():
    phi, n = 0.9, 100000
    noise = np.random.default_rng(1).normal(size=n)
    chain = np.empty(n)
    chain[0] = noise[0]
    for i in range(1, n):
        chain[i] = phi * chain[i - 1] + noise[i]
    expected = n * (1 - phi) / (1 + phi)  # about 5263
    assert effective_sample_size(chain[:, None])[0] == pytest.approx(expected, rel=0.2)


def test_kish_ess_of_equal_weights_is_n_and_of_one_dominant_weight_is_about_one():
    assert kish_effective_sample_size(np.ones(500)) == pytest.approx(500)
    assert kish_effective_sample_size(np.array([1e6, 1, 1, 1])) == pytest.approx(1.0, abs=1e-3)


def test_accuracy_reports_mean_error_in_sigma_and_std_ratio_with_and_without_weights():
    rng = np.random.default_rng(2)
    samples = rng.normal(loc=[1.0, 5.0], scale=[0.5, 2.0], size=(40000, 2))
    result = accuracy(samples, mean_exact=np.array([1.0, 5.0]), std_exact=np.array([0.5, 2.0]))
    assert result['max_mean_error_sigma'] < 0.05
    assert 0.97 < result['std_ratio_min'] <= result['std_ratio_max'] < 1.03
    shifted = accuracy(samples + np.array([0.5, 0.0]), mean_exact=np.array([1.0, 5.0]), std_exact=np.array([0.5, 2.0]))
    assert shifted['max_mean_error_sigma'] == pytest.approx(1.0, abs=0.05)  # 0.5 / 0.5
    weighted = accuracy(np.vstack([samples, samples + 100.0]), mean_exact=np.array([1.0, 5.0]), std_exact=np.array([0.5, 2.0]),
                        weights=np.r_[np.ones(len(samples)), np.zeros(len(samples))])
    assert weighted['max_mean_error_sigma'] < 0.05  # zero-weight samples do not count
