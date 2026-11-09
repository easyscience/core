import pytest

pytest.importorskip('lmfit')
lmfit_overhead = pytest.importorskip('benchmarks.harness.lmfit_overhead')


def test_every_driver_reaches_the_same_chi2_on_a_multi_dataset_workload():
    """Regression: the harness once passed list-valued x/y of a multi-dataset workload to a single-dataset fitter."""
    rows = lmfit_overhead.measure('qens-10', repeats=1)
    chi2 = [row['chi2'] for row in rows.values()]
    assert max(chi2) == pytest.approx(min(chi2), rel=1e-6)


def test_the_three_lmfit_rows_use_the_same_number_of_evaluations():
    """Covariance on/off and the stubbed uncertainty step must not change the optimisation path."""
    rows = lmfit_overhead.measure('qens-10', repeats=1)
    assert len({row['evaluations'] for label, row in rows.items() if label.startswith('lmfit')}) == 1
