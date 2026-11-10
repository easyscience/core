import logging

import numpy as np
import pytest

from easyscience import Parameter
from easyscience import global_object
from easyscience._fast.fast_fitter import FastFitter
from easyscience._fast.iminuit_engine import IminuitFitter
from easyscience.base_classes import ModelBase
from easyscience.fitting.minimizers import FitError

pytest.importorskip('iminuit')


@pytest.fixture(autouse=True)
def _clean():
    global_object.registry.clear()


class Line(ModelBase):
    def __init__(self, m_max=10.0):
        super().__init__()
        self._m = Parameter(1.0, min=-10, max=m_max, fixed=False)
        self._c = Parameter(0.5, min=-10, max=10, fixed=False)

    @property
    def m(self):
        return self._m

    @property
    def c(self):
        return self._c


def data():
    x = np.linspace(0, 1, 50)
    rng = np.random.default_rng(1)
    return x, 3.0 * x - 1.0 + rng.normal(scale=0.01, size=x.size), np.full_like(x, 100.0)


def native(x, p):
    return p[0] * x + p[1]


def line_jacobian(p):  # closes over the real x, like a user's own derivative function
    x = data()[0]
    return np.stack([x, np.ones_like(x)], axis=1)


def both(m_max=10.0, **fit_kwargs):
    x, y, w = data()
    a, b = Line(m_max), Line(m_max)
    ref = FastFitter(a, native, parameters=[a.m, a.c]).fit(x, y, weights=w)
    got = IminuitFitter(b, native, parameters=[b.m, b.c]).fit(x, y, weights=w, **fit_kwargs)
    return ref, got, a, b


def test_equals_fast_lmfit_values_chi2_and_errors():
    ref, got, a, b = both()
    assert got.success
    assert got.chi2 == pytest.approx(ref.chi2, rel=1e-6)
    assert b.m.value == pytest.approx(a.m.value, rel=1e-4)
    assert b.c.value == pytest.approx(a.c.value, rel=1e-4)
    # errors follow lmfit's convention (covariance scaled by the reduced chi2)
    assert b.m.error == pytest.approx(a.m.error, rel=1e-2)
    assert b.c.error == pytest.approx(a.c.error, rel=1e-2)


def test_bound_is_respected_and_matches_lmfit():
    ref, got, a, b = both(m_max=2.0)  # truth is 3.0
    assert b.m.value <= 2.0 + 1e-12
    assert b.m.value == pytest.approx(a.m.value, abs=1e-4)
    assert got.chi2 == pytest.approx(ref.chi2, rel=1e-5)


def test_analytic_jacobian_gives_the_same_fit_with_fewer_function_calls():
    _, plain, _, b_plain = both()
    _, analytic, _, b_analytic = both(engine_kwargs={'jacobian': line_jacobian})
    assert analytic.chi2 == pytest.approx(plain.chi2, rel=1e-6)
    assert b_analytic.m.value == pytest.approx(b_plain.m.value, rel=1e-4)
    assert analytic.n_evaluations < plain.n_evaluations


def test_results_shape_is_the_usual_fitresults():
    _, got, _, b = both()
    assert len(got.p) == 2
    assert got.minimizer_engine.__name__ == 'IminuitLeastSquares'
    assert got.n_evaluations > 0
    assert got.y_calc.shape == got.y_obs.shape


def test_progress_callback_is_refused():
    x, y, w = data()
    model = Line()
    with pytest.raises(NotImplementedError):
        IminuitFitter(model, native, parameters=[model.m, model.c]).fit(
            x, y, weights=w, progress_callback=lambda _: None
        )


def test_model_exception_restores_values_and_raises_fiterror():
    x, y, w = data()
    model = Line()

    def broken(x, p):
        raise RuntimeError('boom')

    with pytest.raises(FitError):
        IminuitFitter(model, broken, parameters=[model.m, model.c]).fit(x, y, weights=w)
    assert (model.m.value, model.c.value) == (1.0, 0.5)


def test_fixed_parameter_keeps_its_value():
    x, y, w = data()
    model = Line()
    model.c.fixed = True
    model.c.value = 0.25
    fitter = IminuitFitter(model, lambda x, p: p[0] * x + 0.25, parameters=[model.m])
    fitter.fit(x, y, weights=w)
    assert model.c.value == 0.25


def test_errors_are_none_when_hesse_fails():
    x, y, w = data()
    model = Line()
    # the model ignores its parameters: the cost is flat and Minuit flags HESSE as failed (a merely degenerate model, e.g.
    # m + c, is NOT flagged by Minuit, so it is not covered here)
    result = IminuitFitter(
        model, lambda x, p: np.zeros_like(x), parameters=[model.m, model.c]
    ).fit(x, y, weights=w)
    assert not result.success
    assert model.m.error is None and model.c.error is None


def test_a_jacobian_of_the_wrong_shape_is_refused_even_when_it_is_square():
    x, y, w = data()
    model = Line()
    n = len(x)

    def transposed(p):
        return np.ones((2, n))

    with pytest.raises(FitError, match='shape'):
        IminuitFitter(model, native, parameters=[model.m, model.c]).fit(
            x, y, weights=w, engine_kwargs={'jacobian': transposed}
        )


def test_unknown_engine_kwargs_are_refused():
    x, y, w = data()
    model = Line()
    with pytest.raises(ValueError, match='jacobain'):
        IminuitFitter(model, native, parameters=[model.m, model.c]).fit(
            x, y, weights=w, engine_kwargs={'jacobain': line_jacobian}
        )


def test_a_parameter_pinned_at_a_bound_gets_no_error_and_the_other_keeps_its_error(caplog):
    logger = global_object.log.getLogger('fitting.fast')
    logger.addHandler(caplog.handler)
    logger.setLevel(logging.INFO)
    try:
        _, _, _, b = both(m_max=2.0)  # the truth m = 3.0 lies beyond the bound, so m ends at 2.0
    finally:
        logger.removeHandler(caplog.handler)
        logger.setLevel(logging.NOTSET)
    assert b.m.value == pytest.approx(2.0, abs=1e-6)
    assert b.m.error is None
    assert b.c.error is not None and b.c.error > 0
    assert any('bound' in r.getMessage() for r in caplog.records)
