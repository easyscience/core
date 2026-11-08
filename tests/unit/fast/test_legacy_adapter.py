import logging

import numpy as np
import pytest

from easyscience import Fitter
from easyscience import Parameter
from easyscience import global_object
from easyscience._fast.legacy_adapter import LegacyFastFitter
from easyscience.base_classes import ModelBase
from easyscience.fitting.minimizers import FitError


@pytest.fixture(autouse=True)
def _clean():
    global_object.registry.clear()


class Line(ModelBase):
    def __init__(self, with_dependent=False, expression='2 * m', unit=''):
        super().__init__()
        self._m = Parameter(1.0, min=-10, max=10, fixed=False, unit=unit)
        self._c = Parameter(0.5, min=-10, max=10, fixed=False)
        self._d = None
        if with_dependent:
            self._d = Parameter(0.0)
            self._d.make_dependent_on(expression, {'m': self._m})

    @property
    def m(self):
        return self._m

    @property
    def c(self):
        return self._c

    def __call__(self, x):
        extra = 0.0 if self._d is None else 1e-3 * self._d.value
        return self.m.value * x + self.c.value + extra


def data():
    x = np.linspace(0, 1, 50)
    rng = np.random.default_rng(1)
    return x, 3.0 * x - 1.0 + rng.normal(scale=0.01, size=x.size), np.full_like(x, 100.0)


def stock_and_fast(with_dependent=False, **kwargs):
    x, y, w = data()
    a, b = Line(with_dependent, **kwargs), Line(with_dependent, **kwargs)
    stock = Fitter(a, a).fit(x, y, weights=w)
    fitter = LegacyFastFitter(b, b)
    return stock, fitter.fit(x, y, weights=w), fitter, a, b


def test_eligible_model_equals_stock_and_uses_fast_path():
    stock, fast, fitter, a, b = stock_and_fast()
    assert fitter.used_fast_path is True
    assert fast.n_evaluations == stock.n_evaluations
    assert fast.chi2 == pytest.approx(stock.chi2, rel=1e-10)
    assert b.m.value == pytest.approx(a.m.value, rel=1e-10)
    assert b.m.error == pytest.approx(a.m.error, rel=1e-8)


def test_dependent_falls_back_equals_stock_and_logs_reason(caplog):
    logger = global_object.log.getLogger('fitting.fast')
    logger.addHandler(caplog.handler)
    logger.setLevel(logging.INFO)
    try:
        stock, fast, fitter, a, b = stock_and_fast(with_dependent=True, expression='m if m.value > 0 else -m')
    finally:
        logger.removeHandler(caplog.handler)
        logger.setLevel(logging.NOTSET)
    assert fitter.used_fast_path is False
    assert fast.n_evaluations == stock.n_evaluations
    assert fast.chi2 == pytest.approx(stock.chi2, rel=1e-10)
    assert any('fallback' in r.getMessage().lower() for r in caplog.records)


def test_no_observer_notifications_during_the_loop():
    x, y, w = data()
    model = Line()
    calls = []
    for p in (model.m, model.c):
        original = p._notify_observers
        p._notify_observers = lambda original=original: (calls.append(1), original())
    LegacyFastFitter(model, model).fit(x, y, weights=w)
    assert len(calls) <= 4  # final write-back only: value and error of 2 parameters, not one per iteration


def test_model_exception_restores_values_and_raises_fiterror():
    model = Line()

    def broken(x):
        raise RuntimeError('boom')

    x, y, w = data()
    with pytest.raises(FitError):
        LegacyFastFitter(model, broken).fit(x, y, weights=w)
    assert (model.m.value, model.c.value) == (1.0, 0.5)


def test_compilable_dependent_uses_fast_path_equals_stock_and_stays_consistent():
    stock, fast, fitter, a, b = stock_and_fast(with_dependent=True)  # '2 * m', dimensionless
    assert fitter.used_fast_path is True
    assert fast.n_evaluations == stock.n_evaluations
    assert fast.chi2 == pytest.approx(stock.chi2, rel=1e-10)
    # after the fit the full cascade has run: value, variance, bounds of the dependent equal the stock fit's
    assert b._d.value == pytest.approx(2 * b.m.value, rel=1e-12)
    assert b._d.value == pytest.approx(a._d.value, rel=1e-10)
    assert b._d.variance == pytest.approx(a._d.variance, rel=1e-6)
    assert (b._d.min, b._d.max) == pytest.approx((a._d.min, a._d.max))


def test_asteval_is_not_called_inside_the_loop_for_compiled_dependents():
    x, y, w = data()
    model = Line(with_dependent=True)
    calls = []
    original = model._d._update
    model._d._update = lambda: (calls.append(1), original())
    LegacyFastFitter(model, model).fit(x, y, weights=w)
    assert len(calls) <= 2  # the final write-back only (value and error of m), not one per iteration


def test_dependent_with_units_falls_back():
    _, _, fitter, _, _ = stock_and_fast(with_dependent=True, unit='m')
    assert fitter.used_fast_path is False


def test_dependent_of_a_dependent_falls_back():
    x, y, w = data()
    model = Line(with_dependent=True)
    chained = Parameter(0.0)
    chained.make_dependent_on('3 * d', {'d': model._d})
    fitter = LegacyFastFitter(model, model)
    fitter.fit(x, y, weights=w)
    assert fitter.used_fast_path is False
