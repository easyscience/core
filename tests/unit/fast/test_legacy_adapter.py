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
    def __init__(
        self, with_dependent=False, expression='2 * m', unit='', c_unit='', m0=1.0, chain=False
    ):
        super().__init__()
        self._m = Parameter(m0, min=-10, max=10, fixed=False, unit=unit)
        self._c = Parameter(0.5, min=-10, max=10, fixed=False, unit=c_unit)
        self._d = self._e = None
        if with_dependent:
            self._d = Parameter(0.0)
            self._d.make_dependent_on(expression, {'m': self._m, 'c': self._c})
            if chain:
                self._e = Parameter(0.0)
                self._e.make_dependent_on('3 * d + m', {'d': self._d, 'm': self._m})

    @property
    def m(self):
        return self._m

    @property
    def c(self):
        return self._c

    def __call__(self, x):
        last = self._e if self._e is not None else self._d
        extra = 0.0 if last is None else 1e-3 * last.value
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
        stock, fast, fitter, a, b = stock_and_fast(
            with_dependent=True, expression='m + sum([1, 2])'
        )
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
    assert (
        len(calls) <= 4
    )  # final write-back only: value and error of 2 parameters, not one per iteration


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


def _equal_to_stock(**kwargs):
    stock, fast, fitter, a, b = stock_and_fast(with_dependent=True, **kwargs)
    assert fitter.used_fast_path is True
    assert fast.n_evaluations == stock.n_evaluations
    assert fast.chi2 == pytest.approx(stock.chi2, rel=1e-10)
    for stock_p, fast_p in ((a._d, b._d), (a._e, b._e)):
        if stock_p is not None:
            assert fast_p.value == pytest.approx(stock_p.value, rel=1e-10)
            if (
                fast_p is not b._e
            ):  # `e = 3*d + m` uses m twice: its variance is the exact one, see the diamond test below
                assert fast_p.variance == pytest.approx(stock_p.variance, rel=1e-6)
            assert str(fast_p.unit) == str(stock_p.unit)
            assert (fast_p.min, fast_p.max) == pytest.approx((stock_p.min, stock_p.max))
    return fitter, a, b


def test_chained_dependent_is_compiled_and_equals_stock():
    _equal_to_stock(chain=True)


def test_conditional_dependent_is_compiled_and_follows_the_branch_across_zero():
    _equal_to_stock(
        expression='m if m.value > 0 else -m', m0=-1.0
    )  # the fit moves m from -1 to +3, through the branch point


def test_dependents_with_one_shared_unit_are_compiled():
    _equal_to_stock(unit='m', c_unit='m', expression='m * c')
    _equal_to_stock(unit='m', c_unit='m', expression='m + c', chain=True)


def test_inputs_with_different_units_fall_back():
    _, _, fitter, _, _ = stock_and_fast(
        with_dependent=True, unit='m', c_unit='cm', expression='m + c'
    )
    assert fitter.used_fast_path is False


def _update_calls(fitter_class, **kwargs):
    x, y, w = data()
    model = Line(with_dependent=True, **kwargs)
    calls = []
    for parameter in (model._d, model._e):
        if parameter is not None:
            original = parameter._update
            parameter._update = lambda original=original: (calls.append(1), original())
    fitter_class(model, model).fit(x, y, weights=w)
    return len(calls)


@pytest.mark.parametrize('kwargs', [{}, {'chain': True}])
def test_cascade_is_not_run_per_evaluation_for_compiled_dependents(kwargs):
    stock, fast = _update_calls(Fitter, **kwargs), _update_calls(LegacyFastFitter, **kwargs)
    assert fast * 3 < stock, (
        stock,
        fast,
    )  # only the write-back after convergence, not one per evaluation


# --- legacy model driven by scipy.optimize.least_squares (scipy engine + compiled dependents) ---
from easyscience._fast.legacy_adapter import LegacyScipyFitter  # noqa: E402


def _stock_and_legacy_scipy(**kwargs):
    x, y, w = data()
    a, b = Line(**kwargs), Line(**kwargs)
    stock = Fitter(a, a).fit(x, y, weights=w)
    fitter = LegacyScipyFitter(b, b)
    return stock, fitter.fit(x, y, weights=w), fitter, a, b


@pytest.mark.parametrize(
    'kwargs', [{}, {'with_dependent': True}, {'with_dependent': True, 'chain': True}]
)
def test_legacy_scipy_equals_stock_within_the_scipy_gate(kwargs):
    stock, fast, fitter, a, b = _stock_and_legacy_scipy(**kwargs)
    assert fitter.used_fast_path is True and fitter.method_used == 'lm'
    assert fast.chi2 == pytest.approx(stock.chi2, rel=1e-6)
    assert b.m.value == pytest.approx(a.m.value, rel=1e-4)
    assert b.c.value == pytest.approx(a.c.value, rel=1e-4, abs=1e-6)
    assert b.m.error == pytest.approx(a.m.error, rel=1e-3)
    if b._e is not None:
        assert b._e.value == pytest.approx(
            3 * b._d.value + b.m.value, rel=1e-12
        )  # cascade ran after the fit


def test_legacy_scipy_falls_back_to_stock_for_uncompilable_dependent():
    stock, fast, fitter, a, b = _stock_and_legacy_scipy(
        with_dependent=True, expression='m + sum([1, 2])'
    )
    assert fitter.used_fast_path is False
    assert fast.n_evaluations == stock.n_evaluations
    assert fast.chi2 == pytest.approx(stock.chi2, rel=1e-10)


def test_legacy_scipy_does_not_cascade_per_evaluation():
    stock, fast = _update_calls(Fitter, chain=True), _update_calls(LegacyScipyFitter, chain=True)
    assert fast * 3 < stock, (stock, fast)


def test_diamond_dependent_gets_the_exact_variance_not_the_stock_one():
    # d = 2*m; e = 3*d + m = 7*m, so var(e) = 49 var(m). Scipp treats d and m as independent: 9*4 var(m) + var(m) = 37 var(m)
    stock, fast, fitter, a, b = stock_and_fast(with_dependent=True, chain=True)
    assert a._e.variance == pytest.approx(37 * a.m.variance, rel=1e-6)
    assert b.m.variance == pytest.approx(a.m.variance, rel=1e-6)
    assert b._e.variance == pytest.approx(49 * b.m.variance, rel=1e-6)
    assert b._d.variance == pytest.approx(
        4 * b.m.variance, rel=1e-6
    )  # one appearance: exact equals stock


def test_dependents_keep_the_stock_variance_when_the_exact_one_cannot_be_written(caplog):
    logger = global_object.log.getLogger('fitting.fast')
    logger.addHandler(caplog.handler)
    logger.setLevel(logging.INFO)
    try:
        stock, fast, fitter, a, b = stock_and_fast(
            with_dependent=True, expression='m if m.value > 0 else -m', m0=-1.0
        )
    finally:
        logger.removeHandler(caplog.handler)
    assert b._d.variance == pytest.approx(a._d.variance, rel=1e-6)
    assert any('exact variance not available' in r.getMessage() for r in caplog.records)


def test_dependent_without_any_input_variance_stays_without_variance():
    model = Line(with_dependent=True)
    from easyscience._fast.legacy_adapter import apply_exact_variances

    apply_exact_variances([model.m, model._c])
    assert model._d.variance is None
