# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import importlib.util
import logging
import sys

import numpy as np
import pytest

from easyscience import DescriptorNumber
from easyscience import Fitter
from easyscience import Parameter
from easyscience import global_object
from easyscience._fast import legacy_adapter
from easyscience._fast.legacy_adapter import LegacyFastFitter
from easyscience._fast.legacy_adapter import LegacyFastMultiFitter
from easyscience._fast.sympy_dependency import UnsafeExpression
from easyscience._fast.sympy_dependency import gate
from easyscience.base_classes import ModelBase
from easyscience.fitting.minimizers import FitError
from easyscience.fitting.multi_fitter import MultiFitter

needs_sympy = pytest.mark.skipif(
    importlib.util.find_spec('sympy') is None,
    reason='exact variances need SymPy (fast-spike environment)',
)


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


@needs_sympy
def test_diamond_dependent_gets_the_exact_variance_not_the_stock_one():
    # d = 2*m; e = 3*d + m = 7*m, so var(e) = 49 var(m). Scipp treats d and m as independent: 9*4 var(m) + var(m) = 37 var(m)
    stock, fast, fitter, a, b = stock_and_fast(with_dependent=True, chain=True)
    assert a._e.variance == pytest.approx(37 * a.m.variance, rel=1e-6)
    assert b.m.variance == pytest.approx(a.m.variance, rel=1e-6)
    assert b._e.variance == pytest.approx(49 * b.m.variance, rel=1e-6)
    assert b._d.variance == pytest.approx(
        4 * b.m.variance, rel=1e-6
    )  # one appearance: exact equals stock


@needs_sympy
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


def test_without_sympy_dependents_keep_the_stock_variance_and_the_log_says_so(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, 'sympy', None)  # makes `import sympy` raise ImportError
    logger = global_object.log.getLogger('fitting.fast')
    logger.addHandler(caplog.handler)
    logger.setLevel(logging.INFO)
    try:
        stock, fast, fitter, a, b = stock_and_fast(with_dependent=True, chain=True)
    finally:
        logger.removeHandler(caplog.handler)
    assert fitter.used_fast_path is True  # values need no SymPy
    assert b._e.variance == pytest.approx(a._e.variance, rel=1e-6)
    assert any('SymPy is not installed' in r.getMessage() for r in caplog.records)


def _log_to(caplog, level=None):
    logger = global_object.log.getLogger('fitting.fast')
    logger.addHandler(caplog.handler)
    if level is not None:
        logger.setLevel(level)
    return logger


def test_a_fallback_gives_the_stock_result_including_the_variances_of_dependents(monkeypatch):
    monkeypatch.setattr(
        legacy_adapter, '_plan', lambda free, compiler: ('forced for this test', [])
    )
    stock, fast, fitter, a, b = stock_and_fast(with_dependent=True, chain=True)
    assert fitter.used_fast_path is False
    assert b._e.variance == pytest.approx(
        a._e.variance, rel=1e-10
    )  # 37 var(m), not the exact 49 var(m)
    assert b._d.variance == pytest.approx(a._d.variance, rel=1e-10)


def test_the_fallback_is_logged_at_a_level_that_is_shown_by_default(monkeypatch, caplog):
    monkeypatch.setattr(
        legacy_adapter, '_plan', lambda free, compiler: ('forced for this test', [])
    )
    logger = _log_to(caplog)  # no level set: the package logger's own default decides
    try:
        stock_and_fast(with_dependent=True)
    finally:
        logger.removeHandler(caplog.handler)
    assert any(
        'forced for this test' in r.getMessage() and r.levelno >= logging.WARNING
        for r in caplog.records
    )


def test_a_compiled_function_that_fails_at_the_current_point_falls_back_with_a_log_line(
    monkeypatch, caplog
):
    def broken_compiler(expression, names):
        def function(*values):
            raise OverflowError('injected')

        return function

    monkeypatch.setattr(
        legacy_adapter.LegacyFastLMFit, 'dependency_compiler', staticmethod(broken_compiler)
    )
    logger = _log_to(caplog)
    try:
        stock, fast, fitter, a, b = stock_and_fast(with_dependent=True)
    finally:
        logger.removeHandler(caplog.handler)
    assert fitter.used_fast_path is False
    assert fast.n_evaluations == stock.n_evaluations
    assert any('injected' in r.getMessage() for r in caplog.records)


def test_conditional_on_a_parameter_object_is_not_compiled_and_equals_stock():
    """Stock: a Parameter in `if` is always true. A compiled float would be false at 0."""
    stock, fast, fitter, a, b = stock_and_fast(with_dependent=True, expression='m if c else -m')
    assert fitter.used_fast_path is False
    assert fast.n_evaluations == stock.n_evaluations
    assert b._d.value == pytest.approx(a._d.value, rel=1e-12)


class ModelWithConstant(ModelBase):
    """A dependent whose inputs are a free parameter and a plain DescriptorNumber."""

    def __init__(self):
        super().__init__()
        self._m = Parameter(1.0, min=-10, max=10, fixed=False)
        self._c = Parameter(0.5, min=-10, max=10, fixed=False)
        self._d = Parameter(0.0)
        self._d.make_dependent_on('2 * m + k', {'m': self._m, 'k': DescriptorNumber(3.0, unit='')})

    @property
    def m(self):
        return self._m

    @property
    def c(self):
        return self._c

    def __call__(self, x):
        return self._m.value * x + self._c.value + 1e-3 * self._d.value


@needs_sympy
def test_a_dependent_with_a_descriptor_number_input_survives_the_exact_variance_step():
    x, y, w = data()
    model = ModelWithConstant()
    LegacyFastFitter(model, model).fit(x, y, weights=w)
    assert model._d.value == pytest.approx(2 * model._m.value + 3.0, rel=1e-12)
    assert model._d.variance == pytest.approx(4 * model._m.variance, rel=1e-6)


class FailsLater(Line):
    calls = 0

    def __call__(self, x):
        FailsLater.calls += 1
        if FailsLater.calls > 5:
            raise RuntimeError('boom after a few evaluations')
        return super().__call__(x)


def test_a_model_that_fails_mid_fit_restores_values_and_dependents():
    FailsLater.calls = 0
    x, y, w = data()
    model = FailsLater(with_dependent=True, chain=True)
    before = (model.m.value, model.c.value, model._d.value, model._e.value, model._e.variance)
    with pytest.raises(FitError):
        LegacyFastFitter(model, model).fit(x, y, weights=w)
    assert (
        model.m.value,
        model.c.value,
        model._d.value,
        model._e.value,
        model._e.variance,
    ) == before


def test_multi_fitter_equals_stock_with_dependents():
    x, y, w = data()
    y2 = y + 0.2 * x
    sa, sb = Line(with_dependent=True, chain=True), Line(with_dependent=True, chain=True)
    stock = MultiFitter([sa, sb], [sa, sb]).fit(x=[x, x], y=[y, y2], weights=[w, w])
    fa, fb = Line(with_dependent=True, chain=True), Line(with_dependent=True, chain=True)
    fitter = LegacyFastMultiFitter([fa, fb], [fa, fb])
    fast = fitter.fit(x=[x, x], y=[y, y2], weights=[w, w])
    assert fitter.used_fast_path is True
    assert fast[0].n_evaluations == stock[0].n_evaluations
    assert fast[0].chi2 == pytest.approx(stock[0].chi2, rel=1e-10)
    assert (fa.m.value, fb.m.value, fa._e.value, fb._e.value) == pytest.approx(
        (sa.m.value, sb.m.value, sa._e.value, sb._e.value), rel=1e-8
    )


class Shared(ModelBase):
    """Two fit objects read the same free parameters and the same dependent."""

    def __init__(self, m, c, d):
        super().__init__()
        self._m, self._c, self._d = m, c, d

    @property
    def m(self):
        return self._m

    @property
    def c(self):
        return self._c

    def __call__(self, x):
        return self._m.value * x + self._c.value + 1e-3 * self._d.value


def _shared_pair():
    m, c = (
        Parameter(1.0, min=-10, max=10, fixed=False),
        Parameter(0.5, min=-10, max=10, fixed=False),
    )
    d = Parameter(0.0)
    d.make_dependent_on('2 * m + c', {'m': m, 'c': c})
    return m, c, d, [Shared(m, c, d), Shared(m, c, d)]


def test_multi_fitter_with_a_dependent_shared_by_two_fit_objects_equals_stock():
    x, y, w = data()
    ms, cs, ds, stock_objects = _shared_pair()
    stock = MultiFitter(stock_objects, stock_objects).fit(
        x=[x, x], y=[y, y + 0.2 * x], weights=[w, w]
    )
    global_object.registry.clear()
    mf, cf, df, fast_objects = _shared_pair()
    fitter = LegacyFastMultiFitter(fast_objects, fast_objects)
    fast = fitter.fit(x=[x, x], y=[y, y + 0.2 * x], weights=[w, w])
    assert fitter.used_fast_path is True
    assert fast[0].n_evaluations == stock[0].n_evaluations
    assert (mf.value, cf.value, df.value) == pytest.approx(
        (ms.value, cs.value, ds.value), rel=1e-8
    )


def test_evaluate_after_a_bound_change_and_the_dependents_state_equal_stock():
    x, _, _ = data()

    def run(cls):
        global_object.registry.clear()
        obj = Line(with_dependent=True, chain=True)
        fitter = cls(obj, obj)

        def pars(value):
            return {f'p{obj.m.unique_name}': value, f'p{obj.c.unique_name}': 1.0}

        fitter.minimizer.evaluate(x, pars(2.0))
        obj.m.max = 2.0  # lower than the next request
        y = fitter.minimizer.evaluate(x, pars(2.5))
        return y, (obj.m.value, obj._d.value, obj._e.value, obj._e.min, obj._e.max)

    stock_y, stock_state = run(Fitter)
    fast_y, fast_state = run(LegacyFastFitter)
    np.testing.assert_allclose(fast_y, stock_y, rtol=1e-12)
    assert fast_state == pytest.approx(stock_state, rel=1e-12)


def test_exact_variance_skips_sympy_when_no_ancestor_repeats(monkeypatch, caplog):
    """A tree-shaped dependent keeps the stock variance and does not need SymPy."""
    import sys

    from easyscience import Parameter
    from easyscience._fast.legacy_adapter import apply_exact_variances

    a, b = Parameter(2.0, variance=0.25), Parameter(3.0, variance=0.5)
    c = Parameter(1.0)
    c.make_dependent_on(dependency_expression='2 * a + 3 * b', dependency_map={'a': a, 'b': b})
    stock = c.variance
    monkeypatch.setitem(sys.modules, 'sympy', None)  # an import now raises ImportError
    apply_exact_variances([a, b])
    assert c.variance == stock
    assert 'SymPy is not installed' not in caplog.text


def test_exact_variance_still_needs_sympy_for_a_diamond(monkeypatch, caplog):
    import logging
    import sys

    from easyscience import Parameter
    from easyscience import global_object
    from easyscience._fast.legacy_adapter import apply_exact_variances

    m = Parameter(1.0, variance=1.0)
    d = Parameter(0.0)
    d.make_dependent_on(dependency_expression='2 * m', dependency_map={'m': m})
    e = Parameter(0.0)
    e.make_dependent_on(dependency_expression='3 * d + m', dependency_map={'d': d, 'm': m})
    monkeypatch.setitem(sys.modules, 'sympy', None)
    messages = []
    log = global_object.log.getLogger('fitting.fast')
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    log.addHandler(handler)
    try:
        apply_exact_variances([m])
    finally:
        log.removeHandler(handler)
    assert any('SymPy is not installed' in text for text in messages)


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

