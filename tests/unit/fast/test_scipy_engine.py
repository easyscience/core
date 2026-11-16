# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import wofz

from easyscience import Parameter
from easyscience import global_object
from easyscience._fast.fast_fitter import FastFitter
from easyscience._fast.fast_fitter import FastMultiFitter
from easyscience._fast.grouped_jacobian import column_groups
from easyscience._fast.scipy_engine import ScipyFitter
from easyscience._fast.scipy_engine import ScipyMultiFitter
from easyscience.base_classes import ModelBase
from easyscience.fitting.minimizers import FitError
from easyscience.fitting.minimizers import Minimizers

_RESOLUTION, _HBAR = 0.05, 0.6582


def _lineshape(energy, scale, delta_fraction, width):
    norm = 1.0 / (_RESOLUTION * np.sqrt(2 * np.pi))
    gauss = norm * np.exp(-0.5 * (energy / _RESOLUTION) ** 2)
    voigt = norm * wofz((energy + 1j * width) / (_RESOLUTION * np.sqrt(2))).real
    return scale * (delta_fraction * gauss + (1 - delta_fraction) * voigt)


class _Spectrum(ModelBase):
    """One spectrum: reads the shared D, tau, frac and its own scale."""

    def __init__(self, D, tau, frac, scale):
        super().__init__()
        self._D, self._tau, self._frac, self._scale = D, tau, frac, scale

    D = property(lambda self: self._D)
    tau = property(lambda self: self._tau)
    frac = property(lambda self: self._frac)
    scale = property(lambda self: self._scale)


def qens(n_q, n_energy=160, seed=0):
    """
    QENS-like multi-spectrum workload: shared D, tau, frac and a free scale per spectrum; the Lorentzian width
    ``hbar D Q^2 / (1 + D Q^2 tau)`` is computed inside the native model (no Parameter dependents).
    Parameter order of ``p``: [D, tau, frac, scale_0 ... scale_{n-1}].
    """
    rng = np.random.default_rng(seed)
    energy = np.linspace(-0.4, 0.4, n_energy)
    q_values = np.linspace(0.3, 2.0, n_q)

    def width_of(d, t, q):
        return _HBAR * d * q**2 / (1 + d * q**2 * t)

    D = Parameter(0.025, min=1e-4, max=1.0, fixed=False)
    tau = Parameter(18.0, min=1e-2, max=1e3, fixed=False)
    frac = Parameter(0.3, min=0.0, max=1.0, fixed=False)
    scales = [Parameter(1.0, min=0.0, max=10.0, fixed=False) for _ in range(n_q)]
    models, xs, ys, ws, natives = [], [], [], [], []
    for i, q in enumerate(q_values):
        truth = _lineshape(energy, rng.uniform(0.8, 1.2), 0.15, width_of(0.046, 22.0, q))
        sigma = 0.02 * truth + 0.05
        ys.append(truth + rng.normal(scale=sigma))
        ws.append(1.0 / sigma)
        xs.append(energy)
        models.append(_Spectrum(D, tau, frac, scales[i]))
        natives.append(
            lambda xx, p, i=i, q=float(q): _lineshape(xx, p[3 + i], p[2], width_of(p[0], p[1], q))
        )
    return SimpleNamespace(
        obj=models,
        x=xs,
        y=ys,
        weights=ws,
        native_fit_function=natives,
        native_parameters=[D, tau, frac] + scales,
    )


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


def native(x, p):  # p = [m, c] via explicit order
    return p[0] * x + p[1]


def both(m_max=10.0):
    x, y, w = data()
    a, b = Line(m_max), Line(m_max)
    ref = FastFitter(a, native, parameters=[a.m, a.c]).fit(x, y, weights=w)
    got = ScipyFitter(b, native, parameters=[b.m, b.c]).fit(x, y, weights=w)
    return ref, got, a, b


def test_equals_fast_lmfit_values_chi2_and_errors():
    ref, got, a, b = both()
    assert got.success
    assert got.chi2 == pytest.approx(ref.chi2, rel=1e-8)
    assert b.m.value == pytest.approx(a.m.value, rel=1e-6)
    assert b.c.value == pytest.approx(a.c.value, rel=1e-6)
    assert b.m.error == pytest.approx(a.m.error, rel=1e-3)
    assert b.c.error == pytest.approx(a.c.error, rel=1e-3)


def test_bound_is_respected_and_matches_lmfit():
    ref, got, a, b = both(m_max=2.0)  # truth is 3.0
    assert b.m.value <= 2.0 + 1e-12
    assert b.m.value == pytest.approx(a.m.value, abs=1e-6)
    assert got.chi2 == pytest.approx(ref.chi2, rel=1e-6)


def test_results_shape_is_the_usual_fitresults():
    _, got, _, b = both()
    assert got.n_evaluations > 0 and len(got.p) == 2 and got.y_calc.shape == got.y_obs.shape
    assert set(got.p) == {'p' + b.m.unique_name, 'p' + b.c.unique_name}


def test_model_exception_restores_values_and_raises_fiterror():
    x, y, w = data()
    obj = Line()

    def broken(x, p):
        raise RuntimeError('boom')

    with pytest.raises(FitError):
        ScipyFitter(obj, broken, parameters=[obj.m, obj.c]).fit(x, y, weights=w)
    assert (obj.m.value, obj.c.value) == (1.0, 0.5)


def test_progress_callback_is_refused_not_ignored():
    x, y, w = data()
    obj = Line()
    with pytest.raises(NotImplementedError):
        ScipyFitter(obj, native, parameters=[obj.m, obj.c]).fit(
            x, y, weights=w, progress_callback=print
        )


def test_multi_dataset_equals_fast_lmfit():
    a, b = qens(10), qens(10)
    ra = FastMultiFitter(a.obj, a.native_fit_function, parameters=a.native_parameters).fit(
        x=a.x, y=a.y, weights=a.weights
    )
    rb = ScipyMultiFitter(b.obj, b.native_fit_function, parameters=b.native_parameters).fit(
        x=b.x, y=b.y, weights=b.weights
    )
    assert sum(r.chi2 for r in rb) == pytest.approx(sum(r.chi2 for r in ra), rel=1e-5)
    np.testing.assert_allclose(
        [q.value for q in b.native_parameters], [q.value for q in a.native_parameters], rtol=1e-3
    )


def test_bounded_problem_with_solution_inside_bounds_uses_lm():
    x, y, w = data()
    obj = Line()  # bounds [-10, 10], truth (3, -1) inside
    fitter = ScipyFitter(obj, native, parameters=[obj.m, obj.c])
    fitter.fit(x, y, weights=w)
    assert fitter.method_used == 'lm'


def test_solution_outside_bounds_falls_back_to_trf_and_respects_the_bound():
    x, y, w = data()
    obj = Line(m_max=2.0)
    fitter = ScipyFitter(obj, native, parameters=[obj.m, obj.c])
    fitter.fit(x, y, weights=w)
    assert fitter.method_used == 'trf' and obj.m.value <= 2.0 + 1e-12


def test_fewer_points_than_parameters_does_not_crash():
    obj = Line()
    x = np.array([0.0])
    ScipyFitter(obj, native, parameters=[obj.m, obj.c]).fit(
        x, np.array([1.0]), weights=np.array([1.0])
    )


def _qens_uses(n):
    """Columns [D, tau, frac, scale_0 ... scale_{n-1}]: the first three are read by every spectrum, a scale by its own."""
    return np.hstack([np.ones((n, 3), bool), np.eye(n, dtype=bool)])


def _counted(workload):
    calls = [0]
    functions = []
    for f in workload.native_fit_function:

        def counted(x, p, f=f):
            calls[0] += 1
            return f(x, p)

        functions.append(counted)
    return functions, calls


def test_jacobian_blocks_give_the_same_fit_with_fewer_model_calls():
    a, b = qens(10), qens(10)
    fa, calls_a = _counted(a)
    fb, calls_b = _counted(b)
    ra = ScipyMultiFitter(a.obj, fa, parameters=a.native_parameters).fit(
        x=a.x, y=a.y, weights=a.weights
    )
    rb = ScipyMultiFitter(b.obj, fb, parameters=b.native_parameters).fit(
        x=b.x,
        y=b.y,
        weights=b.weights,
        engine_kwargs={'jacobian_blocks': (_qens_uses(10), [len(y) for y in b.y])},
    )
    assert sum(r.chi2 for r in rb) == pytest.approx(sum(r.chi2 for r in ra), rel=1e-6)
    np.testing.assert_allclose(
        [q.value for q in b.native_parameters], [q.value for q in a.native_parameters], rtol=1e-4
    )
    np.testing.assert_allclose(
        [q.error for q in b.native_parameters], [q.error for q in a.native_parameters], rtol=1e-3
    )
    assert (
        calls_b[0] < 0.7 * calls_a[0]
    )  # 4 groups + 1 instead of 14 per Jacobian, plus the pattern check at two points


def test_wrong_shapes_raise_fit_error_and_restore_values():
    w = qens(10)
    before = [q.value for q in w.native_parameters]
    fitter = ScipyMultiFitter(w.obj, w.native_fit_function, parameters=w.native_parameters)
    sizes = [len(y) for y in w.y]
    with pytest.raises(FitError, match='columns'):
        fitter.fit(
            x=w.x,
            y=w.y,
            weights=w.weights,
            engine_kwargs={'jacobian_blocks': (_qens_uses(10)[:, :-1], sizes)},
        )
    with pytest.raises(FitError, match='rows'):
        fitter.fit(
            x=w.x,
            y=w.y,
            weights=w.weights,
            engine_kwargs={'jacobian_blocks': (_qens_uses(10), sizes[:-1] + [1])},
        )
    assert [q.value for q in w.native_parameters] == before


def test_jacobian_blocks_are_ignored_on_the_trf_fallback_and_the_fit_still_works():
    x, y, w = data()
    obj = Line(m_max=2.0)
    fitter = ScipyFitter(obj, native, parameters=[obj.m, obj.c])
    fitter.fit(
        x, y, weights=w, engine_kwargs={'jacobian_blocks': (np.ones((1, 2), bool), [len(y)])}
    )
    assert fitter.method_used == 'trf' and obj.m.value <= 2.0 + 1e-12


def test_a_wrong_jacobian_pattern_is_refused_instead_of_giving_a_wrong_fit():
    w = qens(10)
    before = [q.value for q in w.native_parameters]
    uses = _qens_uses(10)
    uses[1:, 0] = False  # D is read by every spectrum
    fitter = ScipyMultiFitter(w.obj, w.native_fit_function, parameters=w.native_parameters)
    with pytest.raises(FitError, match='declared pattern'):
        fitter.fit(
            x=w.x,
            y=w.y,
            weights=w.weights,
            engine_kwargs={'jacobian_blocks': (uses, [len(y) for y in w.y])},
        )
    assert [q.value for q in w.native_parameters] == before


def test_grouped_jacobian_is_used_on_the_trf_fallback_too():
    def run(blocks):
        w = qens(10)
        w.native_parameters[
            0
        ].max = 0.04  # the unbounded solution (D = 0.046) lies outside: lm is rejected, trf runs
        functions, calls = _counted(w)
        fitter = ScipyMultiFitter(w.obj, functions, parameters=w.native_parameters)
        kwargs = (
            {'engine_kwargs': {'jacobian_blocks': (_qens_uses(10), [len(y) for y in w.y])}}
            if blocks
            else {}
        )
        results = fitter.fit(x=w.x, y=w.y, weights=w.weights, **kwargs)
        return (
            fitter.method_used,
            calls[0],
            sum(r.chi2 for r in results),
            [q.value for q in w.native_parameters],
        )

    method_plain, calls_plain, chi2_plain, values_plain = run(False)
    method_grouped, calls_grouped, chi2_grouped, values_grouped = run(True)
    assert method_plain == method_grouped == 'trf'
    assert chi2_grouped == pytest.approx(chi2_plain, rel=1e-5)
    np.testing.assert_allclose(values_grouped, values_plain, rtol=1e-3)
    assert values_grouped[0] <= 0.04 + 1e-12
    assert calls_grouped < calls_plain / 2


def test_a_per_spectrum_background_adds_one_group_not_zero():
    n = 8
    shared = np.ones((n, 2), bool)
    scale_only = np.hstack([shared, np.eye(n, dtype=bool)])
    with_background = np.hstack([scale_only, np.eye(n, dtype=bool)])
    assert len(column_groups(scale_only)) == 3
    assert len(column_groups(with_background)) == 4


def test_fit_with_a_per_spectrum_background_uses_fewer_calls_and_gives_the_same_result():
    """Spectrum i = k*x + k2*x**2 + a_i + b_i*x**3; columns [k, k2, a_0.., b_0..]."""
    n, x = 6, np.linspace(0, 1, 40)
    rng = np.random.default_rng(3)
    truth_a, truth_b = rng.uniform(0.5, 1.5, n), rng.uniform(-0.5, 0.5, n)
    ys = [
        2.0 * x - 0.7 * x**2 + truth_a[i] + truth_b[i] * x**3 + rng.normal(scale=0.01, size=x.size)
        for i in range(n)
    ]

    def run(blocks):
        global_object.registry.clear()
        k, k2 = (
            Parameter(1.0, min=-9, max=9, fixed=False),
            Parameter(0.0, min=-9, max=9, fixed=False),
        )
        a = [Parameter(1.0, min=-9, max=9, fixed=False) for _ in range(n)]
        b = [Parameter(0.0, min=-9, max=9, fixed=False) for _ in range(n)]
        calls = [0]

        def native(xx, p, i):
            calls[0] += 1
            return p[0] * xx + p[1] * xx**2 + p[2 + i] + p[2 + n + i] * xx**3

        functions = [lambda xx, p, i=i: native(xx, p, i) for i in range(n)]
        models = [_Spectrum(k, k2, a[i], b[i]) for i in range(n)]
        uses = np.hstack([np.ones((n, 2), bool), np.eye(n, dtype=bool), np.eye(n, dtype=bool)])
        kwargs = {'engine_kwargs': {'jacobian_blocks': (uses, [x.size] * n)}} if blocks else {}
        fitter = ScipyMultiFitter(models, functions, parameters=[k, k2] + a + b)
        results = fitter.fit(x=[x] * n, y=ys, weights=[np.full_like(x, 100.0)] * n, **kwargs)
        return sum(r.chi2 for r in results), [q.value for q in [k, k2] + a + b], calls[0]

    chi_plain, values_plain, calls_plain = run(False)
    chi_grouped, values_grouped, calls_grouped = run(True)
    assert chi_grouped == pytest.approx(chi_plain, rel=1e-6)
    np.testing.assert_allclose(values_grouped, values_plain, rtol=1e-4, atol=1e-6)
    assert calls_grouped < calls_plain


def test_weights_default_to_one():
    x, y, _ = data()
    obj = Line()
    result = ScipyFitter(obj, native, parameters=[obj.m, obj.c]).fit(x, y)
    assert result.success and obj.m.value == pytest.approx(3.0, abs=0.05)


def test_max_evaluations_is_passed_on_and_reported_as_not_converged():
    x, y, w = data()
    obj = Line()
    fitter = ScipyFitter(obj, native, parameters=[obj.m, obj.c])
    fitter.max_evaluations = 1
    result = fitter.fit(x, y, weights=w)
    assert result.success is False


def test_a_gradient_free_lmfit_method_is_refused_not_ignored():
    x, y, w = data()
    obj = Line()
    fitter = ScipyFitter(obj, native, parameters=[obj.m, obj.c])
    fitter.switch_minimizer(Minimizers.LMFit_powell)
    with pytest.raises(NotImplementedError, match='powell'):
        fitter.fit(x, y, weights=w)
    assert (obj.m.value, obj.c.value) == (1.0, 0.5)


def test_an_unknown_keyword_is_refused_not_swallowed():
    x, y, w = data()
    obj = Line()
    with pytest.raises(TypeError, match='tolerence'):
        ScipyFitter(obj, native, parameters=[obj.m, obj.c]).fit(x, y, weights=w, tolerence=1e-3)


def test_as_many_points_as_parameters_still_gives_errors_like_lmfit():
    x, y, w = data()
    errors = []
    for cls, make in ((FastFitter, FastFitter), (ScipyFitter, ScipyFitter)):
        obj = Line()
        make(obj, native, parameters=[obj.m, obj.c]).fit(x[:2], y[:2], weights=w[:2])
        errors.append((obj.m.error, obj.c.error))
    assert (
        errors[1][0] is not None and errors[1][1] is not None
    )  # lmfit reports (tiny) errors here


def test_a_non_linear_loss_on_a_bounded_problem_goes_straight_to_trf():
    x, y, w = data()
    obj = Line()
    fitter = ScipyFitter(obj, native, parameters=[obj.m, obj.c])
    result = fitter.fit(x, y, weights=w, minimizer_kwargs={'loss': 'huber'})
    assert result.success and fitter.method_used == 'trf'


def test_a_model_returning_nan_raises_fit_error_and_restores_values():
    x, y, w = data()
    obj = Line()
    calls = [0]

    def nan_after_a_while(xx, p):
        calls[0] += 1
        return native(xx, p) * (np.nan if calls[0] > 4 else 1.0)

    with pytest.raises(FitError):
        ScipyFitter(obj, nan_after_a_while, parameters=[obj.m, obj.c]).fit(x, y, weights=w)
    assert (obj.m.value, obj.c.value) == (1.0, 0.5)


def test_method_used_is_cleared_when_a_fit_fails():
    x, y, w = data()
    obj = Line()
    ok = {'on': True}

    def sometimes(xx, p):
        if not ok['on']:
            raise RuntimeError('boom')
        return native(xx, p)

    fitter = ScipyFitter(obj, sometimes, parameters=[obj.m, obj.c])
    fitter.fit(x, y, weights=w)
    assert fitter.method_used == 'lm'
    ok['on'] = False
    with pytest.raises(FitError):
        fitter.fit(x, y, weights=w)
    assert fitter.method_used is None
    ok['on'] = True
    assert fitter.fit(x, y, weights=w).success  # a retry after a failure works


def test_tolerance_and_a_different_ftol_in_minimizer_kwargs_is_refused():
    x, y, w = data()
    obj = Line()
    fitter = ScipyFitter(obj, native, parameters=[obj.m, obj.c])
    fitter.tolerance = 1e-6
    with pytest.raises(FitError, match='ftol'):
        fitter.fit(x, y, weights=w, minimizer_kwargs={'ftol': 1e-3})
    assert (obj.m.value, obj.c.value) == (1.0, 0.5)


def test_jac_in_engine_kwargs_together_with_jacobian_blocks_is_refused():
    w = qens(4)
    sizes = [len(y) for y in w.y]
    fitter = ScipyMultiFitter(w.obj, w.native_fit_function, parameters=w.native_parameters)
    with pytest.raises(FitError, match='jac'):
        fitter.fit(
            x=w.x,
            y=w.y,
            weights=w.weights,
            engine_kwargs={'jac': lambda p: None, 'jacobian_blocks': (_qens_uses(4), sizes)},
        )


def test_a_start_value_exactly_on_a_bound_fits_like_fast_lmfit():
    x, y, w = data()
    a, b = Line(), Line()
    a.m.value = a.m.max  # 10.0, the bound
    b.m.value = b.m.max
    ref = FastFitter(a, native, parameters=[a.m, a.c]).fit(x, y, weights=w)
    got = ScipyFitter(b, native, parameters=[b.m, b.c]).fit(x, y, weights=w)
    assert got.success and ref.success
    # lmfit stops early when it starts on the bound (chi2 38.63 measured here); scipy must not do worse and must find the truth
    assert got.chi2 <= ref.chi2 * (1 + 1e-5)
    assert b.m.value == pytest.approx(3.0, abs=0.05)


def test_a_model_returning_the_wrong_length_raises_fit_error_and_restores_values():
    x, y, w = data()
    obj = Line()
    with pytest.raises(FitError):
        ScipyFitter(obj, lambda xx, p: native(xx, p)[:-1], parameters=[obj.m, obj.c]).fit(
            x, y, weights=w
        )
    assert (obj.m.value, obj.c.value) == (1.0, 0.5)


def test_jacobian_blocks_with_max_evaluations_stops_early_without_error():
    w = qens(6)
    fitter = ScipyMultiFitter(w.obj, w.native_fit_function, parameters=w.native_parameters)
    fitter.max_evaluations = 2
    results = fitter.fit(
        x=w.x,
        y=w.y,
        weights=w.weights,
        engine_kwargs={'jacobian_blocks': (_qens_uses(6), [len(y) for y in w.y])},
    )
    assert results[0].success is False


def test_multi_dataset_with_dependents_equals_fast_lmfit():
    from benchmarks.harness.workloads import WORKLOADS

    a, b = WORKLOADS['qens-10'](), WORKLOADS['qens-10']()
    ra = FastMultiFitter(a.obj, a.native_fit_function, parameters=a.native_parameters).fit(
        x=a.x, y=a.y, weights=a.weights
    )
    rb = ScipyMultiFitter(b.obj, b.native_fit_function, parameters=b.native_parameters).fit(
        x=b.x, y=b.y, weights=b.weights
    )
    assert sum(r.chi2 for r in rb) == pytest.approx(sum(r.chi2 for r in ra), rel=1e-5)
    np.testing.assert_allclose(
        [q.value for q in b.native_parameters], [q.value for q in a.native_parameters], rtol=1e-3
    )


