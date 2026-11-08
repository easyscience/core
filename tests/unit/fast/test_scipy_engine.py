import numpy as np
import pytest

from easyscience import Parameter
from easyscience import global_object
from easyscience._fast.fast_fitter import FastFitter
from easyscience._fast.fast_fitter import FastMultiFitter
from easyscience._fast.scipy_engine import ScipyFitter
from easyscience._fast.scipy_engine import ScipyMultiFitter
from easyscience.base_classes import ModelBase
from easyscience.fitting.minimizers import FitError
from benchmarks.harness.workloads import WORKLOADS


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
        ScipyFitter(obj, native, parameters=[obj.m, obj.c]).fit(x, y, weights=w, progress_callback=print)


def test_multi_dataset_with_dependents_equals_fast_lmfit():
    a, b = WORKLOADS['qens-10'](), WORKLOADS['qens-10']()
    ra = FastMultiFitter(a.obj, a.native_fit_function, parameters=a.native_parameters).fit(
        x=a.x, y=a.y, weights=a.weights)
    rb = ScipyMultiFitter(b.obj, b.native_fit_function, parameters=b.native_parameters).fit(
        x=b.x, y=b.y, weights=b.weights)
    assert sum(r.chi2 for r in rb) == pytest.approx(sum(r.chi2 for r in ra), rel=1e-5)
    np.testing.assert_allclose(
        [q.value for q in b.native_parameters], [q.value for q in a.native_parameters], rtol=1e-3)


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
    ScipyFitter(obj, native, parameters=[obj.m, obj.c]).fit(x, np.array([1.0]), weights=np.array([1.0]))
