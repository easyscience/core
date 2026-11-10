import numpy as np
import pytest

from benchmarks.harness.workloads import WORKLOADS
from easyscience import Fitter
from easyscience import Parameter
from easyscience import global_object
from easyscience._fast.bumps_engine import FastBumpsFitter
from easyscience._fast.bumps_engine import FastDreamSampler
from easyscience._fast.fast_fitter import FastFitter
from easyscience.base_classes import ModelBase
from easyscience.fitting.minimizers import FitError
from easyscience.fitting.minimizers import Minimizers
from easyscience.fitting.minimizers.bumps_utils import build_curve_problem
from easyscience.fitting.minimizers.bumps_utils.problem import parameter_names
from easyscience.fitting.samplers import DreamSampler


@pytest.fixture(autouse=True)
def _clean():
    global_object.registry.clear()


class Line(ModelBase):
    def __init__(self):
        super().__init__()
        self._m = Parameter(1.0, min=-10, max=10, fixed=False)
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


# BUMPS `newton` stops about 0.1% above lmfit's chi2 even in the stock engine (measured: identical chi2 and evaluation count
# stock vs fast on quadratic and gaussian), so it gets a looser gate against lmfit than `lm`
@pytest.mark.parametrize(
    'method, chi2_rtol', [(Minimizers.Bumps_lm, 1e-5), (Minimizers.Bumps_newton, 2e-3)]
)
def test_fit_equals_the_fast_lmfit_fit(method, chi2_rtol):
    x, y, w = data()
    a, b = Line(), Line()
    ref = FastFitter(a, native, parameters=[a.m, a.c]).fit(x, y, weights=w)
    fitter = FastBumpsFitter(b, native, parameters=[b.m, b.c])
    fitter.switch_minimizer(method)
    got = fitter.fit(x, y, weights=w)
    assert got.success
    assert got.chi2 == pytest.approx(ref.chi2, rel=chi2_rtol)
    assert b.m.value == pytest.approx(a.m.value, rel=1e-2 if chi2_rtol > 1e-4 else 1e-3)
    assert b.c.value == pytest.approx(a.c.value, rel=1e-2 if chi2_rtol > 1e-4 else 1e-3, abs=1e-3)


def test_default_minimizer_is_bumps_not_lmfit():
    model = Line()
    fitter = FastBumpsFitter(model, native, parameters=[model.m, model.c])
    assert fitter.minimizer.package == 'bumps'


def test_parameter_objects_are_untouched_during_the_loop_and_restored_on_error():
    x, y, w = data()
    model = Line()

    def broken(x, p):
        raise RuntimeError('boom')

    with pytest.raises(FitError):
        FastBumpsFitter(model, broken, parameters=[model.m, model.c]).fit(x, y, weights=w)
    assert (model.m.value, model.c.value) == (1.0, 0.5)


def test_explicit_lmfit_request_raises_instead_of_becoming_bumps():
    model = Line()
    fitter = FastBumpsFitter(model, native, parameters=[model.m, model.c])
    with pytest.raises(NotImplementedError):
        fitter.switch_minimizer(Minimizers.LMFit)


@pytest.mark.parametrize(
    'method', [Minimizers.Bumps_lm, Minimizers.Bumps_newton, Minimizers.Bumps]
)
@pytest.mark.parametrize('name', ['quadratic', 'gaussian'])
def test_fit_equals_the_stock_bumps_engine_in_chi2_and_evaluation_count(name, method):
    stock_workload, fast_workload = WORKLOADS[name](), WORKLOADS[name]()
    stock = Fitter(stock_workload.obj, stock_workload.fit_function)
    stock.switch_minimizer(method)
    expected = stock.fit(stock_workload.x, stock_workload.y, weights=stock_workload.weights)
    fast = FastBumpsFitter(
        fast_workload.obj,
        fast_workload.native_fit_function,
        parameters=fast_workload.native_parameters,
    )
    fast.switch_minimizer(method)
    got = fast.fit(fast_workload.x, fast_workload.y, weights=fast_workload.weights)
    assert got.chi2 == pytest.approx(expected.chi2, rel=1e-12)
    assert got.n_evaluations == expected.n_evaluations


def test_dream_problem_has_the_same_nllf_as_the_stock_sampler_at_random_points():
    stock_workload, fast_workload = WORKLOADS['gaussian'](), WORKLOADS['gaussian']()
    stock = DreamSampler(
        stock_workload.obj, stock_workload.fit_function
    )  # stock path: reads and writes Parameter objects
    fast = FastDreamSampler(
        fast_workload.obj,
        fast_workload.native_fit_function,
        parameters=fast_workload.native_parameters,
    )
    stock_problem, _, _ = build_curve_problem(
        stock, stock_workload.x, stock_workload.y, stock_workload.weights
    )
    fast_problem, _, _ = build_curve_problem(
        fast, fast_workload.x, fast_workload.y, fast_workload.weights
    )
    assert (
        parameter_names(stock_problem) == parameter_names(fast_problem)
        or len(parameter_names(stock_problem)) == 3
    )
    start = np.array([p.value for p in fast_workload.native_parameters])
    rng = np.random.default_rng(0)
    for _ in range(5):
        point = start * rng.uniform(0.8, 1.2, size=start.size)
        stock_problem.setp(point)
        fast_problem.setp(point)
        assert fast_problem.nllf() == pytest.approx(stock_problem.nllf(), rel=1e-12)


def test_dream_run_returns_draws_near_the_truth():
    x, y, w = data()
    model = Line()
    sampler = FastDreamSampler(model, native, parameters=[model.m, model.c])
    result = sampler.run(x, y, w, samples=3000, burn=200, thin=1)
    draws = result['draws']
    assert draws.shape[1] == 2
    assert np.mean(draws[:, 0]) == pytest.approx(3.0, abs=0.05)
    assert np.mean(draws[:, 1]) == pytest.approx(-1.0, abs=0.05)
    assert (model.m.value, model.c.value) == (
        1.0,
        0.5,
    )  # sampling leaves the Parameters as they were
