import numpy as np
import pytest

from easyscience import Fitter
from easyscience import Parameter
from easyscience import global_object
from easyscience._fast.fast_fitter import FastFitter
from easyscience.base_classes import ModelBase
from easyscience.fitting.minimizers import FitError
from easyscience.fitting.minimizers import Minimizers


@pytest.fixture(autouse=True)
def _clean():
    global_object.registry.clear()


class Line(ModelBase):
    def __init__(self, m=1.0, c=0.0, fixed_k=2.0):
        super().__init__()
        self._m = Parameter(m, min=-10, max=10, fixed=False)
        self._c = Parameter(c, min=-10, max=10, fixed=False)
        self._k = Parameter(fixed_k, min=-10, max=10, fixed=True)

    @property
    def m(self):
        return self._m

    @property
    def c(self):
        return self._c

    @property
    def k(self):
        return self._k

    def legacy(self, x):
        return self.m.value * x + self.c.value + 0.0 * self.k.value


def data():
    x = np.linspace(0, 1, 50)
    rng = np.random.default_rng(1)
    y = 3.0 * x - 1.0 + rng.normal(scale=0.01, size=x.size)
    return x, y, np.full_like(x, 100.0)


def native_for(obj):
    """Native model; ``p`` follows ``get_free_parameters()`` order, which is not declaration order."""
    names = [q.unique_name for q in obj.get_free_parameters()]
    im, ic = names.index(obj.m.unique_name), names.index(obj.c.unique_name)
    return lambda x, p: p[im] * x + p[ic]


def test_equals_legacy_fitter():
    x, y, w = data()
    legacy_obj = Line()
    legacy = Fitter(legacy_obj, legacy_obj.legacy).fit(x, y, weights=w)
    fast_obj = Line()
    fast = FastFitter(fast_obj, native_for(fast_obj)).fit(x, y, weights=w)
    assert fast.success and legacy.success
    assert fast.n_evaluations == legacy.n_evaluations
    assert fast.chi2 == pytest.approx(legacy.chi2, rel=1e-10)
    np.testing.assert_allclose(list(fast.p.values()), list(legacy.p.values()), rtol=1e-10)
    assert fast_obj.m.value == pytest.approx(legacy_obj.m.value, rel=1e-10)
    assert fast_obj.m.error == pytest.approx(legacy_obj.m.error, rel=1e-8)


def test_parameters_untouched_during_the_loop():
    x, y, w = data()
    obj = Line(m=1.0, c=0.5)
    seen = []
    inner = native_for(obj)

    def spying(x, p):
        seen.append((obj.m.value, obj.c.value))
        return inner(x, p)

    FastFitter(obj, spying).fit(x, y, weights=w)
    assert len(seen) > 3 and set(seen) == {(1.0, 0.5)}


def test_bounds_respected():
    x, y, w = data()
    obj = Line()
    obj.m.max = 2.0  # truth is 3.0
    FastFitter(obj, native_for(obj)).fit(x, y, weights=w)
    assert obj.m.value <= 2.0 + 1e-12


def test_fixed_parameter_excluded_and_untouched():
    x, y, w = data()
    obj = Line(fixed_k=2.0)
    result = FastFitter(obj, native_for(obj)).fit(x, y, weights=w)
    assert len(result.p) == 2 and obj.k.value == 2.0


def test_model_exception_restores_values_and_raises_fiterror():
    x, y, w = data()
    obj = Line(m=1.0, c=0.5)

    def broken(x, p):
        raise RuntimeError('boom')

    with pytest.raises(FitError):
        FastFitter(obj, broken).fit(x, y, weights=w)
    assert (obj.m.value, obj.c.value) == (1.0, 0.5)


def test_non_lmfit_minimizer_rejected():
    obj = Line()
    fitter = FastFitter(obj, native_for(obj))
    with pytest.raises(NotImplementedError):
        fitter.switch_minimizer(Minimizers.Bumps)


def test_evaluate_uses_given_parameters():
    x, _, _ = data()
    obj = Line()
    fitter = FastFitter(obj, native_for(obj))
    pnames = {f'p{k}': v for k, v in zip([obj.m.unique_name, obj.c.unique_name], [2.0, 1.0])}
    np.testing.assert_allclose(fitter.minimizer.evaluate(x, pnames), 2.0 * x + 1.0)


def test_explicit_parameter_order_defines_p():
    """`parameters=[...]` fixes the layout of p, so a native model does not depend on name sorting."""
    x, y, w = data()
    obj = Line()
    # reversed relative to get_free_parameters() order (c, m)
    f = FastFitter(obj, lambda x, p: p[0] * x + p[1], parameters=[obj.m, obj.c])
    result = f.fit(x, y, weights=w)
    assert obj.m.value == pytest.approx(3.0, abs=0.05) and obj.c.value == pytest.approx(
        -1.0, abs=0.05
    )
    assert result.success


def test_explicit_parameter_order_must_match_free_parameters():
    obj = Line()
    with pytest.raises(FitError, match='free'):
        FastFitter(obj, native_for(obj), parameters=[obj.m]).fit(*data()[:2], weights=data()[2])
    with pytest.raises(FitError, match='free'):
        FastFitter(obj, native_for(obj), parameters=[obj.m, obj.c, obj.k]).fit(
            *data()[:2], weights=data()[2]
        )
