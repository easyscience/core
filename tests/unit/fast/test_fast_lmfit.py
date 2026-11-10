# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

from easyscience import Fitter
from easyscience import Parameter
from easyscience import global_object
from easyscience._fast.fast_fitter import FastFitter
from easyscience._fast.fast_fitter import FastMultiFitter
from easyscience.base_classes import ModelBase
from easyscience.fitting.minimizers import FitError
from easyscience.fitting.minimizers import Minimizers
from easyscience.fitting.multi_fitter import MultiFitter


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


def native(x, p):
    """Native model; ``p`` is ``(m, c)``, the order given as ``parameters=``."""
    return p[0] * x + p[1]


def fast_fitter(obj, model=native):
    return FastFitter(obj, model, parameters=[obj.m, obj.c])


def test_equals_legacy_fitter():
    x, y, w = data()
    legacy_obj = Line()
    legacy = Fitter(legacy_obj, legacy_obj.legacy).fit(x, y, weights=w)
    fast_obj = Line()
    fast = fast_fitter(fast_obj).fit(x, y, weights=w)
    assert fast.success and legacy.success
    assert fast.n_evaluations == legacy.n_evaluations
    assert fast.chi2 == pytest.approx(legacy.chi2, rel=1e-10)
    for name in (
        'm',
        'c',
    ):  # the result follows the order of `parameters=`, so compare per parameter
        got = fast.p['p' + getattr(fast_obj, name).unique_name]
        assert got == pytest.approx(
            legacy.p['p' + getattr(legacy_obj, name).unique_name], rel=1e-10
        )
    assert fast_obj.m.value == pytest.approx(legacy_obj.m.value, rel=1e-10)
    assert fast_obj.m.error == pytest.approx(legacy_obj.m.error, rel=1e-8)


def test_parameters_untouched_during_the_loop():
    x, y, w = data()
    obj = Line(m=1.0, c=0.5)
    seen = []
    inner = native

    def spying(x, p):
        seen.append((obj.m.value, obj.c.value))
        return inner(x, p)

    fast_fitter(obj, spying).fit(x, y, weights=w)
    assert len(seen) > 3 and set(seen) == {(1.0, 0.5)}


def test_bounds_respected():
    x, y, w = data()
    obj = Line()
    obj.m.max = 2.0  # truth is 3.0
    fast_fitter(obj).fit(x, y, weights=w)
    assert obj.m.value <= 2.0 + 1e-12


def test_fixed_parameter_excluded_and_untouched():
    x, y, w = data()
    obj = Line(fixed_k=2.0)
    result = fast_fitter(obj).fit(x, y, weights=w)
    assert len(result.p) == 2 and obj.k.value == 2.0


def test_model_exception_restores_values_and_raises_fiterror():
    x, y, w = data()
    obj = Line(m=1.0, c=0.5)

    def broken(x, p):
        raise RuntimeError('boom')

    with pytest.raises(FitError):
        fast_fitter(obj, broken).fit(x, y, weights=w)
    assert (obj.m.value, obj.c.value) == (1.0, 0.5)


def test_non_lmfit_minimizer_rejected():
    obj = Line()
    fitter = fast_fitter(obj)
    with pytest.raises(NotImplementedError):
        fitter.switch_minimizer(Minimizers.Bumps)


def test_evaluate_uses_given_parameters():
    x, _, _ = data()
    obj = Line()
    fitter = fast_fitter(obj)
    pnames = {f'p{k}': v for k, v in zip([obj.m.unique_name, obj.c.unique_name], [2.0, 1.0])}
    np.testing.assert_allclose(fitter.minimizer.evaluate(x, pnames), 2.0 * x + 1.0)


def test_explicit_parameter_order_defines_p():
    """`parameters=[...]` fixes the layout of p, so a native model does not depend on name sorting."""
    x, y, w = data()
    obj = Line()
    # declaration order (m, c) differs from the get_free_parameters() order (c, m)
    f = FastFitter(obj, lambda x, p: p[0] * x + p[1], parameters=[obj.m, obj.c])
    result = f.fit(x, y, weights=w)
    assert obj.m.value == pytest.approx(3.0, abs=0.05) and obj.c.value == pytest.approx(
        -1.0, abs=0.05
    )
    assert result.success


def test_explicit_parameter_order_must_match_free_parameters():
    obj = Line()
    with pytest.raises(FitError, match='free'):
        FastFitter(obj, native, parameters=[obj.m]).fit(*data()[:2], weights=data()[2])
    with pytest.raises(FitError, match='free'):
        FastFitter(obj, native, parameters=[obj.m, obj.c, obj.k]).fit(
            *data()[:2], weights=data()[2]
        )


def test_parameters_argument_is_required():
    """Without it `p` would follow the alphabetical order of attribute names and could be swapped silently."""
    with pytest.raises(TypeError):
        FastFitter(Line(), native)


def test_retry_after_a_failed_fit_uses_the_new_x():
    x, y, w = data()
    calls, seen = [0], []

    def model(xx, p):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError('boom')
        seen.append(float(xx[0]))
        return native(xx, p)

    fitter = fast_fitter(Line(), model)
    with pytest.raises(FitError):
        fitter.fit(x, y, weights=w)
    fitter.fit(x + 5.0, y, weights=w)
    assert set(seen) == {5.0}


def test_model_cannot_write_to_p():
    x, y, w = data()

    def writing(xx, p):
        p[0] = 0.0
        return native(xx, p)

    with pytest.raises(FitError):
        fast_fitter(Line(), writing).fit(x, y, weights=w)


def test_multi_fitter_equals_legacy_multi_fitter():
    x, y, w = data()
    y2 = y + 0.3 * x
    la, lb = Line(), Line()
    legacy = MultiFitter([la, lb], [la.legacy, lb.legacy]).fit(x=[x, x], y=[y, y2], weights=[w, w])
    fa, fb = Line(), Line()
    fast = FastMultiFitter(
        [fa, fb],
        [lambda xx, p: p[0] * xx + p[1], lambda xx, p: p[2] * xx + p[3]],
        parameters=[fa.m, fa.c, fb.m, fb.c],
    ).fit(x=[x, x], y=[y, y2], weights=[w, w])
    for f, l in zip(fast, legacy):
        assert f.n_evaluations == l.n_evaluations
        assert f.chi2 == pytest.approx(l.chi2, rel=1e-10)
    assert (fa.m.value, fa.c.value, fb.m.value, fb.c.value) == pytest.approx(
        (la.m.value, la.c.value, lb.m.value, lb.c.value), rel=1e-8
    )
