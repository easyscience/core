# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""
Fast writes for *legacy* models, i.e. ``f(x)`` that read ``Parameter.value`` (the unchanged ``Fitter`` contract).

Why the public setter is bypassed (decision recorded 2026-11-08): ``Parameter.value = v`` type-checks, clamps and then
calls ``_notify_observers()``; measured at 1.3-1.7 us per write against 0.23-0.28 us for ``_scalar.value = v``
(``RESULTS.md``, micro-benchmarks). It is safe to skip exactly when (a) nothing observes the parameter, so no
dependent can go stale, and (b) the value is already clamped. ``_ineligible`` checks (a) at fit time and a vectorised
``ParameterArray.set_values`` guarantees (b). When (a) fails the stock engine runs unchanged and one line is logged.
After convergence the stock write-back goes through the public setter.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from easyscience import global_object
from easyscience._fast.parameter_array import ParameterArray
from easyscience.fitting.engine_base import PARAMETER_PREFIX
from easyscience.fitting.fitter import Fitter
from easyscience.fitting.minimizers import Minimizers
from easyscience.fitting.minimizers.factory import factory
from easyscience.fitting.minimizers.minimizer_lmfit import LMFit
from easyscience.fitting.multi_fitter import MultiFitter


def _ineligible(free_parameters: list) -> str | None:
    """Reason the fast write path is unsafe, or ``None`` if every free parameter is independent and unobserved."""
    for parameter in free_parameters:
        if not parameter.independent:
            return f'{parameter.unique_name} is a dependent parameter'
        if parameter._observers:
            return f'{parameter.unique_name} has observers (dependents)'
    return None


class LegacyFastLMFit(LMFit):
    """``LMFit`` that writes values straight into the scipp scalars when that is provably safe."""

    used_fast_path: bool = False
    on_decision: Callable[[bool], None] | None = None  # lets the fitter keep the flag after the engine is rebuilt

    def _generate_fit_function(self) -> Callable:
        free = list(self._object.get_free_parameters())
        reason = _ineligible(free)
        self.used_fast_path = reason is None
        if self.on_decision is not None:
            self.on_decision(self.used_fast_path)
        if reason is not None:
            global_object.log.getLogger('fitting.fast').info(
                f'Fast write path not used, fallback to the stock engine: {reason}.'
            )
            return super()._generate_fit_function()

        func = self._original_fit_function
        self._cached_pars, self._cached_pars_vals = {}, {}
        for parameter in free:
            self._cached_pars[parameter.unique_name] = parameter
            self._cached_pars_vals[parameter.unique_name] = (parameter.value, parameter.error)
        parameters = list(self._cached_pars.values())
        array = ParameterArray(
            np.array([p.value for p in parameters]),
            min=np.array([p.min for p in parameters]),
            max=np.array([p.max for p in parameters]),
        )
        scalars = [p._scalar for p in parameters]
        names = [PARAMETER_PREFIX + str(key) for key in self._cached_pars]
        view, n = array.values, len(names)

        def _fit_function(x: np.ndarray, **kwargs) -> np.ndarray:
            array.set_values(np.fromiter((kwargs[name] for name in names), float, n))
            for scalar, value in zip(scalars, view.tolist()):
                scalar.value = value
            return func(x)

        _fit_function.__signature__ = self._create_signature(self._cached_pars)
        return _fit_function


class _LegacyFastMixin:
    """Selects ``LegacyFastLMFit`` for lmfit (stock engine otherwise) and keeps the fast-path decision."""

    used_fast_path: bool | None = None  # decision of the last fit; None before the first

    def _record(self, decision: bool) -> None:
        self.used_fast_path = decision

    def _update_minimizer(self, minimizer_enum: Minimizers) -> None:
        if minimizer_enum.package == 'lm':
            self._minimizer = LegacyFastLMFit(
                obj=self._fit_object, fit_function=self.fit_function, minimizer_enum=minimizer_enum
            )
            self._minimizer.on_decision = self._record
        else:
            self._minimizer = factory(minimizer_enum, self._fit_object, self.fit_function)
        self._enum_current_minimizer = minimizer_enum


class LegacyFastFitter(_LegacyFastMixin, Fitter):
    """``Fitter`` with the same calling convention (``f(x)`` reading ``Parameter``s) and the fast write path."""


class LegacyFastMultiFitter(_LegacyFastMixin, MultiFitter):
    """``MultiFitter`` with the same calling convention and the fast write path."""
