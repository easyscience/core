# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""
Fast writes for *legacy* models, i.e. ``f(x)`` that read ``Parameter.value`` (the unchanged ``Fitter`` contract).

Why the public setter is bypassed (decision recorded 2026-11-08): ``Parameter.value = v`` type-checks, clamps and then
calls ``_notify_observers()``; measured at 1.3-1.7 us per write against 0.23-0.28 us for ``_scalar.value = v``
(``RESULTS.md``, micro-benchmarks). It is safe to skip exactly when (a) nothing observes the parameter except dependents that are recomputed in the loop, and
(b) the value is already clamped. ``_plan`` checks (a) at fit time and a vectorised ``ParameterArray.set_values``
guarantees (b). When (a) fails the stock engine runs unchanged and one line is logged.
After convergence the stock write-back goes through the public setter.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from easyscience import global_object
from easyscience._fast.sympy_dependency import UnsafeExpression
from easyscience._fast.sympy_dependency import compile_ast_values
from easyscience._fast.parameter_array import ParameterArray
from easyscience.fitting.engine_base import PARAMETER_PREFIX
from easyscience.fitting.fitter import Fitter
from easyscience.fitting.minimizers import Minimizers
from easyscience.fitting.minimizers.factory import factory
from easyscience.fitting.minimizers.minimizer_lmfit import LMFit
from easyscience.variable import Parameter
from easyscience.fitting.multi_fitter import MultiFitter


def _plan(free_parameters: list, compile_values: Callable) -> tuple[str | None, list]:
    """
    Decide whether the fast write path is safe and, if free parameters have dependents, how to recompute them.

    Safe means: every free parameter is independent, and every observer of a free parameter is a *compilable*
    dependent: a dimensionless ``Parameter`` with no observers of its own, no desired unit, depending only on
    dimensionless independent parameters, with an expression that passes the AST gate. The plan lists, per
    dependent, ``(scalar, function, free indices, constants)``; the loop writes ``scalar.value = function(...)``,
    skipping asteval and the temporary ``Parameter``. Variance, bounds and unit of a dependent are not updated
    inside the loop (only its value); the write-back after convergence runs the full cascade.

    Returns
    -------
    tuple[str | None, list]
        ``(reason, [])`` if unsafe, else ``(None, plan)``.
    """
    index = {p.unique_name: i for i, p in enumerate(free_parameters)}
    dependents = {}
    for parameter in free_parameters:
        if not parameter.independent:
            return f'{parameter.unique_name} is a dependent parameter', []
        for observer in parameter._observers:
            dependents[observer.unique_name] = observer
    plan = []
    for dependent in dependents.values():
        reason, entry = _compile_dependent(dependent, index, compile_values)
        if reason is not None:
            return f'{dependent.unique_name}: {reason}', []
        plan.append(entry)
    return None, plan


def _compile_dependent(dependent, index: dict, compile_values: Callable):
    if not isinstance(dependent, Parameter) or dependent.independent:
        return 'observer is not a dependent Parameter', None
    if dependent._observers:
        return 'has dependents of its own', None
    if dependent._desired_unit is not None or str(dependent.unit) != 'dimensionless':
        return 'has a unit (only dimensionless dependents are compiled)', None
    free_names, free_indices, const_names, constants = [], [], [], []
    for name, source in dependent._dependency_map.items():
        if str(source.unit) != 'dimensionless':
            return f'input {name!r} has a unit', None
        if source.unique_name in index:
            free_names.append(name)
            free_indices.append(index[source.unique_name])
        elif isinstance(source, Parameter) and not source.independent:
            return f'input {name!r} is itself dependent', None
        else:
            const_names.append(name)
            constants.append(float(source.value))
    try:
        function = compile_values(dependent._clean_dependency_string, free_names + const_names)
    except UnsafeExpression as error:
        return f'expression not compilable ({error})', None
    return None, (dependent._scalar, function, free_indices, constants)


class LegacyFastLMFit(LMFit):
    """``LMFit`` that writes values straight into the scipp scalars when that is provably safe."""

    used_fast_path: bool = False
    dependency_compiler: Callable = staticmethod(compile_ast_values)  # or compile_sympy_values (needs sympy)
    on_decision: Callable[[bool], None] | None = None  # lets the fitter keep the flag after the engine is rebuilt

    def _generate_fit_function(self) -> Callable:
        # a parameter shared by several fit objects is listed once per object; keep one, in first-seen order
        free = list({p.unique_name: p for p in self._object.get_free_parameters()}.values())
        reason, plan = _plan(free, self.dependency_compiler)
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
            values = view.tolist()
            for scalar, value in zip(scalars, values):
                scalar.value = value
            for scalar, function, indices, constants in plan:
                scalar.value = float(function(*[values[i] for i in indices], *constants))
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
