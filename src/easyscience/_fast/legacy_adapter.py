# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""
Fast writes for *legacy* models, i.e. ``f(x)`` that read
``Parameter.value`` (the unchanged ``Fitter`` contract).

Why the public setter is bypassed (decision recorded 2026-11-08):
``Parameter.value = v`` type-checks, clamps and then calls
``_notify_observers()``; measured at 1.3-1.7 us per write against
0.23-0.28 us for ``_scalar.value = v`` (``RESULTS.md``,
micro-benchmarks). It is safe to skip exactly when (a) nothing observes
the parameter except dependents that are recomputed in the loop, and (b)
the value is already clamped. ``_plan`` checks (a) at fit time and a
vectorised ``ParameterArray.set_values`` guarantees (b). When (a) fails
the stock engine runs unchanged and one line is logged. After
convergence the stock write-back goes through the public setter.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from easyscience import global_object
from easyscience._fast.parameter_array import ParameterArray
from easyscience._fast.scipy_engine import ScipyLeastSquares
from easyscience._fast.sympy_dependency import UnsafeExpression
from easyscience._fast.sympy_dependency import compile_ast_values
from easyscience._fast.sympy_dependency import parse_to_sympy
from easyscience.fitting.engine_base import PARAMETER_PREFIX
from easyscience.fitting.fitter import Fitter
from easyscience.fitting.minimizers import Minimizers
from easyscience.fitting.minimizers.factory import factory
from easyscience.fitting.minimizers.minimizer_lmfit import LMFit
from easyscience.fitting.multi_fitter import MultiFitter
from easyscience.variable import Parameter


def _plan(free_parameters: list, compile_values: Callable) -> tuple[str | None, list]:
    """
    Decide whether the fast write path is safe and, if free parameters
    have dependents, how to recompute them.

    Safe means: every free parameter is independent, and every dependent
    downstream of a free parameter (also through other dependents) is
    *compilable*: a ``Parameter`` without a desired unit whose inputs
    all share its one unit (so Scipp never converts between units and
    the raw floats are exact), with an expression that passes the AST
    gate. Compiled values must also reproduce the stock value at the
    current point, which catches a mismatch the gate cannot see.

    The plan is ordered so every dependent comes after its inputs: a
    list of ``(scalar, function, slots, constants)``. ``slots`` index a
    vector that starts as the free values and grows by one entry per
    dependent. Only the value of a dependent is written inside the loop;
    its variance, bounds and unit are outputs that the residual never
    reads, and the write-back after convergence runs the full cascade
    (tests compare all of them with a stock fit).

    Returns
    -------
    tuple[str | None, list]
        ``(reason, [])`` if unsafe, else ``(None, plan)``.
    """
    index = {p.unique_name: i for i, p in enumerate(free_parameters)}
    if any(not p.independent for p in free_parameters):
        return 'a free parameter is itself a dependent parameter', []
    downstream, queue = {}, [o for p in free_parameters for o in p._observers]
    while queue:  # every dependent reachable from a free parameter
        observer = queue.pop()
        if observer.unique_name in downstream:
            continue
        if not isinstance(observer, Parameter) or observer.independent:
            return f'{observer.unique_name}: observer is not a dependent Parameter', []
        downstream[observer.unique_name] = observer
        queue.extend(observer._observers)
    plan, slots, pending = [], dict(index), dict(downstream)
    while pending:  # topological order: take dependents whose in-loop inputs are all placed
        ready = [
            d
            for d in pending.values()
            if all(s.unique_name not in pending for s in d._dependency_map.values())
        ]
        if not ready:
            return 'dependency chain could not be ordered', []
        for dependent in ready:
            reason, entry = _compile_dependent(dependent, slots, set(downstream), compile_values)
            if reason is not None:
                return f'{dependent.unique_name}: {reason}', []
            slots[dependent.unique_name] = len(slots)
            plan.append(entry)
            del pending[dependent.unique_name]
    reason = _verify(plan, [float(p.value) for p in free_parameters], list(downstream.values()))
    return (reason, []) if reason else (None, plan)


def _compile_dependent(dependent, slots: dict, in_loop: set, compile_values: Callable):
    if dependent._desired_unit is not None:
        return 'has a desired unit (conversion)', None
    units = {str(source.unit) for source in dependent._dependency_map.values()}
    if len(units) > 1:
        return f'inputs have different units {sorted(units)}', None
    loop_names, loop_slots, const_names, constants = [], [], [], []
    for name, source in dependent._dependency_map.items():
        if source.unique_name in slots:
            loop_names.append(name)
            loop_slots.append(slots[source.unique_name])
        elif source.unique_name in in_loop:
            return f'input {name!r} is not ordered before it', None
        else:
            const_names.append(name)
            constants.append(float(source.value))
    try:
        function = compile_values(dependent._clean_dependency_string, loop_names + const_names)
    except UnsafeExpression as error:
        return f'expression not compilable ({error})', None
    return None, (dependent._scalar, function, loop_slots, constants)


def _verify(plan: list, free_values: list, dependents: list) -> str | None:
    """
    Run the plan at the current values and compare with the stock
    dependents' values (they are up to date).
    """
    values = list(free_values)
    for scalar, function, slots, constants in plan:
        values.append(float(function(*[values[i] for i in slots], *constants)))
    stock = {id(d._scalar): float(d.value) for d in dependents}
    for (scalar, *_), computed in zip(plan, values[len(free_values) :]):
        if not np.isclose(computed, stock[id(scalar)], rtol=1e-12, atol=1e-300):
            return f'compiled value {computed!r} differs from stock {stock[id(scalar)]!r} at the current point'
    return None


_VARIANCE_FUNCTIONS: dict = {}  # canonical expression shape -> compiled g; QENS-like fits repeat one shape for every Q


def _exact_variance_function(canonical, variable: tuple):
    """
    ``g(*values, *variances)`` for ``canonical`` over symbols
    ``x0..xn``, differentiating only the ``variable`` ones.
    """
    import sympy

    key = (sympy.srepr(canonical), variable)
    if key not in _VARIANCE_FUNCTIONS:
        symbols = [sympy.Symbol(f'x{i}') for i in range(len(variable))]
        variances = [sympy.Symbol(f'v{i}') for i in range(len(variable))]
        total = sum(
            (
                sympy.diff(canonical, s) ** 2 * v
                for s, v, varies in zip(symbols, variances, variable)
                if varies
            ),
            sympy.Integer(0),
        )
        _VARIANCE_FUNCTIONS[key] = sympy.lambdify(symbols + variances, total, modules='numpy')
    return _VARIANCE_FUNCTIONS[key]


def apply_exact_variances(free_parameters: list) -> None:
    """
    Overwrite the variance of every dependent downstream of
    ``free_parameters`` with the first-order propagation from its
    *independent* ancestors, so a shared ancestor counts once (the
    diamond ``d = 2*m; e = 3*d + m`` gives ``49 var(m)``; chaining Scipp
    operations gives ``37 var(m)`` because it treats ``d`` and ``m`` as
    independent).

    Runs after the fit, when the public cascade has already set values
    and the stock variances. A dependent is left with the stock variance
    (one log line) if it cannot be expressed in raw floats: a desired
    unit, inputs with different units, an expression SymPy cannot take
    (conditionals) or no SymPy installed. Ancestors are treated as
    independent of each other: ``Parameter`` stores no covariance, so
    correlations between parameters of one fit are not included.
    """
    log = global_object.log.getLogger('fitting.fast')
    try:
        import sympy  # only in the fast-spike environment
    except ImportError:
        log.info('SymPy is not installed: dependents keep the stock (Scipp) variance.')
        return
    dependents, queue = {}, [o for p in free_parameters for o in p._observers]
    while queue:
        observer = queue.pop()
        if (
            isinstance(observer, Parameter)
            and not observer.independent
            and observer.unique_name not in dependents
        ):
            dependents[observer.unique_name] = observer
            queue.extend(observer._observers)
    expressions: dict = {}  # unique_name -> (sympy expression, leaf parameters in order of first appearance) or None

    def express(parameter):
        if parameter.independent:
            return sympy.Symbol(parameter.unique_name), [parameter]
        if parameter.unique_name not in expressions:
            expressions[parameter.unique_name] = None
            sources = parameter._dependency_map
            if (
                parameter._desired_unit is None
                and len({str(s.unit) for s in sources.values()}) <= 1
            ):
                parts = {name: express(source) for name, source in sources.items()}
                if all(part is not None for part in parts.values()):
                    leaves = list(
                        {
                            leaf.unique_name: leaf for _, ls in parts.values() for leaf in ls
                        }.values()
                    )
                    try:
                        parsed = parse_to_sympy(
                            parameter._clean_dependency_string,
                            {n: e for n, (e, _) in parts.items()},
                        )
                        expressions[parameter.unique_name] = (parsed, leaves)
                    except UnsafeExpression:
                        pass
        return expressions[parameter.unique_name]

    for dependent in dependents.values():
        entry = express(dependent)
        if entry is None:
            log.info(
                f'{dependent.unique_name}: exact variance not available, keeping the stock variance.'
            )
            continue
        expression, leaves = entry
        if all(leaf.variance is None for leaf in leaves):
            continue  # nothing to propagate; the stock result (None) is already right
        symbols = [sympy.Symbol(leaf.unique_name) for leaf in leaves]
        names = [sympy.Symbol(f'x{i}') for i in range(len(leaves))]
        canonical = expression.xreplace(dict(zip(symbols, names)))
        variable = tuple(bool(leaf.variance) for leaf in leaves)
        function = _exact_variance_function(canonical, variable)
        variances = [float(leaf.variance or 0.0) for leaf in leaves]
        dependent._scalar.variance = float(
            function(*[float(leaf.value) for leaf in leaves], *variances)
        )


class LegacyFastLMFit(LMFit):
    """
    ``LMFit`` that writes values straight into the scipp scalars when
    that is provably safe.
    """

    used_fast_path: bool = False
    dependency_compiler: Callable = staticmethod(
        compile_ast_values
    )  # or compile_sympy_values (needs sympy)
    on_decision: Callable[[bool], None] | None = (
        None  # lets the fitter keep the flag after the engine is rebuilt
    )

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
            for scalar, function, slots, constants in plan:
                value = float(function(*[values[i] for i in slots], *constants))
                values.append(value)
                scalar.value = value
            return func(x)

        _fit_function.__signature__ = self._create_signature(self._cached_pars)
        return _fit_function

    def fit(self, *args, **kwargs):
        results = super().fit(*args, **kwargs)
        apply_exact_variances(
            list({p.unique_name: p for p in self._object.get_free_parameters()}.values())
        )
        return results


class _LegacyFastMixin:
    """
    Selects ``LegacyFastLMFit`` for lmfit (stock engine otherwise) and
    keeps the fast-path decision.
    """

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
    """
    ``Fitter`` with the same calling convention (``f(x)`` reading
    ``Parameter``s) and the fast write path.
    """


class LegacyFastMultiFitter(_LegacyFastMixin, MultiFitter):
    """
    ``MultiFitter`` with the same calling convention and the fast write
    path.
    """


class LegacyScipyLM(ScipyLeastSquares):
    """
    A legacy model (``f(x)`` reading ``Parameter``s) fitted by
    ``scipy.optimize.least_squares``.

    Combines the two speed-ups: no lmfit per-evaluation overhead
    (``ScipyLeastSquares``) and no ``Parameter`` machinery in the loop
    (``_plan``: direct scalar writes, dependents recomputed from
    compiled functions). When ``_plan`` says it is unsafe, or a progress
    callback is requested, ``fit`` runs the stock lmfit path unchanged
    and logs the reason. Same looser equality gate as the other scipy
    engine (different optimizer).
    """

    used_fast_path: bool = False
    dependency_compiler: Callable = staticmethod(compile_ast_values)
    on_decision: Callable[[bool], None] | None = None
    _plan_entries: list | None = None  # None -> stock path

    def fit(self, *args, **kwargs):
        free = list({p.unique_name: p for p in self._object.get_free_parameters()}.values())
        reason, plan = _plan(free, self.dependency_compiler)
        if reason is None and kwargs.get('progress_callback') is not None:
            reason = 'progress callbacks are not supported by the scipy engine'
        self.used_fast_path = reason is None
        if self.on_decision is not None:
            self.on_decision(self.used_fast_path)
        if reason is not None:
            global_object.log.getLogger('fitting.fast').info(
                f'Fast write path not used, fallback to the stock engine: {reason}.'
            )
            self._plan_entries = None
            results = LMFit.fit(self, *args, **kwargs)
        else:
            self._plan_entries, self._free = plan, free
            results = super().fit(*args, **kwargs)
        apply_exact_variances(free)
        return results

    def _generate_fit_function(self) -> Callable:
        if self._plan_entries is None:
            return LMFit._generate_fit_function(self)
        legacy, plan, scalars = (
            self._original_fit_function,
            self._plan_entries,
            [p._scalar for p in self._free],
        )

        def native(x: np.ndarray, p: np.ndarray) -> np.ndarray:
            values = p.tolist()  # p is the already clamped view of the ParameterArray
            for scalar, value in zip(scalars, values):
                scalar.value = value
            for scalar, function, slots, constants in plan:
                value = float(function(*[values[i] for i in slots], *constants))
                values.append(value)
                scalar.value = value
            return legacy(x)

        self._original_fit_function = (
            native  # the engine is rebuilt per fit, so this does not stack
        )
        return super()._generate_fit_function()


class _LegacyScipyMixin:
    """
    Selects ``LegacyScipyLM`` for lmfit (stock engine otherwise); keeps
    the decision and the scipy method used.
    """

    used_fast_path: bool | None = None
    method_used: str | None = None

    def _update_minimizer(self, minimizer_enum: Minimizers) -> None:
        if minimizer_enum.package == 'lm':
            self._minimizer = LegacyScipyLM(
                obj=self._fit_object, fit_function=self.fit_function, minimizer_enum=minimizer_enum
            )
            self._minimizer.on_decision = lambda decision: setattr(
                self, 'used_fast_path', decision
            )
            self._minimizer.on_method = lambda name: setattr(self, 'method_used', name)
        else:
            self._minimizer = factory(minimizer_enum, self._fit_object, self.fit_function)
        self._enum_current_minimizer = minimizer_enum


class LegacyScipyFitter(_LegacyScipyMixin, Fitter):
    """
    ``Fitter`` for legacy models, driven by
    ``scipy.optimize.least_squares`` where that is safe.
    """


class LegacyScipyMultiFitter(_LegacyScipyMixin, MultiFitter):
    """
    ``MultiFitter`` for legacy models, driven by
    ``scipy.optimize.least_squares`` where that is safe.
    """
