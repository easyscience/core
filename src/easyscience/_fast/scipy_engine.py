# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""
Native-model fitting that calls ``scipy.optimize.least_squares``
directly instead of going through lmfit, which avoids lmfit's
per-evaluation overhead.

Reproduced from lmfit: the residual ``(model - data) * weights``, the
covariance ``inv(J^T J)`` scaled by the reduced chi-square, standard
errors as the square root of its diagonal, and the write-back of values
and errors to the ``Parameter`` objects. Different from lmfit: bounds
are handled by trying ``lm`` first and falling back to ``trf`` (see
``ScipyLeastSquares``) instead of by lmfit's bound transformation, so
the path and the number of evaluations differ; progress callbacks are
refused; errors of parameters sitting on a bound are computed from the
Jacobian as for any other parameter and are not guaranteed to match
lmfit.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import least_squares

from easyscience._fast.fast_fitter import FastFitter
from easyscience._fast.fast_fitter import FastMultiFitter
from easyscience._fast.fast_lmfit import FastLMFit
from easyscience._fast.grouped_jacobian import check_pattern
from easyscience._fast.grouped_jacobian import make_jacobian
from easyscience.fitting.engine_base import PARAMETER_PREFIX
from easyscience.fitting.minimizers import FitError
from easyscience.fitting.minimizers import FitResults


class ScipyLeastSquares(FastLMFit):
    """
    Drives ``least_squares`` on the flat parameter vector of
    ``FastLMFit``'s ``ParameterArray``.

    Method choice: without finite bounds, ``lm`` (MINPACK, the fastest
    option). With finite bounds, ``lm`` is tried first on the clamped
    objective and accepted only if the solution lies strictly inside the
    bounds (then it is also a stationary point of the bounded problem);
    otherwise, or with fewer points than parameters, ``trf`` with bounds
    runs from the start values. For a problem with several minima the
    ``lm`` path can end in a different one than lmfit's
    bound-transformed path.
    """

    on_method = (
        None  # Callable[[str], None]; lets the fitter keep the choice after the engine is rebuilt
    )

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray | None = None,
        method: str | None = None,
        tolerance: float | None = None,
        max_evaluations: int | None = None,
        progress_callback: Callable | None = None,
        minimizer_kwargs: dict | None = None,
        engine_kwargs: dict | None = None,
        **kwargs,
    ) -> FitResults:
        """
        Fit the native model; ``tolerance`` maps to ``ftol``,
        ``max_evaluations`` to ``max_nfev``.


        Parameters
        ----------
        x : np.ndarray
            Independent values.
        y : np.ndarray
            Observed values.
        weights : np.ndarray | None, default=None
            Weights of the residual ``(model - y) * weights``; ones if
            ``None``.
        method : str | None, default=None
            ``'leastsq'`` or ``'least_squares'``; anything else is
            refused.
        tolerance : float | None, default=None
            Mapped to ``ftol``.
        max_evaluations : int | None, default=None
            Mapped to ``max_nfev``.
        progress_callback : Callable | None, default=None
            Not supported; must be ``None``.
        minimizer_kwargs : dict | None, default=None
            Extra options for ``scipy.optimize.least_squares``.
        engine_kwargs : dict | None, default=None
            Engine options; ``jacobian_blocks=(uses, sizes)`` selects
            the grouped Jacobian (used on the ``lm`` branch and, with
            bounds, on ``trf``).
        **kwargs
            Must be empty; unknown keywords are refused.

        Returns
        -------
        FitResults
            Result of the fit (``n_evaluations`` counts the solver's
            residual calls of the last run, not the model calls inside
            the Jacobian).

        Raises
        ------
        NotImplementedError
            If a ``progress_callback`` is given, or the minimizer method
            is not ``leastsq``/``least_squares`` (this engine only does
            least squares; a gradient-free method would otherwise be
            ignored silently).
        TypeError
            If an unknown keyword argument is given (it would otherwise
            be swallowed).
        ValueError
            If ``jacobian_blocks`` does not match the parameters or the
            data (reported as ``FitError``).
        FitError
            If the model or the optimizer fails; parameter values are
            restored.
        """
        if progress_callback is not None:
            raise NotImplementedError(
                'ScipyLeastSquares does not support progress callbacks. Use FastFitter.'
            )
        effective_method = method if method is not None else self._method
        if effective_method not in (None, 'leastsq', 'least_squares'):
            raise NotImplementedError(
                f'ScipyLeastSquares only does least squares, not {effective_method!r}. Use FastFitter.'
            )
        if kwargs:
            raise TypeError(f'unexpected keyword argument(s): {sorted(kwargs)}')
        if self.on_method is not None:
            self.on_method(None)  # a failed fit must not leave the previous choice behind
        x, y = np.asarray(x), np.asarray(y)
        weights = np.ones_like(y, dtype=float) if weights is None else np.asarray(weights)
        self.validate_arrays(x, y, weights)
        try:
            self._generate_fit_function()  # snapshots the free parameters into self._array
            func = self._original_fit_function
            array, view = self._array, self._array.values
            start = view.copy()
            options = self._solver_options(tolerance, max_evaluations, minimizer_kwargs)

            def residual(p: np.ndarray) -> np.ndarray:
                array.set_values(p)
                return (func(x, view) - y) * weights

            extra = dict(engine_kwargs or {})
            blocks = extra.pop('jacobian_blocks', None)
            jacobians = (
                None
                if blocks is None
                else self._grouped_jacobians(blocks, residual, start, len(y))
            )
            method_used, result = self._solve(residual, start, len(y), options, extra, jacobians)
            if not (np.isfinite(result.x).all() and np.isfinite(result.fun).all()):
                raise ValueError(
                    'the fit ended at a non-finite point (the model returned NaN or inf)'
                )
            array.set_values(result.x)
            errors = self._standard_errors(result, len(y))
            for i, (name, parameter) in enumerate(self._cached_pars.items()):
                parameter.value = float(view[i])
                parameter.error = None if errors is None else float(errors[i])
            y_calc = np.asarray(func(x, view))
            if not np.isfinite(y_calc).all():
                raise ValueError('the model returned NaN or inf at the solution')
            if self.on_method is not None:
                self.on_method(method_used)
        except Exception as e:
            self._restore_parameter_values()
            raise FitError(e) from e

        results = FitResults()
        results.success = bool(result.success)
        results.p = {PARAMETER_PREFIX + str(k): float(v) for k, v in zip(self._cached_pars, view)}
        results.p0 = {
            PARAMETER_PREFIX + str(k): float(v) for k, v in zip(self._cached_pars, start)
        }
        results.x, results.y_obs, results.y_calc = x, y, y_calc
        results.y_err = 1 / weights
        results.n_evaluations = int(result.nfev)
        results.message = str(result.message)
        results.minimizer_engine = self.__class__
        results.engine_result = result
        return results

    @staticmethod
    def _solver_options(
        tolerance: float | None, max_evaluations: int | None, minimizer_kwargs: dict | None
    ) -> dict:
        """
        Options for ``scipy.optimize.least_squares`` from the named
        arguments and ``minimizer_kwargs``.

        Parameters
        ----------
        tolerance : float | None
            Mapped to ``ftol``.
        max_evaluations : int | None
            Mapped to ``max_nfev``.
        minimizer_kwargs : dict | None
            Extra options, copied.

        Returns
        -------
        dict
            The options.

        Raises
        ------
        ValueError
            If ``tolerance`` and ``minimizer_kwargs['ftol']`` disagree.
        """
        options = dict(minimizer_kwargs or {})
        if tolerance is not None:
            if options.get('ftol', tolerance) != tolerance:
                raise ValueError(
                    f"tolerance={tolerance} and minimizer_kwargs['ftol']={options['ftol']} disagree; give one."
                )
            options['ftol'] = tolerance
        if max_evaluations is not None:
            options['max_nfev'] = max_evaluations
        return options

    def _grouped_jacobians(
        self, blocks: tuple, residual: Callable, start: np.ndarray, n_points: int
    ) -> tuple:
        """
        Validate ``jacobian_blocks`` and build the grouped Jacobians for
        the ``lm`` and the bounded ``trf`` runs.

        Parameters
        ----------
        blocks : tuple
            ``(uses, sizes)``, see ``grouped_jacobian.make_jacobian``.
        residual : Callable
            The residual function of the fit.
        start : np.ndarray
            Start values of the free parameters.
        n_points : int
            Number of data points.

        Returns
        -------
        tuple
            ``(lm_jacobian, trf_jacobian)``.

        Raises
        ------
        ValueError
            If the blocks do not match the parameters or the data, or
            the declared pattern misses a dependence (from
            ``check_pattern``).
        """
        array = self._array
        uses, sizes = np.asarray(blocks[0], dtype=bool), list(blocks[1])
        if uses.shape[1] != start.size:
            raise ValueError(
                f'jacobian_blocks: {uses.shape[1]} columns but {start.size} free parameters.'
            )
        if sum(sizes) != n_points:
            raise ValueError(
                f'jacobian_blocks: sizes add up to {sum(sizes)} rows but there are {n_points} points.'
            )
        # a wrong pattern would give a wrong fit that reports success
        check_pattern(residual, start, uses, sizes, bounds=(array.mins, array.maxs))
        return (
            make_jacobian(residual, uses, sizes),
            make_jacobian(residual, uses, sizes, bounds=(array.mins, array.maxs)),
        )

    def _solve(
        self,
        residual: Callable,
        start: np.ndarray,
        n_points: int,
        options: dict,
        extra: dict,
        jacobians: tuple | None,
    ) -> tuple:
        """
        Run ``lm`` where it applies, else ``trf`` with the bounds.

        Parameters
        ----------
        residual : Callable
            The residual function of the fit.
        start : np.ndarray
            Start values of the free parameters.
        n_points : int
            Number of data points.
        options : dict
            Options for ``least_squares``.
        extra : dict
            Further keyword arguments for ``least_squares``.
        jacobians : tuple | None
            ``(lm_jacobian, trf_jacobian)`` or ``None`` for finite
            differences.

        Returns
        -------
        tuple
            ``(method_used, result)``.
        """
        array = self._array
        bounded = np.isfinite(array.mins).any() or np.isfinite(array.maxs).any()
        # lm needs at least as many points as parameters and supports only the linear loss
        if n_points >= start.size and options.get('loss', 'linear') == 'linear':
            lm_options = {} if jacobians is None else {'jac': jacobians[0]}
            lm_residual = (
                residual if jacobians is None else jacobians[0].residual
            )  # feeds the Jacobian's cache
            result = least_squares(
                lm_residual, start, method='lm', **options, **lm_options, **extra
            )
            inside = np.all(result.x > array.mins) and np.all(result.x < array.maxs)
            if not bounded or inside:
                return 'lm', result
        trf_options = {} if jacobians is None else {'jac': jacobians[1]}
        trf_residual = residual if jacobians is None else jacobians[1].residual
        result = least_squares(
            trf_residual,
            start,
            bounds=(array.mins, array.maxs),
            method='trf',
            **options,
            **trf_options,
            **extra,
        )
        return 'trf', result

    @staticmethod
    def _standard_errors(result, n_points: int) -> np.ndarray | None:
        """
        ``sqrt(diag(inv(J^T J) * chi2 / max(1, N - n)))`` as lmfit does
        (``redchi = chisqr / max(1, nfree)``); ``None`` if it cannot be
        formed.
        """
        n = result.x.size
        if n_points < n:
            return None
        try:
            # least_squares returns the Jacobian Fortran-ordered; J.T @ J is far slower on that layout than on a contiguous copy
            jacobian = np.ascontiguousarray(result.jac)
            covariance = np.linalg.inv(jacobian.T @ jacobian) * (
                np.sum(result.fun**2) / max(1, n_points - n)
            )
        except np.linalg.LinAlgError:
            return None
        diagonal = np.diag(covariance)
        return np.sqrt(diagonal) if np.all(diagonal >= 0) else None


class _ScipyMixin:
    """
    Uses ``ScipyLeastSquares`` and keeps the method it chose
    (``method_used``) after the engine is rebuilt.
    """

    _engine = ScipyLeastSquares
    method_used: str | None = None

    def _update_minimizer(self, minimizer_enum) -> None:
        super()._update_minimizer(minimizer_enum)
        self._minimizer.on_method = self._record_method

    def _record_method(self, name: str) -> None:
        self.method_used = name


class ScipyFitter(_ScipyMixin, FastFitter):
    """
    ``FastFitter`` (native ``f(x, p)``) that fits with
    ``scipy.optimize.least_squares``.
    """


class ScipyMultiFitter(_ScipyMixin, FastMultiFitter):
    """
    ``FastMultiFitter`` that fits with ``scipy.optimize.least_squares``.
    """
