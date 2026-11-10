# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""
Native-model fitting that calls ``scipy.optimize.least_squares``
directly instead of going through lmfit.

Motivation (``benchmarks/RESULTS.md``): at equal ``chi2`` the scipy call
was 4x (100 parameters) to 8x (1000) faster than lmfit; lmfit's own
per-evaluation machinery, not the model or the parameter writes,
dominates a fit. Note that ``method='lm'`` is MINPACK (Fortran), not
C++.

What is reproduced from lmfit: the residual
``(model - data) * weights``, the covariance ``inv(J^T J)`` scaled by
the reduced chi-square (lmfit's ``scale_covar=True``),
``stderr = sqrt(diag(cov))``, and the write-back of value and error to
the ``Parameter`` objects. What is not: lmfit's bound transformation
(bounds are handled by trying ``lm`` first and falling back to ``trf``,
see ``ScipyLeastSquares``, so the path and the evaluation count differ),
progress callbacks (refused), and errors for parameters sitting on a
bound (computed from the Jacobian anyway; not validated against lmfit).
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
    measured). With finite bounds, ``lm`` is tried first on the clamped
    objective and accepted only if the solution lies strictly inside the
    bounds (then it is also a stationary point of the bounded problem);
    otherwise, or with fewer points than parameters, ``trf`` with bounds
    runs from the start values. Shortcut: for a problem with several
    minima the ``lm`` path can end in a different one than lmfit's
    bound-transformed path; the A/B equality gate is what checks this
    per workload.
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
            Weights of the residual ``(model - y) * weights``; ones if ``None``.
        method : str | None, default=None
            ``'leastsq'`` or ``'least_squares'``; anything else is refused.
        tolerance : float | None, default=None
            Mapped to ``ftol``.
        max_evaluations : int | None, default=None
            Mapped to ``max_nfev``.
        progress_callback : Callable | None, default=None
            Not supported; must be ``None``.
        minimizer_kwargs : dict | None, default=None
            Extra options for ``scipy.optimize.least_squares``.
        engine_kwargs : dict | None, default=None
            Engine options; ``jacobian_blocks=(uses, sizes)`` selects the grouped Jacobian (used on the ``lm`` branch and, with bounds, on ``trf``).
        **kwargs
            Must be empty; unknown keywords are refused.

        Returns
        -------
        FitResults
            Result of the fit (``n_evaluations`` counts the solver's residual calls of the last run, not the model calls inside the Jacobian).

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
            If ``jacobian_blocks`` does not match the parameters or the data (reported as ``FitError``).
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
            bounded = np.isfinite(array.mins).any() or np.isfinite(array.maxs).any()
            options = dict(minimizer_kwargs or {})
            if tolerance is not None:
                if options.get('ftol', tolerance) != tolerance:
                    raise ValueError(
                        f"tolerance={tolerance} and minimizer_kwargs['ftol']={options['ftol']} disagree; give one."
                    )
                options['ftol'] = tolerance
            if max_evaluations is not None:
                options['max_nfev'] = max_evaluations

            def residual(p: np.ndarray) -> np.ndarray:
                array.set_values(p)
                return (func(x, view) - y) * weights

            extra = dict(engine_kwargs or {})
            blocks = extra.pop(
                'jacobian_blocks', None
            )  # (uses, sizes): see grouped_jacobian.make_jacobian; used on the lm branch only
            lm_options = {}
            if blocks is not None:
                uses, sizes = np.asarray(blocks[0], dtype=bool), list(blocks[1])
                if uses.shape[1] != start.size:
                    raise ValueError(
                        f'jacobian_blocks: {uses.shape[1]} columns but {start.size} free parameters.'
                    )
                if sum(sizes) != len(y):
                    raise ValueError(
                        f'jacobian_blocks: sizes add up to {sum(sizes)} rows but there are {len(y)} points.'
                    )
                check_pattern(
                    residual, start, uses, sizes, bounds=(array.mins, array.maxs)
                )  # a wrong pattern would give a wrong fit that reports success
                jacobian = make_jacobian(residual, uses, sizes)
                lm_options = {'jac': jacobian}
                trf_jacobian = make_jacobian(
                    residual, uses, sizes, bounds=(array.mins, array.maxs)
                )
            method_used, result = 'lm', None
            if (
                len(y) >= start.size and options.get('loss', 'linear') == 'linear'
            ):  # lm supports only the linear loss
                lm_residual = (
                    jacobian.residual if blocks is not None else residual
                )  # its evaluations feed the Jacobian's cache
                result = least_squares(
                    lm_residual, start, method='lm', **options, **lm_options, **extra
                )
                inside = np.all(result.x > array.mins) and np.all(result.x < array.maxs)
                if bounded and not inside:
                    result = None
            if result is None:
                method_used = 'trf'
                trf_options = {} if blocks is None else {'jac': trf_jacobian}
                trf_residual = residual if blocks is None else trf_jacobian.residual
                result = least_squares(
                    trf_residual,
                    start,
                    bounds=(array.mins, array.maxs),
                    method='trf',
                    **options,
                    **trf_options,
                    **extra,
                )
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
            # least_squares returns the Jacobian Fortran-ordered; J.T @ J is ~100x slower on it (39 ms vs 0.3 ms at 2000x100)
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
