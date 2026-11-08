# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""
Native-model fitting that calls ``scipy.optimize.least_squares`` directly instead of going through lmfit.

Motivation (``benchmarks/RESULTS.md``): at equal ``chi2`` the scipy call was 4x (100 parameters) to 8x (1000) faster than
lmfit; lmfit's own per-evaluation machinery, not the model or the parameter writes, dominates a fit. Note that
``method='lm'`` is MINPACK (Fortran), not C++.

What is reproduced from lmfit: the residual ``(model - data) * weights``, the covariance ``inv(J^T J)`` scaled by the
reduced chi-square (lmfit's ``scale_covar=True``), ``stderr = sqrt(diag(cov))``, and the write-back of value and error to
the ``Parameter`` objects. What is not: lmfit's bound transformation (bounded problems use ``trf``, which handles bounds
natively, so the path and the evaluation count differ), progress callbacks (refused), and errors for parameters sitting
on a bound (computed from the Jacobian anyway; not validated against lmfit).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from easyscience._fast.fast_fitter import FastFitter
from easyscience._fast.fast_fitter import FastMultiFitter
from easyscience._fast.fast_lmfit import FastLMFit
from easyscience.fitting.engine_base import PARAMETER_PREFIX
from easyscience.fitting.minimizers import FitError
from easyscience.fitting.minimizers import FitResults


class ScipyLeastSquares(FastLMFit):
    """Drives ``least_squares`` on the flat parameter vector of ``FastLMFit``'s ``ParameterArray``."""

    def fit(
        self,
        x,
        y,
        weights=None,
        method=None,
        tolerance=None,
        max_evaluations=None,
        progress_callback=None,
        minimizer_kwargs=None,
        engine_kwargs=None,
        **kwargs,
    ) -> FitResults:
        """
        Fit the native model; ``tolerance`` maps to ``ftol``, ``max_evaluations`` to ``max_nfev``.

        Raises
        ------
        NotImplementedError
            If a ``progress_callback`` is given (not supported by this engine).
        FitError
            If the model or the optimizer fails; parameter values are restored.
        """
        if progress_callback is not None:
            raise NotImplementedError('ScipyLeastSquares does not support progress callbacks. Use FastFitter.')
        x, y, weights = np.asarray(x), np.asarray(y), np.asarray(weights)
        self.validate_arrays(x, y, weights)
        try:
            self._generate_fit_function()  # snapshots the free parameters into self._array
            func = self._original_fit_function
            array, view = self._array, self._array.values
            start = view.copy()
            bounded = np.isfinite(array.mins).any() or np.isfinite(array.maxs).any()
            options = dict(minimizer_kwargs or {})
            if tolerance is not None:
                options['ftol'] = tolerance
            if max_evaluations is not None:
                options['max_nfev'] = max_evaluations

            def residual(p: np.ndarray) -> np.ndarray:
                array.set_values(p)
                return (func(x, view) - y) * weights

            if bounded:
                result = least_squares(
                    residual, start, bounds=(array.mins, array.maxs), method='trf', **options, **(engine_kwargs or {})
                )
            else:
                result = least_squares(residual, start, method='lm', **options, **(engine_kwargs or {}))
            array.set_values(result.x)
            errors = self._standard_errors(result, len(y))
            for i, (name, parameter) in enumerate(self._cached_pars.items()):
                parameter.value = float(view[i])
                parameter.error = None if errors is None else float(errors[i])
            y_calc = np.asarray(func(x, view))
        except Exception as e:
            self._restore_parameter_values()
            raise FitError(e) from e

        results = FitResults()
        results.success = bool(result.success)
        results.p = {PARAMETER_PREFIX + str(k): float(v) for k, v in zip(self._cached_pars, view)}
        results.p0 = {PARAMETER_PREFIX + str(k): float(v) for k, v in zip(self._cached_pars, start)}
        results.x, results.y_obs, results.y_calc = x, y, y_calc
        results.y_err = 1 / weights
        results.n_evaluations = int(result.nfev)
        results.message = str(result.message)
        results.minimizer_engine = self.__class__
        results.engine_result = result
        return results

    @staticmethod
    def _standard_errors(result, n_points: int) -> np.ndarray | None:
        """``sqrt(diag(inv(J^T J) * chi2 / (N - n)))`` as lmfit does; ``None`` if it cannot be formed."""
        n = result.x.size
        if n_points <= n:
            return None
        try:
            covariance = np.linalg.inv(result.jac.T @ result.jac) * (np.sum(result.fun**2) / (n_points - n))
        except np.linalg.LinAlgError:
            return None
        diagonal = np.diag(covariance)
        return np.sqrt(diagonal) if np.all(diagonal >= 0) else None


class ScipyFitter(FastFitter):
    """``FastFitter`` (native ``f(x, p)``) that uses ``ScipyLeastSquares`` as the engine."""

    _engine = ScipyLeastSquares


class ScipyMultiFitter(FastMultiFitter):
    """``FastMultiFitter`` that uses ``ScipyLeastSquares`` as the engine."""

    _engine = ScipyLeastSquares
