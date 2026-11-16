# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from easyscience import global_object
from easyscience._fast.fast_fitter import FastFitter
from easyscience._fast.fast_lmfit import FastLMFit
from easyscience.fitting.engine_base import PARAMETER_PREFIX
from easyscience.fitting.minimizers import FitError
from easyscience.fitting.minimizers import FitResults

BOUND_TOLERANCE = (
    1e-6  # relative to max(1, |bound|): a parameter this close to a limit counts as pinned at it
)
DEFAULT_TOLERANCE = (
    1e-4  # iminuit's own default (0.1) stops far from the minimum for the equality gate
)


class IminuitLeastSquares(FastLMFit):
    """
    Minimises the weighted sum of squares of a native model ``f(x, p)``
    with iminuit's MIGRAD (Minuit2, C++).

    Minuit works on a scalar cost, so without a gradient it
    differentiates numerically (about ``2n`` cost calls per gradient).
    Pass ``engine_kwargs={'jacobian': g}`` with ``g(x, p) -> (N, n)``
    (the model's derivatives) to give MIGRAD the exact gradient
    ``2 J^T (w^2 r)`` instead.

    ``n_evaluations`` counts cost-function calls made by MIGRAD only;
    the HESSE error step adds more (``engine_result.nfcn``).

    A parameter that ends at a bound gets no error (``None``) and one
    info line, because Minuit reports a misleading 0 there.

    Errors follow the lmfit convention so they can be compared: Minuit's
    HESSE errors (for ``errordef=1``) are scaled by
    ``sqrt(chi2 / (N - n))``.
    """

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
        Fit the native model; ``tolerance`` maps to Minuit's ``tol`` (an
        EDM criterion, not lmfit's ``ftol``), ``max_evaluations`` to
        ``ncall``.

        Parameters
        ----------
        x : np.ndarray
            Independent values.
        y : np.ndarray
            Observed values.
        weights : np.ndarray | None, default=None
            Weights of the residual ``(model - y) * weights``.
        method : str | None, default=None
            Accepted for interface compatibility.
        tolerance : float | None, default=None
            Mapped to Minuit's ``tol``.
        max_evaluations : int | None, default=None
            Mapped to ``ncall``.
        progress_callback : Callable | None, default=None
            Not supported; must be ``None``.
        minimizer_kwargs : dict | None, default=None
            Extra options for Minuit's ``migrad``.
        engine_kwargs : dict | None, default=None
            Engine options; only ``jacobian`` is supported.
        **kwargs
            Accepted for interface compatibility.

        Returns
        -------
        FitResults
            Result of the fit.

        Raises
        ------
        NotImplementedError
            If a ``progress_callback`` is given (not supported by this
            engine).
        ValueError
            If ``engine_kwargs`` contains a key other than ``jacobian``.
        FitError
            If the model or the optimizer fails; parameter values are
            restored.
        """
        from iminuit import Minuit

        if progress_callback is not None:
            raise NotImplementedError(
                'IminuitLeastSquares does not support progress callbacks. Use FastFitter.'
            )
        x, y, weights = np.asarray(x), np.asarray(y), np.asarray(weights)
        self.validate_arrays(x, y, weights)
        unknown = set(engine_kwargs or {}) - {'jacobian'}
        if unknown:
            raise ValueError(
                f'Unknown engine_kwargs for IminuitLeastSquares: {sorted(unknown)}. Only `jacobian` is supported.'
            )
        jacobian = (engine_kwargs or {}).get('jacobian')
        try:
            self._generate_fit_function()
            func = self._original_fit_function
            array, view = self._array, self._array.values
            start = view.copy()
            squared_weights = weights**2

            def cost(p: np.ndarray) -> float:
                array.set_values(p)
                return float(np.sum(((func(x, view) - y) * weights) ** 2))

            def gradient(p: np.ndarray) -> np.ndarray:
                array.set_values(p)
                derivatives = np.asarray(jacobian(view))
                if derivatives.shape != (
                    y.size,
                    start.size,
                ):  # a transposed square Jacobian would otherwise pass silently
                    raise ValueError(
                        f'`jacobian` must return shape {(y.size, start.size)}, got {derivatives.shape}.'
                    )
                return 2.0 * (derivatives.T @ (squared_weights * (func(x, view) - y)))

            minuit = Minuit(
                cost,
                start,
                grad=gradient if jacobian is not None else None,
                name=[f'p{i}' for i in range(start.size)],
            )
            minuit.errordef = Minuit.LEAST_SQUARES
            minuit.limits = list(zip(array.mins, array.maxs))
            minuit.tol = DEFAULT_TOLERANCE if tolerance is None else tolerance
            minuit.migrad(ncall=max_evaluations, **(minimizer_kwargs or {}))
            migrad_calls = int(
                minuit.nfcn
            )  # the optimiser's own cost; HESSE (errors) adds its own calls after this
            minuit.hesse()
            array.set_values(np.array(minuit.values))
            chi2 = float(minuit.fval)
            n_points = len(y)
            scale = np.sqrt(chi2 / (n_points - start.size)) if n_points > start.size else None
            # no errors when HESSE failed: the numbers would look valid and mean nothing
            errors = (
                None
                if scale is None or minuit.fmin.hesse_failed
                else np.array(minuit.errors) * scale
            )
            if errors is not None:
                # Minuit's limit transform makes the cost very steep at a limit, so a pinned parameter gets an error near 0
                # that reads as "known exactly"; the true uncertainty is unknown, so report none
                pinned = np.isclose(
                    view,
                    array.mins,
                    rtol=0,
                    atol=BOUND_TOLERANCE * np.maximum(1.0, np.abs(array.mins)),
                ) | np.isclose(
                    view,
                    array.maxs,
                    rtol=0,
                    atol=BOUND_TOLERANCE * np.maximum(1.0, np.abs(array.maxs)),
                )
                if pinned.any():
                    errors = np.where(pinned, np.nan, errors)
                    names = [name for name, flag in zip(self._cached_pars, pinned) if flag]
                    global_object.log.getLogger('fitting.fast').info(
                        f'iminuit: no error reported for parameter(s) {names}: the fit ended at a bound.'
                    )
            for i, (name, parameter) in enumerate(self._cached_pars.items()):
                parameter.value = float(view[i])
                parameter.error = (
                    None if errors is None or np.isnan(errors[i]) else float(errors[i])
                )
            y_calc = np.asarray(func(x, view))
        except Exception as e:
            self._restore_parameter_values()
            raise FitError(e) from e

        results = FitResults()
        results.success = bool(minuit.valid)
        results.p = {PARAMETER_PREFIX + str(k): float(v) for k, v in zip(self._cached_pars, view)}
        results.p0 = {
            PARAMETER_PREFIX + str(k): float(v) for k, v in zip(self._cached_pars, start)
        }
        results.x, results.y_obs, results.y_calc = x, y, y_calc
        results.y_err = 1 / weights
        results.n_evaluations = migrad_calls
        results.message = str(minuit.fmin)
        results.minimizer_engine = self.__class__
        results.engine_result = minuit
        return results


class IminuitFitter(FastFitter):
    """
    ``FastFitter`` (native ``f(x, p)``) that fits with iminuit's MIGRAD.
    """

    _engine = IminuitLeastSquares
