# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import dataclass
from typing import Any
from typing import Callable
from typing import Dict
from typing import List

import dfols
import numpy as np

from easyscience.variable import Parameter

from ..engine_base import PARAMETER_PREFIX
from .minimizer_base import MinimizerBase
from .minimizers import Minimizers
from .utils import FitError
from .utils import FitResults


@dataclass(frozen=True)
class DFOCallbackState:
    """Snapshot of a DFO objective evaluation."""

    evaluation: int
    xk: np.ndarray
    residuals: np.ndarray
    objective: float
    parameters: dict[str, float]
    best_xk: np.ndarray
    best_objective: float
    best_parameters: dict[str, float]
    improved: bool


class DFO(MinimizerBase):
    """
    This is a wrapper to Derivative Free Optimisation for Least Square:
    https://numericalalgorithmsgroup.github.io/dfols/.
    """

    package = 'dfo'

    def __init__(
        self,
        obj: object,  #: ModelBase,
        fit_function: Callable,
        minimizer_enum: Minimizers | None = None,
    ):  # todo after constraint changes, add type hint: obj: ModelBase  # noqa: E501
        """
        Initialize the fitting engine.

        Parameters
        ----------
        obj : object
            Object containing the ``Parameter`` instances to fit.
        fit_function : Callable
            Callable returning model y values for the supplied x values.
        minimizer_enum : Minimizers | None, default=None
            Selected DFO minimizer configuration. By default, None.
        """
        super().__init__(obj=obj, fit_function=fit_function, minimizer_enum=minimizer_enum)
        self._p_0 = {}

    @staticmethod
    def supported_methods() -> List[str]:
        return ['leastsq']

    @staticmethod
    def all_methods() -> List[str]:
        return ['leastsq']

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        method: str | None = None,
        tolerance: float | None = None,
        max_evaluations: int | None = None,
        progress_callback: Callable[[dict], None] | None = None,
        abort_test: Callable[[], bool] | None = None,
        callback: Callable[[DFOCallbackState], None] | None = None,
        **kwargs,
    ) -> FitResults:
        """
        Perform a fit using the DFO-ls engine.

        Parameters
        ----------
        x : np.ndarray
            Points to be calculated at.
        y : np.ndarray
            Measured points.
        weights : np.ndarray
            Weights for supplied measured points.
        method : str | None, default=None
            Method for minimization. By default, None.
        tolerance : float | None, default=None
            Requested optimizer tolerance. By default, None.
        max_evaluations : int | None, default=None
            Maximum number of evaluations. By default, None.
        progress_callback : Callable[[dict], None] | None, default=None
            Optional callback receiving normalized progress payloads.
            Its return value is ignored.
        abort_test : Callable[[], bool] | None, default=None
            Optional callback that returns ``True`` to stop the fit. It
            is polled before every objective evaluation. DFO-LS cannot
            return a partial result, so a stopped fit raises
            ``FitError('Fit aborted by user')`` with the parameters
            restored to their pre-fit values. By default, None.
        callback : Callable[[DFOCallbackState], None] | None, default=None
            Optional native DFO callback.
        **kwargs :
            Additional arguments for the fitting function.

        Returns
        -------
        FitResults
            Fit results should be 1/sigma, where sigma is the standard
            deviation of the measurement. For unweighted least squares,
            these should be 1.

        Raises
        ------
        FitError
            If the DFO fit fails or is stopped by ``abort_test``.
        """
        x, y, weights = np.asarray(x), np.asarray(y), np.asarray(weights)

        self.validate_arrays(x, y, weights)

        # Bridge progress_callback into the DFO callback mechanism
        if progress_callback is not None and callback is None:
            callback = self._make_progress_adapter(progress_callback)

        model_function = self._make_model(callback=callback, abort_test=abort_test)
        model = model_function(x, y, weights)
        self._cached_model = model
        self._cached_model.x = x
        self._cached_model.y = y

        self._p_0 = {f'p{key}': self._cached_pars[key].value for key in self._cached_pars.keys()}

        kwargs = self._prepare_kwargs(tolerance, max_evaluations, **kwargs)

        try:
            model_results = self._dfo_fit(self._cached_pars, model, **kwargs)
            self._set_parameter_fit_result(model_results)
            results = self._gen_fit_results(model_results, weights)
        except FitError:
            self._restore_parameter_values()
            raise
        except Exception as e:
            self._restore_parameter_values()
            raise FitError(e)
        return results

    def _make_model(
        self,
        callback: Callable[[DFOCallbackState], None] | None = None,
        abort_test: Callable[[], bool] | None = None,
    ) -> Callable:
        """
        Generate a model from the supplied ``fit_function`` and
        parameters in the base object. Note that this makes a callable
        as it needs to be initialized with *x*, *y*, *weights*

        Parameters
        ----------
        callback : Callable[[DFOCallbackState], None] | None, default=None
            Optional callback invoked on each objective evaluation.
        abort_test : Callable[[], bool] | None, default=None
            Optional callback polled before each objective evaluation;
            when it returns ``True`` the objective raises ``FitError``,
            which DFO-LS lets propagate out of ``dfols.solve``.

        Returns
        -------
        Callable
            Callable model which returns residuals.
        """
        fit_func = self._generate_fit_function()

        def _outer(obj: DFO):

            def _make_func(x, y, weights):
                dfo_pars = {
                    PARAMETER_PREFIX + str(name): par.value
                    for name, par in obj._cached_pars.items()
                }

                def _residuals(pars_values: List[float]) -> np.ndarray:
                    if abort_test is not None and abort_test():
                        raise FitError('Fit aborted by user')
                    for idx, par_name in enumerate(dfo_pars.keys()):
                        dfo_pars[par_name] = pars_values[idx]
                    return (y - fit_func(x, **dfo_pars)) * weights

                return obj._wrap_model_with_callback(
                    _residuals,
                    list(dfo_pars.keys()),
                    callback,
                )

            return _make_func

        return _outer(self)

    @staticmethod
    def _wrap_model_with_callback(
        model: Callable,
        parameter_names: list[str],
        callback: Callable[[DFOCallbackState], None] | None,
    ) -> Callable:
        if callback is None:
            return model

        evaluation = 0
        best_objective = np.inf
        best_xk = np.array([], dtype=float)
        best_parameters: dict[str, float] = {}

        def wrapped_model(pars_values: List[float]) -> np.ndarray:
            nonlocal evaluation, best_objective, best_xk, best_parameters

            residuals = np.asarray(model(pars_values), dtype=float)
            xk = np.asarray(pars_values, dtype=float).copy()
            parameters = {name: value for name, value in zip(parameter_names, xk)}
            objective = float(np.dot(residuals.ravel(), residuals.ravel()))

            evaluation += 1
            improved = objective < best_objective
            if improved:
                best_objective = objective
                best_xk = xk.copy()
                best_parameters = parameters.copy()

            callback(
                DFOCallbackState(
                    evaluation=evaluation,
                    xk=xk,
                    residuals=residuals.copy(),
                    objective=objective,
                    parameters=parameters,
                    best_xk=best_xk.copy(),
                    best_objective=best_objective,
                    best_parameters=best_parameters.copy(),
                    improved=improved,
                )
            )

            return residuals

        return wrapped_model

    @staticmethod
    def _make_progress_adapter(
        progress_callback: Callable[[dict], None],
    ) -> Callable[['DFOCallbackState'], None]:
        """
        Create a DFO callback that translates DFOCallbackState into the
        standard progress_callback dict format used by the GUI.

        Parameters
        ----------
        progress_callback : Callable[[dict], None]
            Standard progress callback (dict -> None).

        Returns
        -------
        Callable[['DFOCallbackState'], None]
            DFO-compatible callback.
        """

        def adapter(state: 'DFOCallbackState') -> None:
            chi2 = state.best_objective
            dof = max(np.asarray(state.residuals).size - len(state.best_parameters), 1)
            reduced_chi2 = chi2 / dof if dof > 0 else chi2
            param_snapshot = {
                name[len(PARAMETER_PREFIX) :]: float(val)
                for name, val in state.best_parameters.items()
            }
            payload = {
                'iteration': state.evaluation,
                'chi2': chi2,
                'reduced_chi2': reduced_chi2,
                'parameter_values': param_snapshot,
                'refresh_plots': False,
                'finished': False,
            }
            progress_callback(payload)

        return adapter

    def _set_parameter_fit_result(self, fit_result: Any, ci: float = 0.95) -> None:
        """
        Update parameters to their final values and assign a std error
        to them.

        Parameters
        ----------
        fit_result : Any
            Fit object which contains info on the fit.
        ci : float, default=0.95
            Confidence interval for calculating errors. Default 95%. By
            default, 0.95.
        """
        pars = self._cached_pars

        error_matrix = self._error_from_jacobian(fit_result.jacobian, fit_result.resid, ci)
        for idx, par in enumerate(pars.values()):
            par.value = fit_result.x[idx]
            par.error = error_matrix[idx, idx]

    def _gen_fit_results(self, fit_results: Any, weights: np.ndarray, **kwargs: Any) -> FitResults:
        """
        Convert fit results into the unified ``FitResults`` format.

        Parameters
        ----------
        fit_results : Any
            Fit object which contains info on the fit.
        weights : np.ndarray
            Weights used during fitting.
        **kwargs : Any
            Additional result attributes to copy onto ``FitResults``.

        Returns
        -------
        FitResults
            Fit results container.
        """

        results = FitResults()
        from easyscience import global_object

        for name, value in kwargs.items():
            if getattr(results, name, False):
                setattr(results, name, value)
        # DFO-LS stores fixed exit-code constants on each result object;
        # EXIT_SUCCESS is 0 and EXIT_MAXFUN_WARNING keeps a different flag value.
        results.success = fit_results.flag == fit_results.EXIT_SUCCESS
        if fit_results.flag == fit_results.EXIT_MAXFUN_WARNING:
            global_object.log.getLogger('fitting.dfo').warning(str(fit_results.msg))

        pars = {}
        for p_name, par in self._cached_pars.items():
            pars[f'p{p_name}'] = par.value
        results.p = pars

        results.p0 = self._p_0
        results.x = self._cached_model.x
        results.y_obs = self._cached_model.y
        results.y_calc = self.evaluate(results.x, parameters=results.p)
        # `weights` here are 1/sigma (residuals are multiplied by them in `_make_model`).
        # `FitResults.chi2` divides residuals by `y_err`, so `y_err` must be sigma, not the weight.
        results.y_err = 1 / np.asarray(weights)
        results.n_evaluations = int(fit_results.nf)
        results.iterations = self._extract_iterations(fit_results)
        results.message = str(fit_results.msg)
        if not results.success:
            warning_message = results.message or 'DFO fit did not succeed.'
            global_object.log.getLogger('fitting.dfo').warning(warning_message)
        # results.residual = results.y_obs - results.y_calc
        # results.goodness_of_fit = fit_results.f

        results.minimizer_engine = self.__class__
        results.fit_args = None
        results.engine_result = fit_results
        # results.check_sanity()

        return results

    @staticmethod
    def _extract_iterations(fit_results) -> int | None:
        diagnostic_info = getattr(fit_results, 'diagnostic_info', None)
        if diagnostic_info is None:
            return None

        if isinstance(diagnostic_info, dict):
            values = diagnostic_info.get('iters_total')
            if values is None or len(values) == 0:
                return None
            return int(values[-1])

        columns = getattr(diagnostic_info, 'columns', ())
        if 'iters_total' not in columns:
            return None

        series = diagnostic_info['iters_total'].dropna()
        if series.empty:
            return None
        return int(series.iloc[-1])

    @staticmethod
    def _dfo_fit(
        pars: Dict[str, Parameter],
        model: Callable,
        **kwargs: Any,
    ) -> Any:
        """
        Method to convert EasyScience styling to DFO-LS styling (yes,
        again)

        Parameters
        ----------
        pars : Dict[str, Parameter]
            Parameters to optimize.
        model : Callable
            Model which accepts f(x[0]).
        **kwargs : Any
            Any additional arguments for dfols.solver.

        Returns
        -------
        Any
            DFO-LS fit results container.

        Raises
        ------
        FitError
            If DFO-LS reports a failure.
        """

        pars_values = np.array([par.value for par in pars.values()])

        bounds = (
            np.array([par.min for par in pars.values()]),
            np.array([par.max for par in pars.values()]),
        )
        # https://numericalalgorithmsgroup.github.io/dfols/build/html/userguide.html
        if not np.isinf(bounds).any():
            # It is only possible to scale (normalize) variables if they are bound (different from inf)
            kwargs['scaling_within_bounds'] = True

        results = dfols.solve(model, pars_values, bounds=bounds, **kwargs)

        # DFO-LS uses EXIT_MAXFUN_WARNING when it stops on the evaluation budget;
        # we still return the partial fit result and let the unified result mark it as non-success.
        if results.flag in {results.EXIT_SUCCESS, results.EXIT_MAXFUN_WARNING}:
            return results

        raise FitError(f'Fit failed with message: {results.msg}')

    @staticmethod
    def _prepare_kwargs(
        tolerance: float | None = None,
        max_evaluations: int | None = None,
        **kwargs,
    ) -> dict[str:str]:
        if max_evaluations is not None:
            kwargs['maxfun'] = max_evaluations  # max number of function evaluations
        if tolerance is not None:
            if 0.1 < tolerance:  # dfo module throws errer if larger value
                raise ValueError('Tolerance must be equal or smaller than 0.1')
            kwargs['rhoend'] = tolerance  # size of the trust region
        user_params = dict(kwargs.get('user_params') or {})
        user_params['logging.save_diagnostic_info'] = True
        kwargs['user_params'] = user_params
        return kwargs
