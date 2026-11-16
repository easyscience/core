# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence

import numpy as np

from easyscience._fast.parameter_array import ParameterArray
from easyscience.fitting.engine_base import PARAMETER_PREFIX
from easyscience.fitting.minimizers import Minimizers
from easyscience.fitting.minimizers.minimizer_lmfit import LMFit
from easyscience.variable import Parameter


class FastLMFit(LMFit):
    """
    lmfit engine for *native* models ``f(x, p)`` that take the free
    parameters as one flat vector.

    Differs from ``LMFit`` only in the wrapped fit function: during the
    loop no ``Parameter`` is read or written (so no observers fire); the
    vector goes into a private ``ParameterArray`` and the model sees a
    view of it. ``Parameter`` values and errors are written back once,
    after convergence, by the inherited ``_set_parameter_fit_result``.
    Because the ``Parameter`` objects are untouched until then, a failed
    fit leaves them as they were.

    The model must not keep or modify ``p``: it is a view of the array
    that is reused every call.
    """

    def __init__(
        self,
        obj: object,
        fit_function: Callable,
        minimizer_enum: Minimizers | None = None,
        parameters: Sequence[Parameter] | None = None,
    ):
        """
        Parameters
        ----------
        obj : object
            Object holding the ``Parameter`` instances.
        fit_function : Callable
            Native model ``f(x, p)``.
        minimizer_enum : Minimizers | None, default=None
            lmfit method; the default of ``LMFit`` if ``None``.
        parameters : Sequence[Parameter] | None, default=None
            Order of ``p``; must be exactly the free parameters.
            ``get_free_parameters()`` order if ``None``.
        """
        super().__init__(obj=obj, fit_function=fit_function, minimizer_enum=minimizer_enum)
        self._parameter_order = None if parameters is None else list(parameters)

    def _generate_fit_function(self) -> Callable:
        """
        Snapshot the free ``Parameter`` objects into a
        ``ParameterArray`` and wrap the native model.


        Raises
        ------
        ValueError
            If ``parameters`` is not exactly the free parameters of the
            fit object.

        Returns
        -------
        Callable
            Function with the lmfit signature
            ``(x, p<name>=value, ...)`` returning the model values.
        """
        func = self._original_fit_function
        self._cached_pars = {}
        self._cached_pars_vals = {}
        free = list(self._object.get_free_parameters())
        if self._parameter_order is not None:
            # set comparison: a parameter shared by several fit objects is listed once per object
            if {q.unique_name for q in self._parameter_order} != {
                q.unique_name for q in free
            } or len(self._parameter_order) != len({q.unique_name for q in self._parameter_order}):
                raise ValueError(
                    '`parameters` must be exactly the free parameters of the fit object.'
                )
            free = self._parameter_order
        for parameter in free:
            key = parameter.unique_name
            self._cached_pars[key] = parameter
            self._cached_pars_vals[key] = (parameter.value, parameter.error)

        parameters = list(self._cached_pars.values())
        array = ParameterArray(
            np.array([p.value for p in parameters], dtype=np.float64),
            min=np.array([p.min for p in parameters], dtype=np.float64),
            max=np.array([p.max for p in parameters], dtype=np.float64),
            names=list(self._cached_pars),
        )
        argument_names = [PARAMETER_PREFIX + str(key) for key in self._cached_pars]
        view = array.values
        view.flags.writeable = False  # a model that writes to p would silently change what lmfit believes it evaluated
        n = len(argument_names)
        self._array = array  # kept for engines that drive the vector directly (scipy_engine)

        def _fit_function(x: np.ndarray, **kwargs) -> np.ndarray:
            array.set_values(np.fromiter((kwargs[name] for name in argument_names), float, n))
            return func(x, view)

        _fit_function.__signature__ = self._create_signature(self._cached_pars)
        return _fit_function
