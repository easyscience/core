# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence

import numpy as np

from easyscience._fast.fast_lmfit import FastLMFit
from easyscience.fitting.fitter import Fitter
from easyscience.fitting.minimizers import Minimizers
from easyscience.fitting.multi_fitter import MultiFitter
from easyscience.variable import Parameter


class _FastEngineMixin:
    """
    Selects ``FastLMFit`` and remembers the optional explicit parameter
    order.
    """

    _parameter_order: list[Parameter] | None = None
    _engine = FastLMFit

    def _update_minimizer(self, minimizer_enum: Minimizers) -> None:
        if minimizer_enum.package != 'lm':
            raise NotImplementedError(
                f'The fast path supports lmfit only, not {minimizer_enum.name}. Use Fitter.'
            )
        self._minimizer = self._engine(
            obj=self._fit_object,
            fit_function=self.fit_function,
            minimizer_enum=minimizer_enum,
            parameters=self._parameter_order,
        )
        self._enum_current_minimizer = minimizer_enum


class FastFitter(_FastEngineMixin, Fitter):
    """
    ``Fitter`` for native models ``fit_function(x, p)``, where ``p`` is
    the vector of the free parameters. Only lmfit is supported; any
    other minimizer raises ``NotImplementedError`` instead of silently
    using a different calling convention.

    ``parameters`` is required and defines the layout of ``p``. There is
    no default: the order of ``fit_object.get_free_parameters()`` is
    name-sorted, not the order of declaration, so a model written in
    declaration order would silently get its parameters swapped.
    """

    def __init__(
        self, fit_object: object, fit_function: Callable, *, parameters: Sequence[Parameter]
    ):
        """
        Parameters
        ----------
        fit_object : object
            Object holding the ``Parameter`` instances (``ModelBase``).
        fit_function : Callable
            Native model ``f(x, p)`` returning the model values; must
            not keep or modify ``p``.
        parameters : Sequence[Parameter]
            The free parameters in the order ``p`` should have; must be
            exactly the free parameters.
        """
        self._parameter_order = list(parameters)
        # ``Fitter.fit`` swaps ``_fit_function`` for a wrapper and does not restore it when the fit raises;
        # wrapping the wrapper on a retry would evaluate the model on the old x.
        self._native_function = fit_function
        super().__init__(fit_object, fit_function)

    def _fit_function_wrapper(
        self, real_x: np.ndarray | None = None, flatten: bool = True
    ) -> Callable:
        """
        Inject the real x into a native ``f(x, p)`` and flatten the
        result.
        """
        func = self._native_function

        def wrapped(x, p):
            y = func(x if real_x is None else real_x, p)
            return y.flatten() if flatten else y

        return wrapped


class FastMultiFitter(_FastEngineMixin, MultiFitter):
    """
    ``MultiFitter`` for native models: one ``f_i(x, p)`` per dataset,
    all receiving the same vector ``p`` of the free parameters of all
    fit objects (shared parameters appear once), in the order of the
    required ``parameters``. Dependent quantities are computed inside
    the model from ``p``.
    """

    def __init__(
        self,
        fit_objects: Sequence | None = None,
        fit_functions: Sequence[Callable] | None = None,
        *,
        parameters: Sequence[Parameter],
    ):
        self._parameter_order = list(parameters)
        super().__init__(fit_objects, fit_functions)

    def _fit_function_wrapper(
        self, real_x: list[np.ndarray] | None = None, flatten: bool = True
    ) -> Callable:
        """
        Evaluate each native model on its real x and concatenate the
        flattened results.
        """
        functions = self._fit_functions

        def wrapped(x, p):
            parts = [np.ravel(f(rx, p)) for f, rx in zip(functions, real_x)]
            return np.concatenate(parts)

        return wrapped
