# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from easyscience._fast.fast_lmfit import FastLMFit
from easyscience.fitting.fitter import Fitter
from easyscience.fitting.minimizers import Minimizers


class FastFitter(Fitter):
    """
    ``Fitter`` for native models ``fit_function(x, p)``, where ``p`` is the vector of the free
    parameters in ``fit_object.get_free_parameters()`` order. Only lmfit is supported; any other
    minimizer raises ``NotImplementedError`` instead of silently using a different calling convention.
    """

    def _update_minimizer(self, minimizer_enum: Minimizers) -> None:
        if minimizer_enum.package != 'lm':
            raise NotImplementedError(
                f'FastFitter supports lmfit only, not {minimizer_enum.name}. Use Fitter.'
            )
        self._minimizer = FastLMFit(
            obj=self._fit_object, fit_function=self.fit_function, minimizer_enum=minimizer_enum
        )
        self._enum_current_minimizer = minimizer_enum

    def _fit_function_wrapper(self, real_x: np.ndarray | None = None, flatten: bool = True) -> Callable:
        """Inject the real x into a native ``f(x, p)`` and flatten the result."""
        func = self._fit_function

        def wrapped(x, p):
            y = func(x if real_x is None else real_x, p)
            return y.flatten() if flatten else y

        return wrapped
