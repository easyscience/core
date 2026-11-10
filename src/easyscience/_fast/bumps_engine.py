# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence

from easyscience._fast.fast_fitter import FastFitter
from easyscience._fast.fast_lmfit import FastLMFit
from easyscience.fitting.minimizers import Bumps
from easyscience.fitting.minimizers import Minimizers
from easyscience.fitting.samplers import DreamSampler
from easyscience.variable import Parameter


class _NativeVector:
    """
    Gives a BUMPS engine ``FastLMFit``'s fit function: the parameters
    travel as one vector in a private ``ParameterArray`` and no
    ``Parameter`` object is read or written during the loop (the stock
    engine sets every ``Parameter`` value on every evaluation, which
    fires observers). Everything else, including result write-back, is
    the stock engine's.
    """

    _generate_fit_function = FastLMFit._generate_fit_function

    def __init__(self, *args, parameters: Sequence[Parameter] | None = None, **kwargs):
        self._parameter_order = None if parameters is None else list(parameters)
        super().__init__(*args, **kwargs)


class FastBumps(_NativeVector, Bumps):
    """
    BUMPS minimizer (``lm``, ``newton``, ``amoeba``) for native models
    ``f(x, p)``.
    """


class FastDreamSampler(_NativeVector, DreamSampler):
    """
    BUMPS DREAM sampler for native models ``f(x, p)``; call ``run`` at
    the engine level.
    """


class FastBumpsFitter(FastFitter):
    """
    ``FastFitter`` that uses BUMPS. Starts with ``Minimizers.Bumps_lm``;
    ``switch_minimizer`` may pick another BUMPS method. A non-BUMPS
    minimizer raises ``NotImplementedError``.
    """

    def switch_minimizer(self, minimizer_enum: Minimizers) -> None:
        """
        Only BUMPS methods; an explicit request for anything else raises
        instead of being replaced.
        """
        if minimizer_enum.package != 'bumps':
            raise NotImplementedError(
                f'FastBumpsFitter supports BUMPS only, not {minimizer_enum.name}.'
            )
        super().switch_minimizer(minimizer_enum)

    def _update_minimizer(self, minimizer_enum: Minimizers) -> None:
        if (
            minimizer_enum.package == 'lm'
        ):  # only the Fitter's own default arrives here as lmfit (switch_minimizer rejects it)
            minimizer_enum = Minimizers.Bumps_lm
        self._minimizer = FastBumps(
            obj=self._fit_object,
            fit_function=self.fit_function,
            minimizer_enum=minimizer_enum,
            parameters=self._parameter_order,
        )
        self._enum_current_minimizer = minimizer_enum
