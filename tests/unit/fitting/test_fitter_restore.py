# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

from easyscience import Fitter
from easyscience import Parameter
from easyscience import global_object
from easyscience.base_classes import ModelBase
from easyscience.fitting.minimizers import FitError


class Line(ModelBase):
    def __init__(self):
        super().__init__()
        self._m = Parameter(1.0, min=-10, max=10, fixed=False)

    @property
    def m(self):
        return self._m


def test_fit_function_is_restored_when_the_fit_fails():
    global_object.registry.clear()
    obj = Line()

    def broken(x):
        raise RuntimeError('boom')

    fitter = Fitter(obj, broken)
    x = np.linspace(0, 1, 10)
    with pytest.raises(FitError):
        fitter.fit(x, x, weights=np.ones_like(x))
    assert fitter.fit_function is broken  # not the x-injecting wrapper of the failed fit
