# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import math
import warnings

import pytest

from easyscience import Parameter


@pytest.mark.parametrize(
    ('numerator', 'divisor'),
    [
        (dict(value=1.0), dict(value=-2.0, max=-1.0)),
        (dict(value=1.0, min=0.0, max=2.0), dict(value=-2.0, max=-1.0)),
        (dict(value=1.0), dict(value=2.0, min=1.0)),
        (dict(value=1.0), dict(value=2.0)),
    ],
)
def test_truediv_with_infinite_bounds_has_no_nan_and_no_warning(numerator, divisor):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = Parameter(**numerator) / Parameter(**divisor)
    assert not math.isnan(result.min)
    assert not math.isnan(result.max)
    assert result.min <= result.max


def test_truediv_of_unbounded_by_negative_half_line_is_unbounded():
    result = Parameter(1.0) / Parameter(-2.0, max=-1.0)
    assert (result.min, result.max) == (-math.inf, math.inf)


def test_truediv_by_zero_value_raises():
    with pytest.raises(ZeroDivisionError):
        Parameter(1.0) / Parameter(0.0)
