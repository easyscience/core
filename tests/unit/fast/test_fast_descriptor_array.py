# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

from easyscience import global_object
from easyscience._fast.descriptor_array import FastDescriptorArray
from easyscience.variable import DescriptorArray


@pytest.fixture(autouse=True)
def clear():
    global_object.registry.clear()
    yield
    global_object.registry.clear()


VALID = [
    dict(value=[1.0, 2.0, 3.0]),
    dict(value=np.array([1.0, 2.0, 3.0]), unit='m'),
    dict(value=[1.0, 2.0], unit='1/s', variance=[0.1, 0.2]),
    dict(value=np.zeros((2, 3)), unit='K', variance=np.ones((2, 3))),
    dict(value=[1, 2, 3]),
]

INVALID = [
    dict(value=3.0),
    dict(value='abc'),
    dict(value=[1.0, 2.0], variance=[-1.0, 1.0]),
    dict(value=[1.0, 2.0], variance=[1.0]),
    dict(value=[1.0, 2.0], unit=5),
    dict(value=[1.0, 2.0], dimensions=['a', 'b']),
]


@pytest.mark.parametrize('kwargs', VALID)
def test_constructor_parity(kwargs):
    fast, original = FastDescriptorArray(**kwargs), DescriptorArray(**kwargs)
    np.testing.assert_array_equal(fast.value, original.value)
    assert fast.unit == original.unit
    if original.variance is None:
        assert fast.variance is None
    else:
        np.testing.assert_array_equal(fast.variance, original.variance)


@pytest.mark.parametrize('kwargs', INVALID)
def test_constructor_errors_match(kwargs):
    with pytest.raises(Exception) as original:
        DescriptorArray(**kwargs)
    with pytest.raises(original.type):
        FastDescriptorArray(**kwargs)


@pytest.mark.parametrize(
    'operation',
    [
        lambda a: a + 1,
        lambda a: 1 + a,
        lambda a: a - 1,
        lambda a: a * a,
        lambda a: a / 2,
        lambda a: a**2,
        lambda a: -a,
        lambda a: abs(a),
        lambda a: a[0],
    ],
)
def test_arithmetic_raises_type_error(operation):
    with pytest.raises(TypeError):
        operation(FastDescriptorArray([1.0, 2.0]))


def test_value_setter_keeps_buffer():
    a = FastDescriptorArray([1.0, 2.0, 3.0])
    before = a.value
    a.value = np.array([4.0, 5.0, 6.0])
    assert np.shares_memory(before, a.value)
    np.testing.assert_array_equal(a.value, [4.0, 5.0, 6.0])


def test_value_setter_shape_error():
    with pytest.raises(ValueError):
        FastDescriptorArray([1.0, 2.0]).value = np.array([1.0, 2.0, 3.0])


def test_construction_does_not_scan_the_registry(monkeypatch):
    def boom(prefix):
        raise AssertionError('generate_unique_name must not be called')

    monkeypatch.setattr(global_object, 'generate_unique_name', boom)
    a, b = FastDescriptorArray([1.0]), FastDescriptorArray([2.0])
    assert a.unique_name != b.unique_name


def test_explicit_unique_name_is_kept():
    assert FastDescriptorArray([1.0], unique_name='mine').unique_name == 'mine'
