# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""An operator that fails after converting an operand's unit must leave that operand in its original unit (audit B1)."""

import pytest

from easyscience import DescriptorNumber
from easyscience import Parameter
from easyscience.variable import DescriptorArray


def _raise(*_args, **_kwargs):
    raise RuntimeError('injected')


@pytest.mark.parametrize(
    ('cls', 'operator'),
    [
        (DescriptorNumber, '__add__'),
        (DescriptorNumber, '__sub__'),
        (Parameter, '__add__'),
        (Parameter, '__sub__'),
        (Parameter, '__radd__'),
        (Parameter, '__rsub__'),
    ],
)
def test_scalar_operator_restores_units_when_it_fails(monkeypatch, cls, operator):
    left = cls(1.0, unit='m')
    right = DescriptorNumber(2.0, unit='mm')
    monkeypatch.setattr(
        DescriptorNumber, 'full_value', property(_raise)
    )  # fails after the unit conversion
    with pytest.raises(RuntimeError, match='injected'):
        getattr(left, operator)(right)
    assert (left.unit, left.value) == ('m', 1.0)
    assert (right.unit, right.value) == ('mm', 2.0)


def test_array_reverse_operator_restores_unit_when_it_fails(monkeypatch):
    array = DescriptorArray(value=[1.0, 2.0], unit='m')
    number = DescriptorNumber(2.0, unit='mm')
    monkeypatch.setattr(DescriptorArray, '_apply_operation', _raise)
    with pytest.raises(RuntimeError, match='injected'):
        array.__rsub__(number)
    assert array.unit == 'm'
    assert array.value.tolist() == [1.0, 2.0]
