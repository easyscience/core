# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""
Opt-in patch for ``Parameter`` / ``DescriptorNumber`` arithmetic: the
same results, cheaper results, and no operand left in the wrong unit.

Three changes, each with the stock behaviour as the reference
(``tests/unit/fast/test_fast_parameter.py`` compares them on a corpus):

1. **Unit conversion is undone if an operation fails** (audit finding B1). The stock operators convert the *other* operand to
   this one's unit in place, compute, and convert back, with no ``try/finally``: an error in between leaves the caller's
   ``Parameter`` in a different unit, so its ``.value`` is silently rescaled. The wrappers here restore both operands on any failure.
2. **Unit text is cached.** ``Parameter.unit`` is ``str(scipp unit)`` on every read (about 3 us); a dictionary keyed on the scipp unit
   costs a fraction of that. The same cache serves the "does this unit carry a number" check of every new object.
3. **Operator results use a trusted constructor.** Every operator ends in ``Parameter.from_scipp(full_value, min, max)``, which
   rebuilds the object through the fully validating ``__init__``. The values come from scipp arithmetic, so the type checks cannot
   fail; the value and bound checks that can (and their messages) are kept, as are the name, the registry entry and the
   normalisation of a unit that contains a number (``m * mm`` -> ``m^2``).

``install_fast_parameter`` swaps these in for the whole process so an
A/B run can switch it on; ``uninstall_fast_parameter`` restores the
originals. Thread safety is unchanged from stock (the conversion window
of B1 still exists, only its failure path is closed).
"""

from __future__ import annotations

import contextlib
import functools
import math

import scipp as sc

from easyscience import global_object
from easyscience.variable import DescriptorNumber
from easyscience.variable import Parameter

OPERATORS = (
    '__add__',
    '__radd__',
    '__sub__',
    '__rsub__',
    '__mul__',
    '__rmul__',
    '__truediv__',
    '__rtruediv__',
    '__pow__',
)
_saved: dict = {}
_UNIT_TEXT: dict = {}  # sc.Unit -> str(sc.Unit)


def _unit_text(unit: sc.Unit) -> str:
    text = _UNIT_TEXT.get(unit)
    if text is None:
        text = _UNIT_TEXT[unit] = str(unit)
    return text


@functools.lru_cache(maxsize=4096)
def _base_unit(text: str) -> str:
    return DescriptorNumber._base_unit(None, text)  # ``self`` is only used when no string is given


def _unit_getter(self) -> str:
    return _unit_text(self._scalar.unit)


def _restore(parameter, unit: sc.Unit) -> None:
    if parameter._scalar.unit != unit:
        with contextlib.suppress(Exception):  # the operation's own error is the one to report
            parameter._convert_unit(str(unit))


def _restoring(operator):
    """
    Wrap a binary operator so a failure leaves both operands in the
    units they had.
    """

    @functools.wraps(operator)
    def wrapper(self, other):
        own = self._scalar.unit
        scalar = getattr(other, '_scalar', None)
        theirs = None if scalar is None else scalar.unit
        try:
            return operator(self, other)
        except BaseException:
            _restore(self, own)
            if theirs is not None:
                _restore(other, theirs)
            raise

    return wrapper


def _from_scipp(cls, full_value, **kwargs):
    """
    Trusted ``Parameter.from_scipp``: stock for anything but a plain
    scalar result of arithmetic, else the checks that can fail.
    """
    stock = _saved['from_scipp']
    if (
        cls is not Parameter
        or not (kwargs.keys() <= {'min', 'max'})
        or not isinstance(full_value, sc.Variable)
        or full_value.dims
    ):
        return stock.__func__(cls, full_value, **kwargs)
    value, variance, unit = float(full_value.value), full_value.variance, full_value.unit
    low, high = float(kwargs.get('min', -math.inf)), float(kwargs.get('max', math.inf))
    if variance is not None:
        variance = float(variance)
        if variance < 0:
            raise ValueError(f'{variance=} must be positive')
    if value < low:
        raise ValueError(f'{value=} can not be less than min={low}')
    if value > high:
        raise ValueError(f'{value=} can not be greater than max={high}')
    if math.isclose(low, high, rel_tol=1e-9, abs_tol=0.0):
        raise ValueError(
            'The min and max bounds cannot be identical. Please use fixed=True instead to fix the value.'
        )
    parameter = object.__new__(Parameter)
    parameter._independent = True
    parameter._fixed = False
    parameter._min = sc.scalar(low, unit=unit)
    parameter._max = sc.scalar(high, unit=unit)
    parameter._observers = []
    parameter._scalar = sc.scalar(value, unit=unit, variance=variance)
    parameter._global_object = global_object
    parameter._unique_name = global_object.generate_unique_name('Parameter')
    parameter._default_unique_name = True
    global_object.registry.add(parameter)
    parameter._display_name = None
    parameter._description = ''
    parameter._url = ''
    text = _unit_text(unit)
    base = _base_unit(text)
    if base != text:
        parameter._convert_unit(base)
    return parameter


def install_fast_parameter() -> None:
    """
    Switch the three changes on for all ``Parameter`` and
    ``DescriptorNumber`` objects of this process.
    """
    if _saved:
        return
    _saved['unit'] = DescriptorNumber.__dict__['unit']
    _saved['from_scipp'] = DescriptorNumber.__dict__['from_scipp']  # Parameter inherits it
    _saved['operators'] = {
        (cls, name): cls.__dict__[name]
        for cls in (DescriptorNumber, Parameter)
        for name in OPERATORS
        if name in cls.__dict__
    }
    DescriptorNumber.unit = property(_unit_getter, _saved['unit'].fset)
    Parameter.from_scipp = classmethod(_from_scipp)
    for (cls, name), operator in _saved['operators'].items():
        setattr(cls, name, _restoring(operator))


def uninstall_fast_parameter() -> None:
    """Restore the stock behaviour."""
    if not _saved:
        return
    DescriptorNumber.unit = _saved['unit']
    del Parameter.from_scipp  # back to the inherited classmethod
    for (cls, name), operator in _saved['operators'].items():
        setattr(cls, name, operator)
    _saved.clear()
