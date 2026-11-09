# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import numbers
import uuid
from typing import Any
from typing import Callable

import numpy as np
import scipp as sc
from scipp import UnitError
from scipp import Variable

from .descriptor_base import DescriptorBase


# Why is this a decorator? Because otherwise we would need a flag on the convert_unit method to avoid
# infinite recursion. This is a bit cleaner as it avoids the need for a internal only flag on a user method.
def notify_observers(func: Callable[..., Any]) -> Callable[..., Any]:
    """
    Decorator to notify observers of a change in the descriptor.

    Parameters
    ----------
    func : Callable[..., Any]
        Function to be decorated.

    Returns
    -------
    Callable[..., Any]
        Decorated function.
    """

    def wrapper(self, *args, **kwargs):
        result = func(self, *args, **kwargs)
        self._notify_observers()
        return result

    return wrapper


class DescriptorNumber(DescriptorBase):
    """
    A ``Descriptor`` for Number values with units.

    The internal representation is a scipp scalar.
    """

    def __init__(
        self,
        value: numbers.Real,
        *,
        unit: str | sc.Unit = '',
        variance: numbers.Real | None = None,
        unique_name: str | None = None,
        description: str | None = None,
        url: str | None = None,
        display_name: str | None = None,
        **kwargs: Any,  # Additional keyword arguments (used for (de)serialization)
    ):
        """
        Constructor for the DescriptorNumber class.

        All arguments after ``value`` are keyword-only.

        Parameters
        ----------
        value : numbers.Real
            Value of this object.
        unit : str | sc.Unit, default=''
            This object can have a physical unit associated with it. By
            default, ''.
        variance : numbers.Real | None, default=None
            The variance of the value. By default, None.
        unique_name : str | None, default=None
            Unique identifier for this object. By default, None.
        description : str | None, default=None
            A brief summary of what this object is. By default, None.
        url : str | None, default=None
            Lookup url for documentation/information. By default, None.
        display_name : str | None, default=None
            A pretty name for the object. Falls back to ``unique_name``
            when not given. By default, None.
        **kwargs : Any
            Additional keyword arguments used during (de)serialization.

        Raises
        ------
        TypeError
            If ``value`` or ``variance`` is not a number, if ``unit`` is
            not a string or scipp unit, or if an unexpected keyword
            argument is given.
        UnitError
            If ``unit`` is not a valid scipp unit.
        ValueError
            If ``variance`` is negative.
        """
        self._observers: list[DescriptorNumber] = []

        # Extract serializer_id if provided during deserialization
        if '__serializer_id' in kwargs:
            self.__serializer_id = kwargs.pop('__serializer_id')
        if kwargs:
            raise TypeError(
                f'{self.__class__.__name__}.__init__() got unexpected keyword '
                f'argument(s): {", ".join(sorted(kwargs))}.'
            )

        if not isinstance(value, numbers.Real) or isinstance(value, bool):
            raise TypeError(f'{value=} must be a number')
        if variance is not None:
            if not isinstance(variance, numbers.Real) or isinstance(variance, bool):
                raise TypeError(f'{variance=} must be a number or None')
            if variance < 0:
                raise ValueError(f'{variance=} must be positive')
            variance = float(variance)
        if not isinstance(unit, sc.Unit) and not isinstance(unit, str):
            raise TypeError(
                f'{unit=} must be a scipp unit or a string representing a valid scipp unit'
            )
        try:
            self._scalar = sc.scalar(float(value), unit=unit, variance=variance)
        except Exception as message:
            raise UnitError(message)
        super().__init__(
            unique_name=unique_name,
            description=description,
            url=url,
            display_name=display_name,
        )

        # Call convert_unit during initialization to ensure that the unit has no numbers in it, and to ensure unit consistency.
        # Only convert when needed, as conversion is slow.
        unit_str = str(self._scalar.unit)
        base_unit = self._base_unit(unit_str)
        if base_unit != unit_str:
            self._convert_unit(base_unit)

    @classmethod
    def from_scipp(cls, full_value: Variable, **kwargs: Any) -> DescriptorNumber:
        """
        Create a DescriptorNumber from a scipp constant.

        Parameters
        ----------
        full_value : Variable
            Value of the descriptor as a scipp scalar.
        **kwargs : Any
            Additional parameters for the descriptor.

        Returns
        -------
        DescriptorNumber
            DescriptorNumber.

        Raises
        ------
        TypeError
            If ``full_value`` is not a scalar scipp ``Variable``.
        """
        if not isinstance(full_value, Variable):
            raise TypeError(f'{full_value=} must be a scipp scalar')
        if len(full_value.dims) != 0:
            raise TypeError(f'{full_value=} must be a scipp scalar')
        return cls(
            value=full_value.value,
            unit=full_value.unit,
            variance=full_value.variance,
            **kwargs,
        )

    def _attach_observer(self, observer: DescriptorNumber) -> None:
        """Attach an observer to the descriptor."""
        self._observers.append(observer)
        if not hasattr(self, '_DescriptorNumber__serializer_id'):
            self.__serializer_id = str(uuid.uuid4())

    def _detach_observer(self, observer: DescriptorNumber) -> None:
        """Detach an observer from the descriptor."""
        self._observers.remove(observer)
        if not self._observers:
            del self.__serializer_id

    def _notify_observers(self) -> None:
        """Notify all observers of a change."""
        for observer in self._observers:
            observer._update()

    def _validate_dependencies(self, origin: str | None = None) -> None:
        """
        Ping all observers to check if any cyclic dependencies have been
        introduced.

        Parameters
        ----------
        origin : str | None, default=None
            Unique_name of the origin of this validation check. Used to
            avoid cyclic depenencies. By default, None.

        Raises
        ------
        RuntimeError
            If a cyclic dependency is detected.
        """
        if origin == self.unique_name:
            raise RuntimeError(
                '\n Cyclic dependency detected!\n'
                + f'An update of {self.unique_name} leads to it updating itself.\n'
                + 'Please check your dependencies.'
            )
        if origin is None:
            origin = self.unique_name
        for observer in self._observers:
            observer._validate_dependencies(origin=origin)

    @property
    def full_value(self) -> Variable:
        """
        Get the value of self as a scipp scalar.

        This is should be usable for most cases.

        Returns
        -------
        Variable
            Value of self with unit.
        """
        return self._scalar

    @full_value.setter
    def full_value(self, full_value: Variable) -> None:
        raise AttributeError(
            f'Full_value is read-only. Change the value and variance seperately. Or create a new {self.__class__.__name__}.'
        )

    @property
    def value(self) -> numbers.Real:
        """
        Get the value.

        This should be usable for most cases. The full value can be
        obtained from ``obj.full_value``.

        Returns
        -------
        numbers.Real
            Value of self with unit.
        """
        return self._scalar.value

    @value.setter
    @notify_observers
    def value(self, value: numbers.Real) -> None:
        """
        Set the value of self.

        This should be usable for most cases. The full value can be
        obtained from ``obj.full_value``.

        Parameters
        ----------
        value : numbers.Real
            New value of self.

        Raises
        ------
        TypeError
            If ``value`` is not a number.
        """
        if not isinstance(value, numbers.Real) or isinstance(value, bool):
            raise TypeError(f'{value=} must be a number')
        self._scalar.value = float(value)

    @property
    def unit(self) -> str:
        """
        Get the unit.

        Returns
        -------
        str
            Unit as a string.
        """
        return str(self._scalar.unit)

    @unit.setter
    def unit(self, unit_str: str) -> None:
        raise AttributeError(
            (
                f'Unit is read-only. Use convert_unit to change the unit between allowed types '
                f'or create a new {self.__class__.__name__} with the desired unit.'
            )
        )  # noqa: E501

    @property
    def variance(self) -> float | None:
        """
        Get the variance.

        Returns
        -------
        float | None
            Variance.
        """
        return self._scalar.variance

    @variance.setter
    @notify_observers
    def variance(self, variance_float: numbers.Real | None) -> None:
        """
        Set the variance.

        Parameters
        ----------
        variance_float : numbers.Real | None
            The variance of the descriptor, or None if not set.

        Raises
        ------
        TypeError
            If ``variance_float`` is not a real number.
        ValueError
            If ``variance_float`` is negative.
        """
        if variance_float is not None:
            if not isinstance(variance_float, numbers.Real):
                raise TypeError(f'{variance_float=} must be a real number or None')
            if variance_float < 0:
                raise ValueError(f'{variance_float=} must be positive')
            variance_float = float(variance_float)
        self._scalar.variance = variance_float

    @property
    def error(self) -> float | None:
        """
        The standard deviation for the parameter.

        Returns
        -------
        float | None
            Error associated with parameter.
        """
        if self._scalar.variance is None:
            return None
        return float(np.sqrt(self._scalar.variance))

    @error.setter
    @notify_observers
    def error(self, value: numbers.Real | None) -> None:
        """
        Set the standard deviation for the parameter.

        Parameters
        ----------
        value : numbers.Real | None
            New error value, or None if not set.

        Raises
        ------
        TypeError
            If ``value`` is not numeric.
        ValueError
            If ``value`` is negative.
        """
        if value is not None:
            if not isinstance(value, numbers.Real):
                raise TypeError(f'{value=} must be a real number or None')
            if value < 0:
                raise ValueError(f'{value=} must be positive')
            value = float(value)
            self._scalar.variance = value**2
        else:
            self._scalar.variance = None

    # When we convert units internally, we dont want to notify observers as this can cause infinite recursion.
    # Therefore the convert_unit method is split into two methods, a private internal method and a public method.
    def _convert_unit(self, unit_str: str) -> None:
        """
        Convert the value from one unit system to another.

        Parameters
        ----------
        unit_str : str
            New unit in string form.

        Raises
        ------
        TypeError
            If ``unit_str`` is not a string.
        UnitError
            If the unit conversion fails.
        """
        if not isinstance(unit_str, str):
            raise TypeError(f'{unit_str=} must be a string representing a valid scipp unit')
        new_unit = sc.Unit(unit_str)

        # Perform the unit conversion
        try:
            new_scalar = self._scalar.to(unit=new_unit)
        except Exception as e:
            raise UnitError(f'Failed to convert unit: {e}') from e

        # Update the scalar
        self._scalar = new_scalar

    # When the user calls convert_unit, we want to notify observers of the change to propagate the change.
    @notify_observers
    def convert_unit(self, unit_str: str) -> None:
        """
        Convert the value from one unit system to another.

        Parameters
        ----------
        unit_str : str
            New unit in string form.
        """
        self._convert_unit(unit_str)

    # Just to get return type right
    def __copy__(self) -> DescriptorNumber:
        return super().__copy__()

    def __repr__(self) -> str:
        """Return printable representation."""
        string = '<'
        string += self.__class__.__name__ + ' '
        string += f"'{self.display_name}': "
        if np.abs(self._scalar.value) > 1e4 or (
            np.abs(self._scalar.value) < 1e-4 and self._scalar.value != 0
        ):
            # Use scientific notation for large or small values
            string += f'{self._scalar.value:.3e}'
            if self.variance:
                string += f' \u00b1 {self.error:.3e}'
        else:
            string += f'{self._scalar.value:.4f}'
            if self.variance:
                string += f' \u00b1 {self.error:.4f}'
        obj_unit = self._scalar.unit
        if obj_unit == 'dimensionless':
            obj_unit = ''
        else:
            obj_unit = f' {obj_unit}'
        string += obj_unit
        string += '>'
        return string
        # return f"<{class_name} '{obj_name}': {obj_value:0.04f}{obj_unit}>"

    def to_dict(self, skip: list[str] | None = None) -> dict[str, Any]:
        raw_dict = super().to_dict(skip=skip)
        raw_dict['value'] = self._scalar.value
        raw_dict['unit'] = str(self._scalar.unit)
        raw_dict['variance'] = self._scalar.variance
        if hasattr(self, '_DescriptorNumber__serializer_id'):
            raw_dict['__serializer_id'] = self.__serializer_id
        return raw_dict

    def __add__(self, other: DescriptorNumber | numbers.Real) -> DescriptorNumber:
        if isinstance(other, numbers.Real):
            if self._scalar.unit != sc.units.dimensionless:
                raise UnitError('Numbers can only be added to dimensionless values')
            new_value = self.full_value + other
        elif type(other) is DescriptorNumber:
            if other._scalar.unit != self._scalar.unit:
                original_unit = other.unit
                try:
                    other._convert_unit(self.unit)
                except UnitError:
                    raise UnitError(
                        f'Values with units {self.unit} and {other.unit} cannot be added'
                    ) from None
                try:
                    new_value = self.full_value + other.full_value
                finally:
                    other._convert_unit(original_unit)
            else:
                new_value = self.full_value + other.full_value
        else:
            return NotImplemented
        return DescriptorNumber.from_scipp(full_value=new_value)

    def __radd__(self, other: numbers.Real) -> DescriptorNumber:
        if isinstance(other, numbers.Real):
            if self._scalar.unit != sc.units.dimensionless:
                raise UnitError('Numbers can only be added to dimensionless values')
            new_value = other + self.full_value
        else:
            return NotImplemented
        return DescriptorNumber.from_scipp(full_value=new_value)

    def __sub__(self, other: DescriptorNumber | numbers.Real) -> DescriptorNumber:
        if isinstance(other, numbers.Real):
            if self._scalar.unit != sc.units.dimensionless:
                raise UnitError('Numbers can only be subtracted from dimensionless values')
            new_value = self.full_value - other
        elif type(other) is DescriptorNumber:
            if other._scalar.unit != self._scalar.unit:
                original_unit = other.unit
                try:
                    other._convert_unit(self.unit)
                except UnitError:
                    raise UnitError(
                        f'Values with units {self.unit} and {other.unit} cannot be subtracted'
                    ) from None
                try:
                    new_value = self.full_value - other.full_value
                finally:
                    other._convert_unit(original_unit)
            else:
                new_value = self.full_value - other.full_value
        else:
            return NotImplemented
        return DescriptorNumber.from_scipp(full_value=new_value)

    def __rsub__(self, other: numbers.Real) -> DescriptorNumber:
        if isinstance(other, numbers.Real):
            if self._scalar.unit != sc.units.dimensionless:
                raise UnitError('Numbers can only be subtracted from dimensionless values')
            new_value = other - self.full_value
        else:
            return NotImplemented
        return DescriptorNumber.from_scipp(full_value=new_value)

    def __mul__(self, other: DescriptorNumber | numbers.Real) -> DescriptorNumber:
        if isinstance(other, numbers.Real):
            new_value = self.full_value * other
        elif type(other) is DescriptorNumber:
            new_value = self.full_value * other.full_value
        else:
            return NotImplemented
        return DescriptorNumber.from_scipp(full_value=new_value)

    def __rmul__(self, other: numbers.Real) -> DescriptorNumber:
        if isinstance(other, numbers.Real):
            new_value = other * self.full_value
        else:
            return NotImplemented
        return DescriptorNumber.from_scipp(full_value=new_value)

    def __truediv__(self, other: DescriptorNumber | numbers.Real) -> DescriptorNumber:
        if isinstance(other, numbers.Real):
            if other == 0:
                raise ZeroDivisionError('Cannot divide by zero')
            new_value = self.full_value / other
        elif type(other) is DescriptorNumber:
            if other.value == 0:
                raise ZeroDivisionError('Cannot divide by zero')
            new_value = self.full_value / other.full_value
        else:
            return NotImplemented
        return DescriptorNumber.from_scipp(full_value=new_value)

    def __rtruediv__(self, other: numbers.Real) -> DescriptorNumber:
        if isinstance(other, numbers.Real):
            if self.value == 0:
                raise ZeroDivisionError('Cannot divide by zero')
            new_value = other / self.full_value
        else:
            return NotImplemented
        return DescriptorNumber.from_scipp(full_value=new_value)

    def __pow__(self, other: DescriptorNumber | numbers.Real) -> DescriptorNumber:
        if isinstance(other, numbers.Real):
            exponent = other
        elif type(other) is DescriptorNumber:
            if other._scalar.unit != sc.units.dimensionless:
                raise UnitError('Exponents must be dimensionless')
            if other.variance is not None:
                raise ValueError('Exponents must not have variance')
            exponent = other.value
        else:
            return NotImplemented
        try:
            new_value = self.full_value**exponent
        except Exception as message:
            raise message from None
        if math.isnan(new_value.value):
            raise ValueError('The result of the exponentiation is not a number')
        return DescriptorNumber.from_scipp(full_value=new_value)

    def __rpow__(self, other: numbers.Real) -> numbers.Real:
        if isinstance(other, numbers.Real):
            if self._scalar.unit != sc.units.dimensionless:
                raise UnitError('Exponents must be dimensionless')
            if self.variance is not None:
                raise ValueError('Exponents must not have variance')
            new_value = other**self.value
        else:
            return NotImplemented
        return new_value

    def __neg__(self) -> DescriptorNumber:
        new_value = -self.full_value
        return DescriptorNumber.from_scipp(full_value=new_value)

    def __abs__(self) -> DescriptorNumber:
        new_value = abs(self.full_value)
        return DescriptorNumber.from_scipp(full_value=new_value)

    def _base_unit(self, string: str | None = None) -> str:
        """
        Extract the base unit from the unit string by removing numeric
        components and scientific notation.

        Parameters
        ----------
        string : str | None, default=None
            Unit string to strip. If None, the unit of this object is
            used.

        Returns
        -------
        str
            The base unit extracted from the unit string.
        """
        if string is None:
            string = str(self._scalar.unit)
        for i, letter in enumerate(string):
            if letter == 'e':
                if string[i : i + 2] not in ['e+', 'e-']:
                    return string[i:]
            elif letter not in ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '.', '+', '-']:
                return string[i:]
        return ''
