"""
Per-operation micro-benchmarks, in microseconds per call. Run in whichever tree is importable:

    python -m benchmarks.harness.micro
    PYTHONPATH=../easyscience-core-develop/src:. python -m benchmarks.harness.micro
"""

from __future__ import annotations

import statistics
import timeit
from collections.abc import Callable

import numpy as np

import easyscience
from easyscience import Parameter
from easyscience.base_classes.easy_base import EasyBase
from easyscience.variable import DescriptorArray


def _us(func: Callable[[], object], number: int, repeat: int = 5) -> float:
    """Median over ``repeat`` runs of ``number`` calls, in microseconds per call."""
    runs = timeit.repeat(func, number=number, repeat=repeat)
    return statistics.median(runs) / number * 1e6


def run_micro(n: int = 2000) -> dict[str, float]:
    """
    Time the operations the survey identified as hot.

    Parameters
    ----------
    n : int, default=2000
        Calls per timing run for cheap operations; the 1000-element operations use ``max(n // 100, 5)``.

    Returns
    -------
    dict[str, float]
        Microseconds per call, keyed ``float_add``, ``scalar_value_set``, ``parameter_value_set``,
        ``parameter_add``, ``parameter_mul``, ``set_1000_params``, ``read_1000_values``,
        ``read_1000_mins``, ``easybase_init``, ``descriptor_array_init_1000``.
    """
    heavy = max(n // 100, 5)
    a = Parameter(1.0, unit='m', min=0, max=10)
    b = Parameter(2.0, unit='m', min=0, max=10)
    many = [Parameter(float(i), min=-1e9, max=1e9) for i in range(1000)]
    new_values = np.arange(1000) + 0.5

    def set_many() -> None:
        for parameter, value in zip(many, new_values):
            parameter.value = value

    zeros = np.zeros(1000)
    return {
        'float_add': _us(lambda: 1.0 + 2.0, n * 100),
        'scalar_value_set': _us(lambda: setattr(a._scalar, 'value', 1.5), n),
        'parameter_value_set': _us(lambda: setattr(a, 'value', 1.5), n),
        'parameter_add': _us(lambda: a + b, n),
        'parameter_mul': _us(lambda: a * b, n),
        'set_1000_params': _us(set_many, heavy),
        'read_1000_values': _us(lambda: np.array([p.value for p in many]), heavy),
        'read_1000_mins': _us(lambda: np.array([p.min for p in many]), heavy),
        'easybase_init': _us(lambda: EasyBase(), n),
        'descriptor_array_init_1000': _us(lambda: DescriptorArray(zeros), heavy * 4),
    }


def main() -> None:
    print(f'easyscience from {easyscience.__file__}')
    for key, value in run_micro().items():
        print(f'{key:28s}{value:12.3f} us')


if __name__ == '__main__':
    main()
