"""Measure Test A against the spec's criteria: ``python -m benchmarks.harness.test_a``."""

from __future__ import annotations

import numpy as np

from benchmarks.harness.micro import _us
from easyscience._fast.parameter_array import ParameterArray

CRITERIA_US = {'set_values_us': 10.0, 'read_values_us': 1.0, 'read_mins_us': 1.0, 'read_maxs_us': 1.0}


def measure_test_a(n: int = 1000, repeats: int = 2000) -> dict[str, float]:
    """
    Time the ``ParameterArray`` operations the spec sets criteria for.

    Parameters
    ----------
    n : int, default=1000
        Number of elements in the array.
    repeats : int, default=2000
        Calls per timing run.

    Returns
    -------
    dict[str, float]
        Microseconds per call: ``set_values_us``, ``read_values_us``, ``read_mins_us``, ``read_maxs_us``.
    """
    array = ParameterArray(np.linspace(1.0, 2.0, n), min=0.0, max=10.0)
    new = np.linspace(0.5, 3.5, n)
    return {
        'set_values_us': _us(lambda: array.set_values(new), repeats),
        'read_values_us': _us(lambda: array.values, repeats),
        'read_mins_us': _us(lambda: array.mins, repeats),
        'read_maxs_us': _us(lambda: array.maxs, repeats),
    }


def main() -> None:
    for key, value in measure_test_a().items():
        print(f'{key:16s}{value:10.3f} us   criterion <= {CRITERIA_US[key]} us   {"met" if value <= CRITERIA_US[key] else "NOT MET"}')


if __name__ == '__main__':
    main()
