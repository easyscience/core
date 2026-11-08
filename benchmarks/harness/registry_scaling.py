"""
How the cost of creating objects grows with the number of live objects (RESULTS.md table).

    python -m benchmarks.harness.registry_scaling
"""

from __future__ import annotations

from benchmarks.harness.micro import _us
from easyscience import Parameter
from easyscience.base_classes.easy_base import EasyBase


def measure(sizes: tuple[int, ...] = (0, 1000, 4000, 16000), number: int = 300) -> list[dict]:
    """
    Time ``a + b``, ``EasyBase()`` and ``Parameter(0.0)`` with ``size`` extra live ``Parameter``s.

    Returns
    -------
    list[dict]
        One row per size with ``live_objects`` (the extra objects held alive, on top of the two probe
        parameters and anything already registered), ``a_plus_b_us``, ``easybase_us``, ``parameter_us``.
    """
    a, b = Parameter(1.0, unit='m', min=0, max=10), Parameter(2.0, unit='m', min=0, max=10)
    keep: list[Parameter] = []
    rows = []
    for size in sizes:
        while len(keep) < size:
            keep.append(Parameter(0.0))
        rows.append(
            {
                'live_objects': size,
                'a_plus_b_us': _us(lambda: a + b, number),
                'easybase_us': _us(lambda: EasyBase(), number),
                'parameter_us': _us(lambda: Parameter(0.0), number),
            }
        )
    return rows


def main() -> None:
    for row in measure():
        print(
            f"live+{row['live_objects']:6d}  a+b {row['a_plus_b_us']:8.1f} us  "
            f"EasyBase() {row['easybase_us']:8.1f} us  Parameter(0.0) {row['parameter_us']:8.1f} us"
        )


if __name__ == '__main__':
    main()
