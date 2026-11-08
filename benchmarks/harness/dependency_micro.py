"""
Cost of recomputing one dependent: asteval via ``Parameter`` (stock) against the compiled float functions.

    pixi run -e fast-spike-env python -m benchmarks.harness.dependency_micro
"""

from __future__ import annotations

import statistics
import timeit

from easyscience import Parameter
from easyscience._fast.sympy_dependency import compile_ast_values
from easyscience._fast.sympy_dependency import compile_sympy_values

EXPRESSION = 'hbar * D * Q**2 / (1 + D * Q**2 * tau)'  # qens width
NAMES = ('D', 'tau', 'hbar', 'Q')
VALUES = (0.046, 22.0, 0.6582, 1.3)


def _us(function, number=20000, repeat=5):
    return statistics.median(timeit.repeat(function, number=number, repeat=repeat)) / number * 1e6


def measure() -> dict[str, float]:
    """Microseconds per recomputation: stock write+cascade of one free parameter with one dependent, and the compiled calls."""
    free = {n: Parameter(v) for n, v in zip(NAMES, VALUES)}
    dependent = Parameter(0.0)
    dependent.make_dependent_on(EXPRESSION, free)
    bare = Parameter(0.046)  # same write without any dependent
    out = {
        'setter, no dependent': _us(lambda: setattr(bare, 'value', 0.047), 20000),
        'setter, one asteval dependent': _us(lambda: setattr(free['D'], 'value', 0.047), 2000),
        'compiled (gated ast), call': _us(lambda f=compile_ast_values(EXPRESSION, NAMES): f(*VALUES)),
    }
    try:
        out['compiled (sympy lambdify), call'] = _us(lambda f=compile_sympy_values(EXPRESSION, NAMES): f(*VALUES))
    except ImportError:
        out['compiled (sympy lambdify), call'] = float('nan')  # sympy only in fast-spike-env
    return out


if __name__ == '__main__':
    for label, value in measure().items():
        print(f'{label:36s}{value:10.3f} us')
