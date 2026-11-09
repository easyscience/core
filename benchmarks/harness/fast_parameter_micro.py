"""
Test J micro-benchmark: ``Parameter`` operations with the stock code and with ``install_fast_parameter``, alternating in one process.

    python -m benchmarks.harness.fast_parameter_micro out.jsonl [--rounds 3]

Few objects are alive on purpose (the name scan, which Test E removes, would otherwise hide the difference).
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics

from benchmarks.harness.micro import _us
from easyscience import Parameter
from easyscience import global_object
from easyscience._fast.fast_parameter import install_fast_parameter
from easyscience._fast.fast_parameter import uninstall_fast_parameter


def operations() -> dict:
    """Name -> zero-argument callable, built on fresh parameters (the callables are timed, so they do only the operation)."""
    a = Parameter(2.0, unit='m', variance=0.04, min=0.5, max=10)
    b = Parameter(3.0, unit='m', variance=0.01, min=1, max=5)
    milli = Parameter(3.0, unit='mm', variance=0.01, min=1, max=5)
    return {
        'add_same_unit': lambda: a + b,
        'mul_number': lambda: a * 2.0,
        'mul_mixed_units': lambda: a * milli,
        'add_converting': lambda: a + milli,
        'divide': lambda: a / b,
        'copy': lambda: copy.copy(a),
        'unit_read': lambda: a.unit,
        'create': lambda: Parameter(0.0),
    }


def measure(out: str, rounds: int, number: int = 1000) -> None:
    from benchmarks.spikes.d_compiled.run_d import system_snapshot

    def emit(row: dict) -> None:
        with open(out, 'a') as handle:
            handle.write(json.dumps(row) + '\n')
        print({k: v for k, v in row.items() if k in ('operation', 'stock_us', 'fast_us', 'speedup')}, flush=True)

    emit(dict(mode='system', **system_snapshot()))
    timings = {}
    for _ in range(rounds):  # alternate so drift hits both alike
        for variant in ('stock', 'fast'):
            global_object.registry.clear()
            (install_fast_parameter if variant == 'fast' else uninstall_fast_parameter)()
            for name, function in operations().items():
                timings.setdefault((name, variant), []).append(_us(function, number))
    uninstall_fast_parameter()
    for name in operations():
        stock, fast = statistics.median(timings[name, 'stock']), statistics.median(timings[name, 'fast'])
        emit(dict(mode='summary', operation=name, stock_us=stock, fast_us=fast, speedup=stock / fast,
                  stock_spread_us=max(timings[name, 'stock']) - min(timings[name, 'stock']),
                  fast_spread_us=max(timings[name, 'fast']) - min(timings[name, 'fast'])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    measure(args.out, args.rounds)


if __name__ == '__main__':
    main()
