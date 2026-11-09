"""
Race probes (spec section 10). They can show that a race exists; they cannot show that none does.

    python -m benchmarks.harness.races
    PYTHONPATH=../easyscience-core-develop/src:. python -m benchmarks.harness.races
"""

from __future__ import annotations

import sys
import threading

import numpy as np

import easyscience
from easyscience import Parameter


def unit_race_probe(additions: int = 3000, reads: int = 20000) -> dict[str, int]:
    """
    One thread repeatedly evaluates ``a + b`` while another reads ``b.unit``.

    ``Parameter.__add__`` converts ``b`` to ``a``'s unit in place and back, so a concurrent reader can
    see the temporary unit. The interpreter switch interval is shortened to force interleavings.

    Returns
    -------
    dict[str, int]
        ``reads`` made and ``wrong_unit`` reads (those that did not see the original ``'mm'``).
    """
    a, b = Parameter(1.0, unit='m'), Parameter(2.0, unit='mm')
    wrong, barrier = [0], threading.Barrier(2)

    def adder() -> None:
        barrier.wait()
        for _ in range(additions):
            a + b

    def reader() -> None:
        barrier.wait()
        for _ in range(reads):
            if b.unit != 'mm':
                wrong[0] += 1

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=adder), threading.Thread(target=reader)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(old)
    return {'reads': reads, 'wrong_unit': wrong[0]}


def pool_fit_probe(n_q: int = 24, workers: int = 8) -> dict[str, int]:
    """
    Independent fits in a thread pool against the serial result, with the interpreter switch interval shortened to force
    interleavings (Test I). ``bare``: ``least_squares`` on private data, no EasyScience objects. ``prebuilt``: ``ScipyFitter.fit``
    on fitters built serially, each owning its ``Parameter`` objects. A mismatch is a fitted value that differs from the serial
    run (rtol 1e-12); an error is an exception from the pool.
    """
    from benchmarks.harness.independent_fits_i import fit_bare
    from benchmarks.harness.independent_fits_i import fit_prebuilt
    from benchmarks.harness.scipp_curve_fit import make_data

    energy, y, sigma, _ = make_data(n_q)
    out, details = {}, {}
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for name, driver in (('bare', fit_bare), ('prebuilt', fit_prebuilt)):
            serial = driver(energy, y, sigma, workers=1)
            try:
                pooled = driver(energy, y, sigma, workers=workers)
                out[f'{name}_mismatches'] = int(np.sum(~np.isclose(pooled, serial, rtol=1e-12, atol=0.0)))
                out[f'{name}_errors'] = 0
            except Exception as error:  # a hazard probe: count it and keep what happened, do not stop
                out[f'{name}_mismatches'], out[f'{name}_errors'] = 0, 1
                details[name] = repr(error)
    finally:
        sys.setswitchinterval(old)
    result = {k: out[k] for k in ('bare_mismatches', 'bare_errors', 'prebuilt_mismatches', 'prebuilt_errors')}
    return {**result, 'error_details': details} if details else result


def main() -> None:
    print(f'easyscience from {easyscience.__file__}')
    print(unit_race_probe())
    print(pool_fit_probe())


if __name__ == '__main__':
    main()
