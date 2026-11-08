"""
Race probes (spec section 10). They can show that a race exists; they cannot show that none does.

    python -m benchmarks.harness.races
    PYTHONPATH=../easyscience-core-develop/src:. python -m benchmarks.harness.races
"""

from __future__ import annotations

import sys
import threading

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


def main() -> None:
    print(f'easyscience from {easyscience.__file__}')
    print(unit_race_probe())


if __name__ == '__main__':
    main()
