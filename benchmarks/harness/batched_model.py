"""
Quick check: one 2-D call for all spectra against the per-spectrum loop (``qens-N`` workloads), same numbers, how much faster?

    taskset -c 0 python -m benchmarks.harness.batched_model [qens-10 qens-40]
"""

from __future__ import annotations

import statistics
import sys
import time

import numpy as np
from scipy.special import wofz

from benchmarks.harness.workloads import _HBAR
from benchmarks.harness.workloads import _RESOLUTION
from benchmarks.harness.workloads import WORKLOADS


def batched(energy, q_values, p):
    """All spectra at once: ``p = [D, tau, frac, scale_0 ... scale_{n-1}]``; returns shape (n_q, n_energy)."""
    d, tau, frac, scales = p[0], p[1], p[2], p[3:]
    width = _HBAR * d * q_values**2 / (1 + d * q_values**2 * tau)
    norm = 1.0 / (_RESOLUTION * np.sqrt(2 * np.pi))
    gauss = norm * np.exp(-0.5 * (energy / _RESOLUTION) ** 2)
    voigt = norm * wofz((energy[None, :] + 1j * width[:, None]) / (_RESOLUTION * np.sqrt(2))).real
    return scales[:, None] * (frac * gauss[None, :] + (1 - frac) * voigt)


def median_seconds(call, repeats=300):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def main() -> None:
    for name in sys.argv[1:] or ['qens-10', 'qens-40']:
        w = WORKLOADS[name]()
        p = np.array([q.value for q in w.native_parameters])
        energy = w.x[0]
        q_values = np.array([f.__defaults__[1] for f in w.native_fit_function])  # the lambdas carry (i, q) as defaults
        loop = lambda: [f(x, p) for f, x in zip(w.native_fit_function, w.x)]
        np.testing.assert_allclose(batched(energy, q_values, p), np.array(loop()), rtol=1e-12)
        a, b = median_seconds(loop), median_seconds(lambda: batched(energy, q_values, p))
        print(f'{name}: loop {a * 1e3:.3f} ms  batched {b * 1e3:.3f} ms  ({a / b:.2f}x), equal to rtol 1e-12')


if __name__ == '__main__':
    main()
