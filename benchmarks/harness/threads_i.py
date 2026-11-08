"""
Test I building blocks: does a call release the GIL? Measured as thread scaling of the bare call (see ``benchmarks/PLAN-test-i.md``).

    taskset ... python -m benchmarks.harness.threads_i out.jsonl [--points 160 40000] [--total-calls 240]

A call that scales with threads releases the GIL; one that does not either holds it or is memory bound.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np

from benchmarks.spikes.d_compiled.forms import FORMS
from benchmarks.spikes.d_compiled.run_d import cpus_for

THREAD_COUNTS = (1, 2, 4, 6, 12)


def thread_scaling(
    call: Callable[[], object], total_calls: int, thread_counts=THREAD_COUNTS, repeats: int = 3
) -> list[dict]:
    """
    Run ``call`` ``total_calls`` times split over ``n`` pool threads for each ``n``; the process is pinned to ``n`` CPUs
    (one per physical core first, as in Test D) while it runs and its CPU mask is restored afterwards.

    Returns one row per thread count: median ``seconds``, ``speedup`` against the first row, ``efficiency = speedup / threads``.
    """
    original = os.sched_getaffinity(0)
    rows = []
    try:
        for n in thread_counts:
            os.sched_setaffinity(0, cpus_for(n) & original or original)  # pool threads inherit the mask set before they start
            shares = [total_calls // n + (i < total_calls % n) for i in range(n)]

            def work(count):
                for _ in range(count):
                    call()

            times = []
            for _ in range(repeats):
                with ThreadPoolExecutor(max_workers=n) as pool:
                    start = time.perf_counter()
                    list(pool.map(work, shares))
                    times.append(time.perf_counter() - start)
            rows.append(dict(threads=n, seconds=statistics.median(times)))
    finally:
        os.sched_setaffinity(0, original)
    for row in rows:
        row['speedup'] = rows[0]['seconds'] / row['seconds']
        row['efficiency'] = row['speedup'] / row['threads']
    return rows


@numba.njit(fastmath=False)
def _numba_gil_held(x, p):
    return _gaussian_sum(x, p)


@numba.njit(fastmath=False, nogil=True)
def _numba_nogil(x, p):
    return _gaussian_sum(x, p)


@numba.njit(fastmath=False, nogil=True)
def _gaussian_sum(x, p):
    out = np.empty(x.shape[0])
    for i in range(x.shape[0]):
        s = 0.0
        for k in range(p.shape[0] // 3):
            t = (x[i] - p[3 * k + 1]) / p[3 * k + 2]
            s += p[3 * k] * np.exp(-0.5 * t * t)
        out[i] = s
    return out


def gil_forms(n_points: int = 160, n_gaussians: int = 4) -> dict[str, Callable[[], np.ndarray]]:
    """
    Zero-argument callables evaluating a Gaussian sum on fixed inputs, one per form; every form but ``numpy_large`` computes
    the same ``n_points`` values (``numpy_large`` is a 1e6-point ``exp``, the big-array NumPy case).
    """
    x = np.linspace(-5.0, 5.0, n_points)
    p = np.tile([1.0, 0.1, 0.7], n_gaussians)
    big = np.linspace(-5.0, 5.0, 1_000_000)
    _numba_gil_held(x, p), _numba_nogil(x, p)  # compile outside any timing
    return {
        'numpy_small': lambda: FORMS['numpy_loop'](x, p),
        'numpy_large': lambda: np.exp(-0.5 * big * big),
        'numba_gil_held': lambda: _numba_gil_held(x, p),
        'numba_nogil': lambda: _numba_nogil(x, p),
        'cython_exact': lambda: FORMS['cython_exact'](x, p),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('--points', type=int, nargs='+', default=[160, 40000])
    parser.add_argument('--gaussians', type=int, default=4)
    parser.add_argument('--total-calls', type=int, default=240)
    args = parser.parse_args()
    for n_points in args.points:
        for name, call in gil_forms(n_points, args.gaussians).items():
            if name == 'numpy_large' and n_points != args.points[0]:
                continue  # size-independent form: measure once
            calls = args.total_calls if name != 'numpy_large' else max(24, args.total_calls // 10)
            for row in thread_scaling(call, calls):
                line = dict(mode='gil_scaling', form=name, n_points=n_points, n_gaussians=args.gaussians, total_calls=calls, **row)
                with open(args.out, 'a') as handle:
                    handle.write(json.dumps(line) + '\n')
                print(name, n_points, row['threads'], f"{row['seconds']:.4g} s", f"speedup {row['speedup']:.2f}", flush=True)


if __name__ == '__main__':
    main()
