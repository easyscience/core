"""
Test I (a): many independent per-Q fits, serial against a thread pool (see ``benchmarks/PLAN-test-i.md``).

    python -m benchmarks.harness.independent_fits_i out.jsonl [--n-q 40 400] [--workers 1 2 4 6 12] [--repeats 5]

Two drivers, each run with 1 worker (the serial reference) and with a pool:

* ``bare``: ``scipy.optimize.least_squares`` (MINPACK ``lm``) on the NumPy model, no EasyScience objects in the loop.
* ``prebuilt``: ``ScipyFitter.fit`` on fitters built serially first (the global object registry is shared), then ``fit`` in threads.
  Fitted values are read from each fit's own ``Parameter`` objects, which are private to that fitter.

The process is pinned to ``workers`` CPUs while a driver runs (one per physical core first, as in Test D).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import least_squares

from benchmarks.harness.scipp_curve_fit import START
from benchmarks.harness.scipp_curve_fit import make_data
from benchmarks.harness.scipp_curve_fit import numpy_model
from benchmarks.spikes.d_compiled.run_d import cpus_for
from easyscience import Parameter
from easyscience._fast.scipy_engine import ScipyFitter
from easyscience.base_classes import ModelBase

VALUE_RTOL = 1e-4


def _run(tasks, workers: int):
    """Results of ``tasks`` (zero-argument callables) in order; exceptions propagate. One worker runs them in the caller's thread."""
    if workers == 1:
        return [task() for task in tasks]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda task: task(), tasks))


def fit_bare(energy, y, sigma, workers: int) -> np.ndarray:
    """Fitted ``(scale, fraction, width)`` per Q from bare ``least_squares``; shape ``(n_q, 3)``."""

    def task(yq, sq):
        def residual(p):
            return (numpy_model(energy, p[0], p[1], p[2]) - yq) / sq

        return least_squares(residual, START, method='lm').x

    return np.array(_run([lambda yq=yq, sq=sq: task(yq, sq) for yq, sq in zip(y, sigma)], workers))


def build_fitters(energy, y, sigma) -> list[tuple[ScipyFitter, list[Parameter]]]:
    """One ``ScipyFitter`` and its three free ``Parameter`` objects per Q. Serial: the object registry is shared."""
    out = []
    for _ in y:
        parameters = [Parameter(v, fixed=False) for v in START]

        class M(ModelBase):
            a = property(lambda self, p=parameters: p[0])
            b = property(lambda self, p=parameters: p[1])
            c = property(lambda self, p=parameters: p[2])

        out.append((ScipyFitter(M(), lambda x, p: numpy_model(x, p[0], p[1], p[2]), parameters=parameters), parameters))
    return out


def fit_prebuilt(energy, y, sigma, workers: int) -> np.ndarray:
    """Fitted values per Q from ``ScipyFitter.fit`` run in ``workers`` threads on fitters built serially first."""
    fitters = build_fitters(energy, y, sigma)
    tasks = [
        (lambda fitter=fitter, yq=yq, sq=sq: fitter.fit(energy, yq, weights=1 / sq))
        for (fitter, _), yq, sq in zip(fitters, y, sigma)
    ]
    _run(tasks, workers)
    return np.array([[p.value for p in parameters] for _, parameters in fitters])


DRIVERS = {'bare': fit_bare, 'prebuilt': fit_prebuilt}


def _pinned(workers: int, call):
    original = os.sched_getaffinity(0)
    os.sched_setaffinity(0, cpus_for(workers) & original or original)
    try:
        return call()
    finally:
        os.sched_setaffinity(0, original)


def measure(n_q: int, worker_counts=(1, 2, 4, 6, 12), repeats: int = 5) -> list[dict]:
    """One row per driver and worker count: median seconds, speedup against 1 worker, equality with the 1-worker result."""
    energy, y, sigma, _ = make_data(n_q)
    rows = []
    for name, driver in DRIVERS.items():
        reference, serial_seconds = None, None
        for workers in worker_counts:
            times, values = [], None
            for _ in range(repeats):
                start = time.perf_counter()
                values = _pinned(workers, lambda: driver(energy, y, sigma, workers))
                times.append(time.perf_counter() - start)
            reference = values if reference is None else reference
            median = statistics.median(times)
            serial_seconds = median if serial_seconds is None else serial_seconds
            rows.append(dict(
                mode='independent', driver=name, n_q=n_q, workers=workers, repeats=repeats, median_s=median,
                spread_s=max(times) - min(times), speedup=serial_seconds / median,
                equal=bool(np.allclose(values, reference, rtol=VALUE_RTOL)),
            ))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('--n-q', type=int, nargs='+', default=[40, 400])
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 2, 4, 6, 12])
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    for n_q in args.n_q:
        for row in measure(n_q, tuple(args.workers), args.repeats):
            with open(args.out, 'a') as handle:
                handle.write(json.dumps(row) + '\n')
            print(row['driver'], n_q, row['workers'], f"{row['median_s']:.4g} s", f"speedup {row['speedup']:.2f}", row['equal'], flush=True)


if __name__ == '__main__':
    main()
