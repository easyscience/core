"""
Test I (b): the columns of one finite-difference Jacobian evaluated in threads (see ``benchmarks/PLAN-test-i.md``).

    python -m benchmarks.harness.threaded_jacobian_i out.jsonl [--cells 11,10000 33,10000] [--workers 1 2 4 6 12]

``scipy.optimize.least_squares(method='lm')`` builds its 2-point Jacobian in Python, one model call per parameter. Here a ``jac``
callable does the same differences (same step as scipy's) with the columns spread over a thread pool. Only models whose call
releases the GIL can gain; ``FORMS_NOGIL`` has the numba ``nogil`` form, the others come from Test D's ``FORMS``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import least_squares

from benchmarks.harness.system_state import pinned
from benchmarks.harness.threads_i import _numba_nogil
from benchmarks.spikes.d_compiled.forms import FORMS
from benchmarks.spikes.d_compiled.run_d import SIGMA
from benchmarks.spikes.d_compiled.run_d import _data
from benchmarks.spikes.d_compiled.run_d import check_equal
from benchmarks.spikes.d_compiled.run_d import max_nfev

FORMS_NOGIL = {
    'numba_nogil': lambda x, p: _numba_nogil(np.asarray(x, dtype=np.float64), np.ascontiguousarray(p, dtype=np.float64)),
    **{name: FORMS[name] for name in ('numpy_loop', 'cython_exact', 'numba_fastmath')},
}
# Forms that start their own thread team. In-process pinning does not limit a team created before the pin (the warm-up call
# creates it), so these run only in a process started under ``taskset`` (see ``run_all``), never in the in-process loop.
OWN_POOL_FORMS = {'cython_exact_openmp': FORMS['cython_exact_openmp']}
ALL_FORMS = {**FORMS_NOGIL, **OWN_POOL_FORMS}
CACHE_SIZE = 8  # recent residual evaluations kept so the Jacobian does not recompute f(x0)


def forward_jacobian(residual: Callable, p: np.ndarray, f0: np.ndarray, pool: ThreadPoolExecutor | None) -> np.ndarray:
    """
    Forward-difference Jacobian ``(N, n)`` of ``residual`` at ``p`` with scipy's 2-point step
    ``h = sqrt(eps) * sign(p) * max(1, |p|)``; columns run in ``pool`` (the caller's thread if ``None``).
    ``residual`` must be safe to call from several threads.
    """
    steps = np.sqrt(np.finfo(float).eps) * np.where(p >= 0, 1.0, -1.0) * np.maximum(1.0, np.abs(p))
    actual = (p + steps) - p  # the step really taken after rounding, as scipy does

    def column(j):
        shifted = p.copy()
        shifted[j] += steps[j]
        return (residual(shifted) - f0) / actual[j]

    columns = list(pool.map(column, range(p.size))) if pool is not None else [column(j) for j in range(p.size)]
    return np.stack(columns, axis=1)


def _result_row(result, seconds: float, njev: int) -> dict:
    return dict(time_s=seconds, nfev=int(result.nfev), njev=njev, converged=bool(result.status > 0),
                chi2=float(np.sum(result.fun**2)), p=result.x.tolist())


def fit_builtin(function: Callable, x, y, start) -> dict:
    """``least_squares(method='lm')`` with scipy's own 2-point Jacobian (the serial reference)."""
    start_time = time.perf_counter()
    result = least_squares(lambda p: (function(x, p) - y) / SIGMA, start, method='lm', max_nfev=max_nfev(start.size))
    return _result_row(result, time.perf_counter() - start_time, njev=-1)


def fit_threaded(function: Callable, x, y, start, workers: int) -> dict:
    """The same fit with the Jacobian columns in ``workers`` threads (``workers=1``: the same callable, serially)."""
    cache: dict[bytes, np.ndarray] = {}
    njev = 0

    def residual(p):
        key = np.asarray(p, dtype=float).tobytes()
        if key not in cache:
            if len(cache) >= CACHE_SIZE:
                cache.pop(next(iter(cache)))
            cache[key] = (function(x, p) - y) / SIGMA
        return cache[key]

    def raw(p):  # uncached: used for the shifted points, which are never needed again
        return (function(x, p) - y) / SIGMA

    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        def jacobian(p):
            nonlocal njev
            njev += 1
            return forward_jacobian(raw, np.asarray(p, dtype=float), residual(p), pool)

        start_time = time.perf_counter()
        result = least_squares(residual, start, jac=jacobian, method='lm', max_nfev=max_nfev(start.size))
        seconds = time.perf_counter() - start_time
    finally:
        if pool is not None:
            pool.shutdown()
    return _result_row(result, seconds, njev)


def measure(k: int, n: int, forms=tuple(FORMS_NOGIL), worker_counts=(1, 2, 4, 6, 12), repeats: int = 3) -> list[dict]:
    """Rows per form: ``workers=0`` is scipy's built-in Jacobian, then the threaded callable; speedup is against workers=0."""
    x, y, start = _data(k, n)
    rows = []
    for name in forms:
        function = ALL_FORMS[name]
        function(x, start)  # compile / warm up outside the timings
        reference, baseline = None, None
        for workers in (0, *worker_counts):
            runs = []
            for _ in range(repeats):
                with pinned(max(workers, 1)):
                    runs.append(fit_builtin(function, x, y, start) if workers == 0 else fit_threaded(function, x, y, start, workers))
            times = [r['time_s'] for r in runs]
            last = runs[-1]
            reference = {**last, 'name': name} if reference is None else reference
            median = statistics.median(times)
            baseline = median if baseline is None else baseline
            rows.append(dict(
                mode='threaded_jacobian', form=name, k=k, n=n, n_params=start.size, workers=workers, repeats=repeats,
                median_s=median, spread_s=max(times) - min(times), speedup=baseline / median, nfev=last['nfev'],
                converged=last['converged'], chi2=last['chi2'], unequal=check_equal(reference, last), equal=check_equal(reference, last) is None,
            ))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('--cells', nargs='+', default=['11,10000', '33,10000', '11,100000'])
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 2, 4, 6, 12])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--forms', nargs='+', default=list(FORMS_NOGIL), choices=sorted(ALL_FORMS))
    args = parser.parse_args()
    for cell in args.cells:
        k, n = (int(v) for v in cell.split(','))
        for row in measure(k, n, forms=tuple(args.forms), worker_counts=tuple(args.workers), repeats=args.repeats):
            with open(args.out, 'a') as handle:
                handle.write(json.dumps(row) + '\n')
            print(row['form'], k, n, row['workers'], f"{row['median_s']:.4g} s", f"speedup {row['speedup']:.2f}", row['equal'], flush=True)


if __name__ == '__main__':
    main()
