"""
Test D measurements (``PLAN-test-d.md``, revision 2). Every row is appended to the output file as soon as it exists.

    python -m benchmarks.spikes.d_compiled.run_d probe  out.jsonl --threads 6   # which forms really use how many threads
    python -m benchmarks.spikes.d_compiled.run_d share  out.jsonl            # step 0, the gate
    python -m benchmarks.spikes.d_compiled.run_d eval   out.jsonl --threads 1
    python -m benchmarks.spikes.d_compiled.run_d eval   out.jsonl --threads 12
    python -m benchmarks.spikes.d_compiled.run_d fit    out.jsonl
    python -m benchmarks.spikes.d_compiled.run_d lmfit  out.jsonl

Run in the background, one mode at a time, with no other work on the machine.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import numpy as np

K_VALUES, N_VALUES = (1, 11, 33, 333), (1_000, 10_000, 100_000, 1_000_000)
SIGMA = 0.02
WIDTH_FACTOR = 0.15  # width = 0.15 / K with centres spaced 1 / K: neighbours barely overlap
FIT_CELLS = ((11, 10_000), (11, 100_000), (33, 10_000), (33, 100_000), (333, 10_000))  # N >= 10 x parameters
FIT_BUDGET_S = float('inf')  # no limit (developer's decision); the estimate is still written to every row so a long run is visible
NFEV_PER_PARAMETER = 40  # max_nfev = 40 * (n_params + 1); scipy's lm default would be 100 * n * (n + 1)
SHARE_WORKLOADS = ('quadratic', 'gaussian', 'qens-10', 'qens-40', 'synthetic-100')
LMFIT_CELLS = ((33, 10_000), (11, 100_000))
LMFIT_FORMS = ('numpy_loop', 'cython_fastmath_openmp', 'numba_fastmath_parallel')


def truth(k: int) -> np.ndarray:
    """Interleaved ``[A, c, w]`` per Gaussian: random amplitudes, centres spaced ``1/k``, width ``0.15/k``."""
    rng = np.random.default_rng(k)
    p = np.empty(3 * k)
    p[0::3], p[1::3], p[2::3] = rng.uniform(0.5, 1.5, k), (np.arange(k) + 0.5) / k, WIDTH_FACTOR / k
    return p


def applicable(name: str, k: int, n: int) -> bool:
    """Cells too large for any form, and Scipp forms (temporaries dominate) above 2e7 element-evaluations, are skipped."""
    if k * n > 100_000_000:
        return False
    return not (name.startswith('scipp') and k * n > 20_000_000)


def max_nfev(n_params: int) -> int:
    """
    Cap passed to ``least_squares(method='lm')``. It limits *residual* evaluations only: scipy runs MINPACK's analytic-Jacobian
    routine and builds the finite-difference Jacobian in a Python wrapper, so every counted evaluation is followed by up to
    ``n_params`` uncounted model calls (found when a capped 99-parameter fit reported nfev=125 and took 40 s).
    """
    return NFEV_PER_PARAMETER * (n_params + 1)


def estimate_fit_seconds(t_eval: float, n_params: int) -> float:
    """Upper bound of a capped fit: each of the ``max_nfev`` residual evaluations plus its ``n_params`` Jacobian calls."""
    return max_nfev(n_params) * (n_params + 1) * t_eval


def check_equal(reference: dict, row: dict, rtol_chi2: float = 1e-6, rtol_p: float = 1e-4) -> str | None:
    """``None`` if the fit in ``row`` equals the reference fit, else the reason it does not."""
    if not reference['converged']:
        return 'reference did not converge'
    if not row['converged']:
        return 'did not converge within the evaluation cap'
    if not np.isclose(row['chi2'], reference['chi2'], rtol=rtol_chi2):
        return f"chi2 {row['chi2']!r} differs from reference {reference['chi2']!r}"
    if not np.allclose(row['p'], reference['p'], rtol=rtol_p, atol=1e-8):
        return 'fitted values differ from the reference'
    return None


MAX_RELATIVE_SPREAD = 0.25  # a timing whose (max - min) / median is larger is flagged unreliable and not interpreted


def is_reliable(median: float, spread: float) -> bool:
    return spread <= MAX_RELATIVE_SPREAD * median


def time_call_full(function, *args, budget: float = 0.3, max_repeats: int = 15) -> dict:
    """
    Time ``function(*args)`` after one warm-up call (which also triggers JIT compilation).

    Returns ``median_s``, ``spread_s`` (max - min), ``reliable`` and ``cpu_per_wall``: process CPU time over wall time during the
    timed calls, i.e. how many threads were really busy (about 1 for single-threaded code, about the thread count when parallel).
    """
    function(*args)
    times = []
    start, cpu_start = time.perf_counter(), time.process_time()
    while len(times) < max_repeats and (time.perf_counter() - start < budget or len(times) < 3):
        t = time.perf_counter()
        function(*args)
        times.append(time.perf_counter() - t)
    wall, cpu = time.perf_counter() - start, time.process_time() - cpu_start
    median, spread = statistics.median(times), max(times) - min(times)
    return dict(median_s=median, spread_s=spread, reliable=is_reliable(median, spread), cpu_per_wall=cpu / wall)


def time_call(function, *args, budget: float = 0.3, max_repeats: int = 15) -> tuple[float, float]:
    """Median and spread of ``function(*args)``; see ``time_call_full``."""
    result = time_call_full(function, *args, budget=budget, max_repeats=max_repeats)
    return result['median_s'], result['spread_s']


def system_snapshot() -> dict:
    """CPU governor and mean current frequency (MHz) from sysfs, to show whether power state could have moved the timings."""
    base = '/sys/devices/system/cpu'
    freqs = []
    for entry in sorted(os.listdir(base)):
        if entry.startswith('cpu') and entry[3:].isdigit():
            try:
                freqs.append(int(open(f'{base}/{entry}/cpufreq/scaling_cur_freq').read()) / 1000)
            except OSError:
                pass
    try:
        governor = open(f'{base}/cpu0/cpufreq/scaling_governor').read().strip()
    except OSError:
        governor = None
    return dict(governor=governor, mean_mhz=statistics.mean(freqs) if freqs else None, n_cpus=os.cpu_count(),
                load_1min=os.getloadavg()[0])


def emit(out: str, row: dict) -> None:
    with open(out, 'a') as handle:
        handle.write(json.dumps(row) + '\n')
        handle.flush()


def model_call(workload, p0: np.ndarray):
    """Zero-argument callable that evaluates the whole native model once; multi-dataset workloads hold one function per dataset."""
    if workload.multi:
        return lambda: [f(x, p0) for f, x in zip(workload.native_fit_function, workload.x)]
    return lambda: workload.native_fit_function(workload.x, p0)


def run_probe(out: str, threads: int | None) -> None:
    """Step 1: which forms really use how many threads (configured count and measured cpu_per_wall) on one mid-size cell."""
    from benchmarks.spikes.d_compiled.forms import FORMS, actual_threads

    emit(out, dict(mode='system', threads_requested=threads, **system_snapshot()))
    k, n = 33, 100_000
    x, p = np.linspace(0.0, 1.0, n), truth(k)
    for name, function in FORMS.items():
        timing = time_call_full(function, x, p, budget=0.5)
        emit(out, dict(mode='probe', threads_requested=threads, threads_actual=actual_threads(name), k=k, n=n, form=name, **timing))


def run_share(out: str) -> None:
    """Step 0: the share of a real fit spent in the model call, and the Amdahl cap it implies."""
    from benchmarks.harness.runner import _fit_once
    from benchmarks.harness.workloads import WORKLOADS

    for name in SHARE_WORKLOADS:
        workload = WORKLOADS[name]()
        p0 = np.array([p.value for p in workload.native_parameters])
        t_eval, _ = time_call(model_call(workload, p0))
        for engine, kwargs in (('scipy', dict(fast=True, scipy=True)), ('lmfit', dict(fast=True))):
            elapsed, result = _fit_once(name, **kwargs)
            nfev = result['n_evaluations']
            # scipy's nfev excludes the finite-difference Jacobian calls (n_free per Jacobian, njev <= nfev: upper bound);
            # lmfit's MINPACK routine counts every call
            calls = nfev * (workload.n_free + 1) if engine == 'scipy' else nfev
            share = min(1.0, calls * t_eval / elapsed)
            emit(out, dict(mode='share', workload=name, engine=engine, t_eval_s=t_eval, nfev=nfev, n_free=workload.n_free,
                           model_calls=calls, fit_s=elapsed, share=share,
                           amdahl_cap=None if share >= 1.0 else 1.0 / (1.0 - share)))


def run_eval(out: str, threads: int | None) -> None:
    from benchmarks.spikes.d_compiled.forms import FORMS, actual_threads

    emit(out, dict(mode='system', threads_requested=threads, **system_snapshot()))

    for k in K_VALUES:
        p = truth(k)
        for n in N_VALUES:
            x = np.linspace(0.0, 1.0, n)
            for name, function in FORMS.items():
                if applicable(name, k, n):
                    timing = time_call_full(function, x, p)
                    emit(out, dict(mode='eval', threads_requested=threads, threads_actual=actual_threads(name), k=k, n=n,
                                   form=name, **timing))


def _data(k: int, n: int):
    from benchmarks.spikes.d_compiled.forms import FORMS

    x = np.linspace(0.0, 1.0, n)
    p_true = truth(k)
    rng = np.random.default_rng(1)
    y = FORMS['numpy_loop'](x, p_true) + rng.normal(scale=SIGMA, size=n)
    return x, y, p_true * (1.0 + 0.02 * rng.normal(size=p_true.size))


def _fit(function, x, y, start) -> dict:
    from scipy.optimize import least_squares

    t = time.perf_counter()
    result = least_squares(lambda p: (function(x, p) - y) / SIGMA, start, method='lm', max_nfev=max_nfev(start.size))
    return dict(time_s=time.perf_counter() - t, nfev=int(result.nfev), converged=bool(result.status > 0),
                chi2=float(np.sum(result.fun**2)), p=result.x.tolist())


def run_fit(out: str) -> None:
    from benchmarks.spikes.d_compiled.forms import FORMS, PILOT

    for k, n in FIT_CELLS:
        x, y, start = _data(k, n)
        cell = dict(mode='fit', k=k, n=n, n_params=start.size, max_nfev=max_nfev(start.size))
        pilot = _fit(FORMS[PILOT], x, y, start)
        if not pilot['converged']:
            emit(out, {**cell, 'form': PILOT, 'skipped': 'pilot fit did not converge within the cap; the problem is the cause', **pilot})
            continue
        reference = None
        for name in ('numpy_loop', *[f for f in FORMS if f != 'numpy_loop']):
            if not applicable(name, k, n):
                continue
            t_eval, _ = time_call(FORMS[name], x, start, budget=0.1, max_repeats=5)
            estimate = estimate_fit_seconds(t_eval, start.size)
            if estimate > FIT_BUDGET_S:
                emit(out, {**cell, 'form': name, 'skipped': f'estimated {estimate:.0f} s > budget {FIT_BUDGET_S:.0f} s'})
                continue
            print(f'{cell["k"]=} {cell["n"]=} {name}: upper-bound estimate {estimate:.0f} s', flush=True)
            row = pilot if name == PILOT else _fit(FORMS[name], x, y, start)
            if reference is None:
                reference = {**row, 'name': name}  # first form that ran (numpy_loop unless it was over budget)
            emit(out, {**cell, 'form': name, 'reference': reference['name'], 'unequal': check_equal(reference, row), **row})


def run_lmfit(out: str) -> None:
    """The same model through ``FastFitter`` (lmfit), with the same cap, budget and equality check."""
    from benchmarks.harness.workloads import _basis_model
    from benchmarks.spikes.d_compiled.forms import FORMS
    from easyscience._fast.fast_fitter import FastFitter

    for k, n in LMFIT_CELLS:
        x, y, start = _data(k, n)
        weights = np.full(n, 1.0 / SIGMA)
        reference = None
        for name in LMFIT_FORMS:
            t_eval, _ = time_call(FORMS[name], x, start, budget=0.1, max_repeats=5)
            estimate = estimate_fit_seconds(t_eval, start.size)
            cell = dict(mode='lmfit', k=k, n=n, form=name)
            if estimate > FIT_BUDGET_S:
                emit(out, {**cell, 'skipped': f'estimated {estimate:.0f} s > budget {FIT_BUDGET_S:.0f} s'})
                continue
            model = _basis_model(np.empty((1, start.size)), start, 0)
            fitter = FastFitter(model, lambda x, p, f=FORMS[name]: f(x, p), parameters=list(model._coefficients))
            fitter.max_evaluations = max_nfev(start.size) * (start.size + 1)  # lmfit counts every call, Jacobian ones too
            t = time.perf_counter()
            result = fitter.fit(x, y, weights=weights)
            row = dict(time_s=time.perf_counter() - t, nfev=int(result.n_evaluations), converged=bool(result.success),
                       chi2=float(result.chi2), p=[float(model_p.value) for model_p in model._coefficients])
            if reference is None:
                reference = {**row, 'name': name}
            emit(out, {**cell, 'reference': reference['name'], 'unequal': check_equal(reference, row), **row})


def cpus_for(threads: int, n_cpus: int | None = None) -> set[int]:
    """
    Logical CPUs to pin the process to: one per physical core first, then their hyper-threading siblings.

    Assumes the usual Linux numbering where siblings are adjacent (0 and 1 share a core), true on the development machine
    (checked with ``lscpu -e``). Scipp's thread pool, OpenMP and numba all follow the process's CPU mask.
    """
    n_cpus = n_cpus or os.cpu_count()
    order = list(range(0, n_cpus, 2)) + list(range(1, n_cpus, 2))
    return set(order[: max(1, min(threads, n_cpus))])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['probe', 'share', 'eval', 'fit', 'lmfit'])
    parser.add_argument('out')
    parser.add_argument('--threads', type=int, default=None, help='OpenMP / numba threads (default: all cores)')
    args = parser.parse_args()
    if args.threads is not None:  # must be set before numba / the OpenMP kernels start
        os.environ['OMP_NUM_THREADS'] = os.environ['NUMBA_NUM_THREADS'] = str(args.threads)
        os.sched_setaffinity(0, cpus_for(args.threads))  # Scipp has its own pool that ignores the variables above
    if args.mode in ('share', 'fit', 'lmfit'):
        emit(args.out, dict(mode='system', threads_requested=args.threads, **system_snapshot()))
    if args.mode == 'probe':
        run_probe(args.out, args.threads)
    elif args.mode == 'share':
        run_share(args.out)
    elif args.mode == 'eval':
        run_eval(args.out, args.threads)
    elif args.mode == 'fit':
        run_fit(args.out)
    else:
        run_lmfit(args.out)


if __name__ == '__main__':
    main()
