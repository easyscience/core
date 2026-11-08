"""
Tests F and G: iminuit (Minuit2) and BUMPS engines against lmfit and the scipy engine, on single-dataset workloads.

    taskset -c 0 python -m benchmarks.harness.engines_fg fit out.jsonl [--repeats 5]     # one CPU: no thread effects
    taskset -c 0 python -m benchmarks.harness.engines_fg dream out.jsonl [--samples 5000]

Every row is one engine on one workload: median seconds over fresh workload objects, evaluations, chi2, and how far the fitted
values and errors are from stock lmfit (the reference). Different algorithms (iminuit, BUMPS amoeba) are expected to differ in
the last digits; the gate is chi2 rtol 1e-4 and values rtol 1e-3, errors are reported, not gated.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from benchmarks.harness.workloads import WORKLOADS
from benchmarks.harness.workloads import _grid_and_basis
from easyscience import Fitter
from easyscience._fast.bumps_engine import FastBumpsFitter
from easyscience._fast.bumps_engine import FastDreamSampler
from easyscience._fast.fast_fitter import FastFitter
from easyscience._fast.iminuit_engine import IminuitFitter
from easyscience._fast.scipy_engine import ScipyFitter
from easyscience.fitting.minimizers import Minimizers
from easyscience.fitting.samplers import DreamSampler

FIT_WORKLOADS = ('quadratic', 'gaussian', 'synthetic-10', 'synthetic-100', 'synthetic-1000')
CHI2_RTOL, VALUE_RTOL = 1e-4, 1e-3


def skip_reason(engine_name: str, n_free: int) -> str | None:
    """Combinations that are expected to take hours or not converge; recorded as skipped, not timed."""
    if engine_name == 'iminuit_numeric' and n_free >= 1000:
        return 'numeric gradient costs about 2n = 2000 cost calls per gradient'
    if engine_name.startswith('bumps_amoeba') and n_free > 10:
        return 'simplex does not converge with more than about 10 parameters'
    return None


def jacobian_for(workload):
    """Analytic model derivatives ``J(p) -> (N, n)`` in the order of ``native_parameters``, or ``None``."""
    x = workload.x
    if workload.name.startswith('synthetic'):
        basis = _grid_and_basis(workload.n_free, len(x))[1]
        return lambda p: basis
    if workload.name == 'quadratic':
        return lambda p: np.stack([x**2, x, np.ones_like(x)], axis=1)
    if workload.name == 'gaussian':

        def jacobian(p):
            a, m, s = p
            f = a * np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
            return np.stack([f / a, f * (x - m) / s**2, f * (((x - m) / s) ** 2 - 1) / s], axis=1)

        return jacobian
    return None


def _engines(workload):
    """``{name: callable(workload) -> FitResults}``, each building its own fitter on the (fresh) workload."""
    jacobian = jacobian_for(workload)

    def stock(method=None):
        def run(w):
            fitter = Fitter(w.obj, w.fit_function)
            if method is not None:
                fitter.switch_minimizer(method)
            return fitter.fit(w.x, w.y, weights=w.weights)

        return run

    def fast(cls, method=None, **fit_kwargs):
        def run(w):
            fitter = cls(w.obj, w.native_fit_function, parameters=w.native_parameters)
            if method is not None:
                fitter.switch_minimizer(method)
            return fitter.fit(w.x, w.y, weights=w.weights, **fit_kwargs)

        return run

    engines = {
        'lmfit_stock': stock(),
        'lmfit_fast': fast(FastFitter),
        'scipy_fast': fast(ScipyFitter),
        'iminuit_numeric': fast(IminuitFitter),
        'bumps_lm_stock': stock(Minimizers.Bumps_lm),
        'bumps_lm_fast': fast(FastBumpsFitter),
        'bumps_amoeba_stock': stock(Minimizers.Bumps),
        'bumps_amoeba_fast': fast(FastBumpsFitter, Minimizers.Bumps),
    }
    if jacobian is not None:
        engines['iminuit_analytic'] = lambda w: fast(IminuitFitter, engine_kwargs={'jacobian': jacobian_for(w)})(w)
    return engines


def _free_values_and_errors(workload):
    parameters = workload.native_parameters
    return (
        np.array([p.value for p in parameters]),
        np.array([np.nan if p.error is None else p.error for p in parameters]),
    )


def run_fit(out: str, repeats: int) -> None:
    for name in FIT_WORKLOADS:
        probe = WORKLOADS[name]()
        if probe.native_fit_function is None:
            continue
        reference = None
        for engine_name in _engines(probe):
            reason = skip_reason(engine_name, probe.n_free)
            if reason:
                with open(out, 'a') as handle:
                    handle.write(json.dumps(dict(workload=name, engine=engine_name, skipped=reason)) + '\n')
                continue
            times, last = [], None
            for _ in range(repeats):
                w = WORKLOADS[name]()
                run = _engines(w)[engine_name]
                t = time.perf_counter()
                result = run(w)
                times.append(time.perf_counter() - t)
                last = (w, result)
            w, result = last
            values, errors = _free_values_and_errors(w)
            if reference is None:  # lmfit_stock is first
                reference = dict(chi2=float(result.chi2), values=values, errors=errors)
            row = dict(
                workload=name, engine=engine_name, n_free=w.n_free, repeats=repeats,
                median_s=statistics.median(times), spread_s=max(times) - min(times),
                n_evaluations=int(result.n_evaluations), success=bool(result.success), chi2=float(result.chi2),
                chi2_rel_diff=abs(float(result.chi2) - reference['chi2']) / reference['chi2'],
                max_value_rel_diff=float(np.max(np.abs(values - reference['values']) / np.maximum(np.abs(reference['values']), 1e-12))),
                max_error_rel_diff=float(np.nanmax(np.abs(errors - reference['errors']) / reference['errors'])) if np.isfinite(errors).any() else None,
            )
            row['equal'] = row['chi2_rel_diff'] <= CHI2_RTOL and row['max_value_rel_diff'] <= VALUE_RTOL
            _emit(out, row)


def run_dream(out: str, samples: int, repeats: int) -> None:
    for name in ('quadratic', 'gaussian', 'synthetic-10'):
        for engine_name in ('dream_stock', 'dream_fast'):
            times, draws = [], None
            for repeat in range(repeats + 1):  # the first run compiles BUMPS' numba kernels and is not timed
                w = WORKLOADS[name]()
                if engine_name == 'dream_stock':
                    sampler = DreamSampler(w.obj, w.fit_function)
                else:
                    sampler = FastDreamSampler(w.obj, w.native_fit_function, parameters=w.native_parameters)
                t = time.perf_counter()
                result = sampler.run(w.x, w.y, w.weights, samples=samples, burn=200, thin=1)
                if repeat:
                    times.append(time.perf_counter() - t)
                draws = result['draws']
            _emit(out, dict(
                workload=name, engine=engine_name, n_free=w.n_free, samples=samples, repeats=repeats,
                median_s=statistics.median(times), spread_s=max(times) - min(times), n_draws=int(draws.shape[0]),
                draw_mean=[float(v) for v in draws.mean(axis=0)], draw_std=[float(v) for v in draws.std(axis=0)],
            ))


def _emit(out: str, row: dict) -> None:
    with open(out, 'a') as handle:
        handle.write(json.dumps(row) + '\n')
    print(row['workload'], row['engine'], f"{row['median_s']:.4g} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['fit', 'dream'])
    parser.add_argument('out')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--samples', type=int, default=5000)
    args = parser.parse_args()
    if args.mode == 'fit':
        run_fit(args.out, args.repeats)
    else:
        run_dream(args.out, args.samples, args.repeats)


if __name__ == '__main__':
    main()
