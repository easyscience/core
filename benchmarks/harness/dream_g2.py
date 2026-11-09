"""
Test G2: the stock DREAM path against ``FastDreamSampler`` on realistic multi-spectrum QENS fits (see ``benchmarks/PLAN-test-g2.md``).

    taskset -c 0 python -m benchmarks.harness.dream_g2 out.jsonl [--workloads qens-10 qens-40 qens-qtb-40] [--repeats 3]

Test G only sampled 3- and 10-parameter models without dependents. Here every spectrum of a Q (or Q x T x B) grid is one dataset and
the line widths are dependent parameters, so each stock evaluation pays the dependent cascade. The stock side is what the public
``Sampler`` does (``reshape_datasets`` + ``inject_x_multi`` + ``DreamSampler.run``, without its result trimming); the fast side is
``FastDreamSampler`` on the same flattened data with the native functions. Both start from the same numpy seed, so the draws should
agree closely; the speed-up is reported only when they do.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time

import numpy as np

from benchmarks.harness.workloads import WORKLOADS
from benchmarks.harness.workloads import Workload
from easyscience._fast.bumps_engine import FastDreamSampler
from easyscience.base_classes import EasyList
from easyscience.base_classes import ModelBase
from easyscience.fitting.reshaping import inject_x_multi
from easyscience.fitting.reshaping import reshape_datasets
from easyscience.fitting.samplers import DreamSampler

DEFAULT_WORKLOADS = ('qens-10', 'qens-40', 'qens-qtb-40')
POPULATION = 10  # BUMPS' default: ceil(10 * n_parameters) chains
MAX_MEAN_DIFF_SIGMA = 0.25  # the equality gate of Test G for draws


def n_chains(n_free: int, population: int = POPULATION) -> int:
    return math.ceil(population * n_free)


def build(workload: Workload, engine: str):
    """``(sampler, x, y, weights)`` for one engine; the data is the flattened one the public ``Sampler`` passes on."""
    x_fit, x_new, y_new, w_new, dims = reshape_datasets(workload.x, workload.y, workload.weights, False)
    fit_object = EasyList(*workload.obj, protected_types=ModelBase)
    if engine == 'stock':
        return DreamSampler(fit_object, inject_x_multi(workload.fit_function, x_new, dims)), x_fit, y_new, w_new
    natives = workload.native_fit_function

    def native_flat(_x, p):
        return np.concatenate([np.ravel(f(xi, p)) for f, xi in zip(natives, x_new)])

    return FastDreamSampler(fit_object, native_flat, parameters=workload.native_parameters), x_fit, y_new, w_new


def run_once(name: str, engine: str, seed: int, burn: int, sample_generations: int) -> tuple[float, np.ndarray]:
    """Seconds and draws (columns in the workload's native parameter order) of one run from a fresh workload."""
    workload = WORKLOADS[name]()
    sampler, x, y, weights = build(workload, engine)
    np.random.seed(seed)  # BUMPS DREAM draws from numpy's global random state
    start = time.perf_counter()
    result = sampler.run(x, y, weights, samples=n_chains(workload.n_free) * sample_generations, burn=burn, thin=1)
    seconds = time.perf_counter() - start
    names = list(result['param_names'])
    order = [names.index(p.unique_name) for p in workload.native_parameters]
    return seconds, np.asarray(result['draws'])[:, order]


def agreement(stock: np.ndarray, fast: np.ndarray) -> dict:
    """How closely two sets of draws agree: shapes, largest mean difference in pooled sigma, std ratios, identical entries."""
    if stock.shape != fast.shape:
        return dict(equal=False, reason=f'draw shapes differ: {stock.shape} against {fast.shape}')
    pooled = np.sqrt((stock.var(axis=0) + fast.var(axis=0)) / 2)
    pooled = np.where(pooled > 0, pooled, 1.0)
    mean_diff = float(np.max(np.abs(stock.mean(axis=0) - fast.mean(axis=0)) / pooled))
    std_ratio = fast.std(axis=0) / np.where(stock.std(axis=0) > 0, stock.std(axis=0), 1.0)
    return dict(
        equal=mean_diff <= MAX_MEAN_DIFF_SIGMA, max_mean_diff_sigma=mean_diff,
        std_ratio_min=float(std_ratio.min()), std_ratio_max=float(std_ratio.max()),
        identical_fraction=float(np.mean(np.isclose(stock, fast, rtol=1e-9, atol=0))),
    )


def _emit(out: str, row: dict) -> None:
    with open(out, 'a') as handle:
        handle.write(json.dumps(row) + '\n')
    print({k: row[k] for k in ('mode', 'workload', 'engine', 'repeat', 'seconds', 'speedup') if k in row}, flush=True)


def measure(out: str, names, repeats: int, burn: int, sample_generations: int) -> None:
    from benchmarks.spikes.d_compiled.run_d import system_snapshot

    _emit(out, dict(mode='system', **system_snapshot()))
    for engine in ('stock', 'fast'):  # compiles BUMPS' numba kernels outside the timings
        run_once('qens-10', engine, seed=99, burn=2, sample_generations=1)
    for name in names:
        times = {'stock': [], 'fast': []}
        agreements = []
        for repeat in range(repeats):  # one seed per repeat, shared by both engines
            draws = {}
            for engine in ('stock', 'fast'):
                seconds, draws[engine] = run_once(name, engine, repeat, burn, sample_generations)
                times[engine].append(seconds)
                _emit(out, dict(mode='run', workload=name, engine=engine, repeat=repeat, seconds=seconds, burn=burn,
                                sample_generations=sample_generations))
            agreements.append(agreement(draws['stock'], draws['fast']))
        equal = all(a['equal'] for a in agreements)
        stock, fast = statistics.median(times['stock']), statistics.median(times['fast'])
        row = dict(mode='summary', workload=name, repeats=repeats, stock_median_s=stock, fast_median_s=fast, equal=equal,
                   stock_spread_s=max(times['stock']) - min(times['stock']), fast_spread_s=max(times['fast']) - min(times['fast']),
                   agreement=agreements)
        if equal:  # a speed-up is only reported for results that agree
            row['speedup'] = stock / fast
        _emit(out, row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('--workloads', nargs='+', default=list(DEFAULT_WORKLOADS))
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--burn', type=int, default=10, help='burn-in generations (one generation = one draw per chain)')
    parser.add_argument('--sample-generations', type=int, default=10)
    args = parser.parse_args()
    measure(args.out, args.workloads, args.repeats, args.burn, args.sample_generations)


if __name__ == '__main__':
    main()
