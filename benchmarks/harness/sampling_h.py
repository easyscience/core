"""
Test H: PyMC and Dynesty against the BUMPS DREAM sampler, as time to a fixed posterior accuracy (see ``benchmarks/PLAN-test-h.md``).

    taskset -c 0 python -m benchmarks.harness.sampling_h out.jsonl [--workloads quadratic synthetic-10 gaussian] [--seeds 3]

For each workload and backend the budget (DREAM and PyMC: draws; Dynesty: live points) doubles until the posterior mean is within 0.1
sigma and the standard deviation within 10% of the reference in at least two of the seeds. The row of the first budget that does so
is the time to accuracy. Run it in ``sampling-spike-env`` (PyMC and Dynesty are not in the other environments).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from dataclasses import field

import numpy as np

from benchmarks.harness.posterior import accuracy
from benchmarks.harness.posterior import effective_sample_size
from benchmarks.harness.posterior import kish_effective_sample_size
from benchmarks.harness.posterior import linear_design
from benchmarks.harness.posterior import linear_posterior
from benchmarks.harness.workloads import WORKLOADS
from benchmarks.harness.workloads import Workload

BACKENDS = ('dream_stock', 'dream_fast', 'dynesty', 'pymc')
MAX_MEAN_ERROR_SIGMA, STD_RATIO_RANGE = 0.1, (0.9, 1.1)
BOX_SIGMAS = 20.0  # half width of the prior box for parameters with an infinite bound
BUDGETS = {  # doubling ladders; a pass at the first rung is only an upper bound on the time to accuracy (row field `first_rung`)
    'dream_stock': [1000 * 2**k for k in range(8)],
    'dream_fast': [1000 * 2**k for k in range(8)],
    'dynesty': [50 * 2**k for k in range(6)],
    'pymc': [500 * 2**k for k in range(9)],
}
DREAM_BURN = 200  # generations


@dataclass
class Problem:
    """A workload prepared for sampling: log-likelihood, prior box and the reference posterior (``mean``, ``std``)."""

    name: str
    workload: Workload
    box_low: np.ndarray
    box_high: np.ndarray
    mean: np.ndarray | None
    std: np.ndarray | None
    reference_kind: str
    calls: int = 0
    reference_note: dict = field(default_factory=dict)

    def native(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        """The workload's native model, counting its calls."""
        self.calls += 1
        return self.workload.native_fit_function(x, p)

    def log_likelihood(self, p: np.ndarray) -> float:
        w = self.workload
        return -0.5 * float(np.sum(((self.native(w.x, p) - w.y) * w.weights) ** 2))

    @property
    def start(self) -> np.ndarray:
        values = np.array([q.value for q in self.workload.native_parameters], dtype=float)
        return np.clip(values, self.box_low, self.box_high)


@dataclass
class Run:
    samples: np.ndarray  # (draws, parameters) in the order of the workload's native parameters
    weights: np.ndarray | None
    seconds: float
    calls: int | None
    ess: float | None
    extra: dict = field(default_factory=dict)


def meets_criterion(acc: dict) -> bool:
    return (
        acc['max_mean_error_sigma'] <= MAX_MEAN_ERROR_SIGMA
        and acc['std_ratio_min'] >= STD_RATIO_RANGE[0]
        and acc['std_ratio_max'] <= STD_RATIO_RANGE[1]
    )


def prepare(name: str) -> Problem:
    """
    Build the problem. Linear workloads get the exact posterior; others get ``reference_kind='pending'`` until
    :func:`set_long_run_reference` is called (it takes minutes, so it is not done here).
    """
    workload = WORKLOADS[name]()
    low = np.array([p.min for p in workload.native_parameters], dtype=float)
    high = np.array([p.max for p in workload.native_parameters], dtype=float)
    mean = std = None
    kind = 'pending'
    if name == 'quadratic' or name.startswith('synthetic'):
        mean, covariance = linear_posterior(linear_design(workload), workload.y, workload.weights)
        std, kind = np.sqrt(np.diag(covariance)), 'exact'
        infinite = ~np.isfinite(low) | ~np.isfinite(high)
        low = np.where(infinite, mean - BOX_SIGMAS * std, low)
        high = np.where(infinite, mean + BOX_SIGMAS * std, high)
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        raise ValueError(f'{name}: infinite bounds on a workload without an exact posterior; a prior box is needed.')
    return Problem(name, workload, low, high, mean, std, kind)


def set_long_run_reference(problem: Problem, dream_samples: int = 200_000, nlive: int = 2000) -> None:
    """Reference for a nonlinear workload: mean of a long DREAM run and a long Dynesty run; their disagreement is recorded."""
    dream = run_backend('dream_fast', problem, dream_samples, seed=12345)
    nested = run_backend('dynesty', problem, nlive, seed=12345)
    results = []
    for run in (dream, nested):
        weights = np.ones(len(run.samples)) if run.weights is None else run.weights
        weights = weights / weights.sum()
        mean = weights @ run.samples
        results.append((mean, np.sqrt(weights @ (run.samples - mean) ** 2)))
    (mean_a, std_a), (mean_b, std_b) = results
    problem.mean, problem.std = (mean_a + mean_b) / 2, (std_a + std_b) / 2
    problem.reference_kind = 'long_run(dream_fast + dynesty)'
    problem.reference_note = dict(
        max_mean_difference_sigma=float(np.max(np.abs(mean_a - mean_b) / problem.std)),
        std_ratio_range=[float(np.min(std_a / std_b)), float(np.max(std_a / std_b))],
    )


def _dream(problem: Problem, budget: int, seed: int, fast: bool) -> Run:
    from easyscience.fitting.samplers import DreamSampler

    w = problem.workload
    if fast:
        from easyscience._fast.bumps_engine import FastDreamSampler

        sampler = FastDreamSampler(w.obj, problem.native, parameters=w.native_parameters)
    else:
        sampler = DreamSampler(w.obj, w.fit_function)
    np.random.seed(seed)  # BUMPS DREAM draws from numpy's global random state
    problem.calls = 0
    start = time.perf_counter()
    result = sampler.run(w.x, w.y, w.weights, samples=budget, burn=DREAM_BURN, thin=1)
    seconds = time.perf_counter() - start
    names = result['param_names']
    order = [names.index(p.unique_name) for p in w.native_parameters]
    return Run(np.asarray(result['draws'])[:, order], None, seconds, problem.calls if fast else None, None)


def _dynesty(problem: Problem, nlive: int, seed: int) -> Run:
    import dynesty

    span = problem.box_high - problem.box_low
    problem.calls = 0
    start = time.perf_counter()
    sampler = dynesty.NestedSampler(
        problem.log_likelihood, lambda u: problem.box_low + u * span, len(span), nlive=nlive, sample='auto',
        rstate=np.random.default_rng(seed),
    )
    sampler.run_nested(print_progress=False)
    seconds = time.perf_counter() - start
    result = sampler.results
    weights = np.exp(result.logwt - result.logz[-1])
    return Run(
        np.asarray(result.samples), weights, seconds, problem.calls, kish_effective_sample_size(weights),
        dict(logz=float(result.logz[-1]), logzerr=float(result.logzerr[-1])),
    )


def _pymc(problem: Problem, draws: int, seed: int) -> Run:
    import pymc as pm
    import pytensor.tensor as pt
    from pytensor.graph.basic import Apply
    from pytensor.graph.op import Op

    class BlackBoxLikelihood(Op):
        def make_node(self, p):
            return Apply(self, [pt.as_tensor_variable(p)], [pt.dscalar()])

        def perform(self, node, inputs, outputs):
            outputs[0][0] = np.asarray(problem.log_likelihood(inputs[0]))

    likelihood = BlackBoxLikelihood()
    problem.calls = 0
    start = time.perf_counter()
    with pm.Model():
        p = pm.Uniform('p', lower=problem.box_low, upper=problem.box_high, shape=len(problem.box_low))
        pm.Potential('likelihood', likelihood(p))
        idata = pm.sample(
            draws=draws, tune=draws, chains=1, cores=1, step=pm.DEMetropolisZ(), initvals={'p': problem.start},
            progressbar=False, random_seed=seed, compute_convergence_checks=False,
        )
    seconds = time.perf_counter() - start
    samples = idata.posterior['p'].values.reshape(-1, len(problem.box_low))
    return Run(samples, None, seconds, problem.calls, float(np.min(effective_sample_size(samples))))


def run_backend(backend: str, problem: Problem, budget: int, seed: int) -> Run:
    """One run: ``budget`` is draws (DREAM, PyMC) or live points (Dynesty)."""
    if backend == 'dream_stock':
        return _dream(problem, budget, seed, fast=False)
    if backend == 'dream_fast':
        return _dream(problem, budget, seed, fast=True)
    if backend == 'dynesty':
        return _dynesty(problem, budget, seed)
    if backend == 'pymc':
        return _pymc(problem, budget, seed)
    raise ValueError(f'Unknown backend {backend!r}; choose from {BACKENDS}.')


def search(problem: Problem, backend: str, seeds: int, out: str) -> None:
    """Double the budget until at least two seeds meet the criterion; one row per budget tried."""
    for budget in BUDGETS[backend]:
        runs = [run_backend(backend, problem, budget, seed) for seed in range(seeds)]
        accs = [accuracy(r.samples, problem.mean, problem.std, r.weights) for r in runs]
        passes = sum(meets_criterion(a) for a in accs)
        median = statistics.median
        row = dict(
            mode='search', workload=problem.name, backend=backend, budget=budget, seeds=seeds, passes=passes,
            reached=passes >= 2, first_rung=budget == BUDGETS[backend][0], reference_kind=problem.reference_kind, median_s=median(r.seconds for r in runs),
            spread_s=max(r.seconds for r in runs) - min(r.seconds for r in runs),
            median_calls=None if runs[0].calls is None else median(r.calls for r in runs),
            median_ess=None if runs[0].ess is None else median(r.ess for r in runs),
            max_mean_error_sigma=median(a['max_mean_error_sigma'] for a in accs),
            std_ratio_min=median(a['std_ratio_min'] for a in accs), std_ratio_max=median(a['std_ratio_max'] for a in accs),
            logz=None if 'logz' not in runs[0].extra else median(r.extra['logz'] for r in runs),
        )
        _emit(out, row)
        if row['reached']:
            return


def _emit(out: str, row: dict) -> None:
    with open(out, 'a') as handle:
        handle.write(json.dumps(row) + '\n')
    print(row.get('workload'), row.get('backend'), row.get('budget'), f"{row.get('median_s', 0):.3g} s", row.get('reached'), flush=True)


def main() -> None:
    from benchmarks.spikes.d_compiled.run_d import system_snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('--workloads', nargs='+', default=['quadratic', 'synthetic-10', 'gaussian'])
    parser.add_argument('--backends', nargs='+', default=list(BACKENDS))
    parser.add_argument('--seeds', type=int, default=3)
    args = parser.parse_args()
    _emit(args.out, dict(mode='system', **system_snapshot()))
    warm = prepare('quadratic')  # compiles BUMPS' numba kernels and builds the PyMC machinery once, outside the timings
    for backend in args.backends:
        run_backend(backend, warm, 400 if backend != 'dynesty' else 30, seed=99)
    for name in args.workloads:
        problem = prepare(name)
        if problem.reference_kind == 'pending':
            set_long_run_reference(problem)
        _emit(args.out, dict(mode='reference', workload=name, kind=problem.reference_kind, mean=problem.mean.tolist(),
                             std=problem.std.tolist(), **problem.reference_note))
        for backend in args.backends:
            search(problem, backend, args.seeds, args.out)


if __name__ == '__main__':
    main()
