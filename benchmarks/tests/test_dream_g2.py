import json

import numpy as np
import pytest

from benchmarks.harness import dream_g2
from benchmarks.harness.workloads import WORKLOADS
from easyscience import global_object


@pytest.fixture(autouse=True)
def _clean():
    global_object.registry.clear()


@pytest.mark.parametrize('name', ['qens-10', 'qens-qtb-40'])
def test_both_engines_see_the_same_likelihood(name):
    """The stock flattened model and the native flattened one must give the same nllf at random points."""
    from easyscience.fitting.minimizers.bumps_utils import build_curve_problem
    from easyscience.fitting.minimizers.bumps_utils.problem import parameter_names

    workload = WORKLOADS[name]()
    problems = {}
    for engine in ('stock', 'fast'):
        sampler, x, y, weights = dream_g2.build(workload, engine)
        problems[engine] = build_curve_problem(sampler, x, y, weights)[0]
    native_names = [p.unique_name for p in workload.native_parameters]
    start = np.array([p.value for p in workload.native_parameters])
    rng = np.random.default_rng(0)
    for _ in range(3):
        point = dict(zip(native_names, start * rng.uniform(0.9, 1.1, size=start.size)))
        values = {}
        for engine, problem in problems.items():
            problem.setp(np.array([point[n] for n in parameter_names(problem)]))
            values[engine] = problem.nllf()
        assert values['fast'] == pytest.approx(values['stock'], rel=1e-9)


def test_agreement_accepts_equal_draws_and_rejects_shifted_ones():
    draws = np.random.default_rng(0).normal(size=(500, 3))
    assert dream_g2.agreement(draws, draws.copy())['equal']
    assert dream_g2.agreement(draws, draws.copy())['identical_fraction'] == 1.0
    assert not dream_g2.agreement(draws, draws + 1.0)['equal']
    assert not dream_g2.agreement(draws, draws[:-1])['equal']


def test_a_tiny_run_gives_draws_in_native_order_that_agree_between_engines():
    seconds_stock, stock = dream_g2.run_once('qens-10', 'stock', seed=0, burn=2, sample_generations=1)
    seconds_fast, fast = dream_g2.run_once('qens-10', 'fast', seed=0, burn=2, sample_generations=1)
    assert stock.shape == fast.shape and stock.shape[1] == 13 and seconds_stock > 0 and seconds_fast > 0
    assert dream_g2.agreement(stock, fast)['max_mean_diff_sigma'] < 1.0  # two generations: only order and scale are checked


def test_measure_writes_run_rows_then_a_summary_with_speedup_only_when_equal(tmp_path, monkeypatch):
    monkeypatch.setattr(dream_g2, 'run_once', lambda name, engine, seed, burn, sample_generations: (2.0 if engine == 'stock' else 1.0, np.ones((4, 2)) * (seed + 1)))
    monkeypatch.setattr(dream_g2, 'n_chains', lambda n, population=10: 1)
    out = tmp_path / 'g2.jsonl'
    dream_g2.measure(str(out), ['qens-10'], repeats=2, burn=1, sample_generations=1)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r['mode'] for r in rows] == ['system'] + ['run'] * 4 + ['summary']
    assert rows[-1]['equal'] and rows[-1]['speedup'] == 2.0
