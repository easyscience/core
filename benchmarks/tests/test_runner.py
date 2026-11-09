import json

import numpy as np

import pytest
import subprocess
import sys

from benchmarks.harness.runner import run_workload

KEYS = {'name', 'repeats', 'times_s', 'median_s', 'spread_s', 'success', 'result', 'env'}


def test_run_workload_keys():
    out = run_workload('synthetic-10', repeats=2)
    assert KEYS <= set(out)
    assert {'p', 'chi2', 'n_evaluations'} == set(out['result'])
    assert {'python', 'numpy', 'scipp', 'easyscience_file', 'git_sha'} <= set(out['env'])


def test_repeat_count():
    assert len(run_workload('synthetic-10', repeats=2)['times_s']) == 2


def test_records_import_tree():
    out = run_workload('synthetic-10', repeats=1)
    assert out['env']['easyscience_file'].endswith('src/easyscience/__init__.py')


def test_multi_workload_runs():
    out = run_workload('multi-4', repeats=1)
    assert out['success'] and len(out['result']['p']) == 13


def test_cli_writes_json(tmp_path):
    target = tmp_path / 'out.json'
    subprocess.run(
        [sys.executable, '-m', 'benchmarks.harness.runner', 'synthetic-10', '--repeats', '1',
         '--out', str(target)],
        check=True,
    )
    assert json.loads(target.read_text())['name'] == 'synthetic-10'


def test_repeats_do_not_accumulate_registry():
    """Objects from earlier repeats must not stay alive: name generation is O(live objects)."""
    sizes = run_workload('synthetic-10', repeats=3)['registry_at_start']
    assert len(sizes) == 3 and len(set(sizes)) == 1


@pytest.mark.parametrize('name', ['synthetic-10', 'quadratic', 'gaussian', 'multi-4', 'qens-10'])
def test_fast_run_equals_legacy_run(name):
    from benchmarks.harness.compare import compare_results

    legacy = run_workload(name, repeats=1)
    fast = run_workload(name, repeats=1, fast=True)
    compare_results(legacy, fast)  # raises ResultMismatch if p, chi2 or n_evaluations differ
    assert fast['env']['fast'] is True and legacy['env']['fast'] is False


def test_fast_run_rejected_without_native_function():
    import pytest

    with pytest.raises(ValueError, match='native'):
        run_workload('dependent-10x100', repeats=1, fast=True)


@pytest.mark.parametrize(
    'name,expected',
    [('synthetic-10', True), ('quadratic', True), ('multi-4', True), ('dependent-10x100', True), ('qens-10', True)],
)
def test_legacy_fast_run_equals_stock_and_reports_decision(name, expected):
    from benchmarks.harness.compare import compare_results

    stock = run_workload(name, repeats=1)
    fast = run_workload(name, repeats=1, legacy_fast=True)
    compare_results(stock, fast)
    assert fast['env']['used_fast_path'] is expected


@pytest.mark.parametrize('name', ['synthetic-10', 'quadratic', 'gaussian', 'multi-4', 'qens-10'])
def test_scipy_run_agrees_with_stock_within_the_loose_gate(name):
    from benchmarks.harness.compare import compare_results

    stock = run_workload(name, repeats=1)
    got = run_workload(name, repeats=1, scipy=True)
    compare_results(stock, got, rtol=1e-4, check_evaluations=False)


def test_sparse_jacobian_run_agrees_with_the_plain_scipy_run():
    plain = run_workload('qens-10', repeats=1, fast=True, scipy=True)
    sparse = run_workload('qens-10', repeats=1, fast=True, scipy=True, sparse_jacobian=True)
    assert sparse['env']['sparse_jacobian'] is True and plain['env']['sparse_jacobian'] is False
    assert sparse['result']['chi2'] == pytest.approx(plain['result']['chi2'], rel=1e-6)
    np.testing.assert_allclose(sparse['result']['p'], plain['result']['p'], rtol=1e-4)


def test_sparse_jacobian_is_rejected_without_a_declared_pattern():
    with pytest.raises(ValueError, match='native_uses'):
        run_workload('synthetic-10', repeats=1, fast=True, scipy=True, sparse_jacobian=True)
