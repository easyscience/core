import copy

import pytest

from benchmarks.harness.compare import ResultMismatch
from benchmarks.harness.compare import compare_results


def _result(median=2.0, p=(1.0, 2.0), chi2=10.0, n_evaluations=30, success=True):
    return {
        'name': 'x', 'median_s': median, 'spread_s': 0.1, 'success': success,
        'result': {'p': list(p), 'chi2': chi2, 'n_evaluations': n_evaluations},
    }


def test_equal_results_give_speedup():
    out = compare_results(_result(median=2.0), _result(median=1.0))
    assert out['speedup'] == 2.0
    assert out['base_median_s'] == 2.0 and out['head_median_s'] == 1.0


def test_chi2_mismatch_raises():
    with pytest.raises(ResultMismatch, match='chi2'):
        compare_results(_result(), _result(chi2=11.0))


def test_p_mismatch_raises():
    with pytest.raises(ResultMismatch, match='p'):
        compare_results(_result(), _result(p=(1.0, 2.5)))


def test_n_evaluations_mismatch_raises():
    with pytest.raises(ResultMismatch, match='n_evaluations'):
        compare_results(_result(), _result(n_evaluations=31))


def test_failed_fit_raises():
    with pytest.raises(ResultMismatch, match='success'):
        compare_results(_result(), _result(success=False))


def test_tolerance_is_respected():
    head = copy.deepcopy(_result())
    head['result']['chi2'] = 10.0 * (1 + 1e-9)
    assert compare_results(_result(), head, rtol=1e-6)['speedup'] == 1.0


from benchmarks.harness import compare as compare_module
from benchmarks.harness.compare import merge_runs
from benchmarks.harness.compare import verdict


def _timed(times):
    out = _result(median=sorted(times)[len(times) // 2])
    out['times_s'] = list(times)
    return out


def test_verdict_overlapping_ranges_is_indistinguishable():
    assert verdict(_timed([1.0, 1.2, 1.4]), _timed([1.3, 1.5, 1.7])) == 'indistinguishable'


def test_verdict_separated_ranges():
    assert verdict(_timed([2.0, 2.1, 2.2]), _timed([1.0, 1.1, 1.2])) == 'head faster'
    assert verdict(_timed([1.0, 1.1, 1.2]), _timed([2.0, 2.1, 2.2])) == 'head slower'


def test_merge_runs_concatenates_times_and_keeps_first_result():
    merged = merge_runs([_timed([1.0, 3.0]), _timed([2.0, 4.0])])
    assert merged['times_s'] == [1.0, 3.0, 2.0, 4.0]
    assert merged['median_s'] == 2.5 and merged['spread_s'] == 3.0
    assert merged['result'] == _result()['result']


def test_interleaved_runs_alternate_trees(monkeypatch, tmp_path):
    calls = []

    def fake(tree, name, repeats, fast=False, legacy_fast=False, scipy=False, legacy_scipy=False, fast_names=False, threads=None, fast_parameter=False, sparse_jacobian=False):
        calls.append(str(tree))
        return _timed([1.0, 1.0])

    monkeypatch.setattr(compare_module, 'run_in_tree', fake)
    compare_module.interleaved_runs(tmp_path / 'base', tmp_path / 'head', 'x', repeats=2, rounds=3)
    assert [c.rsplit('/', 1)[1] for c in calls] == ['base', 'head'] * 3


def test_check_evaluations_can_be_switched_off():
    base, head = _result(), _result()
    head['result']['n_evaluations'] += 5
    with pytest.raises(ResultMismatch):
        compare_results(base, head)
    compare_results(base, head, check_evaluations=False)


def test_threads_option_reaches_both_trees(monkeypatch, tmp_path):
    seen = []

    def fake(tree, name, repeats, fast=False, legacy_fast=False, scipy=False, legacy_scipy=False, fast_names=False, threads=None, fast_parameter=False, sparse_jacobian=False):
        seen.append(threads)
        return _timed([1.0, 1.0])

    monkeypatch.setattr(compare_module, 'run_in_tree', fake)
    compare_module.interleaved_runs(tmp_path / 'base', tmp_path / 'head', 'x', repeats=2, rounds=2, threads=6)
    assert seen == [6, 6, 6, 6]


def test_sparse_jacobian_option_reaches_the_head_only(monkeypatch, tmp_path):
    seen = []

    def fake(tree, name, repeats, fast=False, legacy_fast=False, scipy=False, legacy_scipy=False, fast_names=False, threads=None, fast_parameter=False, sparse_jacobian=False):
        seen.append((tree.name, sparse_jacobian))
        return _timed([1.0, 1.0])

    monkeypatch.setattr(compare_module, 'run_in_tree', fake)
    compare_module.interleaved_runs(tmp_path / 'base', tmp_path / 'head', 'x', repeats=2, rounds=1, head_sparse_jacobian=True)
    assert seen == [('base', False), ('head', True)]
