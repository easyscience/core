import json

import pytest

from benchmarks import run_all


def test_every_step_has_a_unique_name_and_a_pixi_command():
    steps = run_all.build_steps(base='../easyscience-core-develop')
    names = [s['name'] for s in steps]
    assert len(names) == len(set(names))
    assert all(s['cmd'][s['cmd'].index('pixi'):][:3] == ['pixi', 'run', '-e'] for s in steps)  # some steps are prefixed by taskset


def test_all_tests_are_covered_by_at_least_one_step():
    groups = {s['group'] for s in run_all.build_steps(base='b')}
    assert groups >= {'A', 'B', 'X', 'E', 'J', 'D', 'FG', 'G2', 'H', 'I'}


def test_compare_steps_pin_threads_and_save_raw_results():
    compare = [s for s in run_all.build_steps(base='b') if 'benchmarks.harness.compare' in s['cmd']]
    assert compare and all('--threads' in s['cmd'] and '--save' in s['cmd'] for s in compare)


def test_compare_steps_limit_the_cpus_from_outside_the_process():
    """Measured on 2026-11-09: with only in-process pinning, 22 of 23 threads of a '--threads 1' run still had all 12 CPUs."""
    for step in (s for s in run_all.build_steps(base='b') if 'benchmarks.harness.compare' in s['cmd']):
        threads = int(step['cmd'][step['cmd'].index('--threads') + 1])
        assert step['cmd'][:2] == ['taskset', '-c']
        listed = step['cmd'][2].split(',')
        assert len(listed) == threads and listed[0] == '0'


def test_only_and_skip_filters_select_by_group():
    steps = run_all.build_steps(base='b')
    assert {s['group'] for s in run_all.select(steps, only=['D', 'H'], skip=[])} == {'D', 'H'}  # naming a group runs it completely
    assert 'I' not in {s['group'] for s in run_all.select(steps, only=[], skip=['I'])}


def test_dry_run_runs_nothing_and_a_finished_step_is_skipped_on_resume(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run_all, 'require_wall_power', lambda: {'ok': True})
    monkeypatch.setattr(run_all, 'system_snapshot', lambda: {})  # the subprocess patch below would break the real one
    monkeypatch.setattr(run_all, '_run', lambda cmd, log, out: calls.append(cmd) or 0)
    steps = [dict(name='one', group='A', cmd=['pixi', 'run', '-e', 'x', 'true']), dict(name='two', group='A', cmd=['pixi', 'run', '-e', 'x', 'true'])]
    run_all.run_steps(steps, tmp_path, dry_run=True)
    assert calls == []
    run_all.run_steps(steps[:1], tmp_path, dry_run=False)
    assert len(calls) == 1 and (tmp_path / 'one.done').exists()
    run_all.run_steps(steps, tmp_path, dry_run=False)
    assert len(calls) == 2  # 'one' was skipped, 'two' ran
    snapshots = [json.loads(line) for line in (tmp_path / 'system.jsonl').read_text().splitlines()]
    assert {s['step'] for s in snapshots} >= {'one', 'two'}


def test_a_failing_step_stops_the_run_and_leaves_no_done_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, 'require_wall_power', lambda: {})
    monkeypatch.setattr(run_all, 'system_snapshot', lambda: {})
    monkeypatch.setattr(run_all, '_run', lambda cmd, log, out: 3)
    steps = [dict(name='bad', group='A', cmd=['pixi', 'run', '-e', 'x', 'false']), dict(name='next', group='A', cmd=['pixi', 'run', '-e', 'x', 'true'])]
    with pytest.raises(SystemExit):
        run_all.run_steps(steps, tmp_path, dry_run=False)
    assert not (tmp_path / 'bad.done').exists() and not (tmp_path / 'next.done').exists()


def test_thread_pinning_is_verified_by_probe_steps_and_openmp_runs_under_taskset():
    steps = {s['name']: s for s in run_all.build_steps(base='b')}
    assert {'d-probe_t1', 'd-probe_t6', 'd-probe_t12'} <= set(steps)
    openmp = steps['i-jacobian-openmp-cpus6']['cmd']
    assert openmp[:3] == ['taskset', '-c', '0,2,4,6,8,10'] and 'cython_exact_openmp' in openmp


def _quiet(monkeypatch):
    monkeypatch.setattr(run_all, 'require_wall_power', lambda: {})
    monkeypatch.setattr(run_all, 'system_snapshot', lambda: {})


def test_plan_and_current_step_are_published_for_the_dashboard(tmp_path, monkeypatch):
    _quiet(monkeypatch)
    seen = []
    monkeypatch.setattr(run_all, '_run', lambda cmd, log, out: seen.append(json.loads((out / 'current.json').read_text())['name']) or 0)
    run_all.run_steps([dict(name='one', group='A', cmd=['x'])], tmp_path, dry_run=False)
    assert seen == ['one'] and not (tmp_path / 'current.json').exists()
    assert json.loads((tmp_path / 'plan.json').read_text()) == [dict(name='one', group='A', expected_rows=None)]


def test_skip_request_kills_the_step_marks_it_skipped_and_goes_on(tmp_path, monkeypatch):
    _quiet(monkeypatch)
    (tmp_path / 'skip').write_text('')  # run_steps clears stale requests, so create it while the first step is "running"
    real = run_all._run
    state = {'n': 0}

    def fake_run(cmd, log, out):
        state['n'] += 1
        if state['n'] == 1:
            (out / 'skip').write_text('')
        return real(cmd, log, out)

    monkeypatch.setattr(run_all, '_run', fake_run)
    steps = [dict(name='long', group='A', cmd=['sleep', '60']), dict(name='next', group='A', cmd=['true'])]
    run_all.run_steps(steps, tmp_path, dry_run=False)
    assert (tmp_path / 'long.skipped').exists() and not (tmp_path / 'long.done').exists()
    assert (tmp_path / 'next.done').exists()


def test_stop_request_ends_the_run_after_killing_the_step(tmp_path, monkeypatch):
    _quiet(monkeypatch)
    real = run_all._run
    monkeypatch.setattr(run_all, '_run', lambda cmd, log, out: (out / 'stop').write_text('') or real(cmd, log, out))
    steps = [dict(name='long', group='A', cmd=['sleep', '60']), dict(name='next', group='A', cmd=['true'])]
    with pytest.raises(SystemExit):
        run_all.run_steps(steps, tmp_path, dry_run=False)
    assert not (tmp_path / 'next.done').exists()


def test_default_plan_is_the_qens_core_and_full_adds_the_rest():
    """Core: Tests A, J, B, X and the scipy variants on QENS at one CPU, plus the lmfit overhead on QENS (developer, 2026-11-09)."""
    steps = run_all.build_steps(base='b')
    core = run_all.select(steps, only=[], skip=[])
    names = [s['name'] for s in core]
    compare = [n for n in names if n.startswith('compare-')]
    assert compare and all('qens' in n and n.endswith('-t1') for n in compare)
    assert len(compare) == 5 * 3  # B, X, B-scipy, X-scipy, J on the three QENS workloads
    assert not any(n.startswith(('compare-E-', 'd-', 'i-', 'fg-', 'g2-', 'h-')) for n in names)
    assert {s['group'] for s in core} == {'A', 'B', 'X', 'J', 'C'}
    assert len(run_all.select(steps, only=[], skip=[], full=True)) == len(steps)
    assert {s['name'] for s in run_all.select(steps, only=['G2'], skip=[])} == {'g2-dream'}  # a named group still runs completely


def test_test_k_steps_exist_but_are_not_in_the_default_plan():
    steps = run_all.build_steps(base='b')
    names = [s['name'] for s in steps if s['group'] == 'K']
    assert names == ['compare-K-qens-10-t1', 'compare-K-qens-40-t1', 'compare-K-qens-qtb-40-t1']
    assert not {s['name'] for s in run_all.select(steps, only=[], skip=[])} & set(names)
