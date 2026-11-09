import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from benchmarks import dashboard


def _write_run(out):
    plan = [dict(name=n, group='A') for n in ('one', 'two', 'three', 'four', 'five')]
    (out / 'plan.json').write_text(json.dumps(plan))
    (out / 'one.done').touch()
    (out / 'two.skipped').touch()
    (out / 'three.log').write_text('line 1\nline 2\n')
    (out / 'three.jsonl').write_text('{"a": 1}\n{"a": 2}\n')
    (out / 'current.json').write_text(json.dumps(dict(name='three', started=100.0)))
    (out / 'system.jsonl').write_text(json.dumps(dict(step='one', seconds=12.5)) + '\n' + json.dumps(dict(step='four', seconds=1.0)) + '\n')


def test_state_reports_each_step_status_the_running_log_and_rows(tmp_path):
    _write_run(tmp_path)
    state = dashboard.read_state(tmp_path, now=160.0)
    status = {s['name']: s['status'] for s in state['steps']}
    assert status == dict(one='done', two='skipped', three='running', four='failed', five='pending')
    assert state['running']['name'] == 'three' and state['running']['elapsed'] == 60.0
    assert 'line 2' in state['running']['log_tail']
    three = next(s for s in state['steps'] if s['name'] == 'three')
    assert three['rows'] == 2 and three['last_row'] == '{"a": 2}'
    assert state['counts']['done'] == 1 and state['finished_seconds'] == 13.5


def test_state_of_an_empty_directory_is_empty(tmp_path):
    state = dashboard.read_state(tmp_path)
    assert state['steps'] == [] and state['running'] is None


def test_finished_comparison_shows_speedup_and_verdict(tmp_path):
    (tmp_path / 'plan.json').write_text(json.dumps([dict(name='cmp', group='B')]))
    (tmp_path / 'cmp.done').touch()
    side = lambda m: dict(median_s=m, times_s=[m * 0.99, m, m * 1.01])  # noqa: E731
    (tmp_path / 'cmp.json').write_text(json.dumps(dict(base=side(2.0), head=side(1.0))))
    step = dashboard.read_state(tmp_path)['steps'][0]
    assert step['speedup'] == 2.0 and step['verdict'] == 'head faster'


def test_control_requests_need_the_token_and_write_the_flag_file(tmp_path):
    monitor = dashboard.Monitor(tmp_path)
    server = ThreadingHTTPServer(('127.0.0.1', 0), dashboard.make_handler(tmp_path, monitor, 'secret'))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{server.server_address[1]}'
    try:
        refused = urllib.request.Request(base + '/api/skip', method='POST')
        try:
            urllib.request.urlopen(refused)
            raise AssertionError('request without token was accepted')
        except urllib.error.HTTPError as error:
            assert error.code == 403 and not (tmp_path / 'skip').exists()
        accepted = urllib.request.Request(base + '/api/skip', method='POST', headers={'X-Token': 'secret'})
        assert urllib.request.urlopen(accepted).read() == b'ok' and (tmp_path / 'skip').exists()
        page = urllib.request.urlopen(base + '/').read().decode()
        assert 'secret' in page and '__TOKEN__' not in page
        assert 'steps' in json.loads(urllib.request.urlopen(base + '/api/state').read())
    finally:
        server.shutdown()


def test_requests_for_another_host_name_or_origin_are_refused(tmp_path):
    server = ThreadingHTTPServer(('127.0.0.1', 0), dashboard.make_handler(tmp_path, dashboard.Monitor(tmp_path), 'secret'))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def status(path, method='GET', **headers):
        request = urllib.request.Request(f'http://127.0.0.1:{port}{path}', method=method, headers=headers)
        try:
            return urllib.request.urlopen(request).status
        except urllib.error.HTTPError as error:
            return error.code

    try:
        assert status('/api/state') == 200
        assert status('/', Host=f'evil.example:{port}') == 403  # rebinding: the browser sends the attacker's name
        assert status('/api/state', Host=f'evil.example:{port}') == 403
        assert status('/api/skip', 'POST', **{'X-Token': 'secret', 'Origin': 'http://evil.example'}) == 403
        assert not (tmp_path / 'skip').exists()
        assert status('/api/skip', 'POST', **{'X-Token': 'secret', 'Origin': f'http://127.0.0.1:{port}'}) == 200
    finally:
        server.shutdown()


def test_dashboard_needs_nothing_beyond_the_standard_library(tmp_path):
    """Run with NumPy made unimportable: the dashboard is started with whatever ``python`` the user has."""
    import subprocess
    import sys

    (tmp_path / 'plan.json').write_text(json.dumps([dict(name='cmp', group='B')]))
    (tmp_path / 'cmp.done').touch()
    side = dict(median_s=1.0, times_s=[1.0])
    (tmp_path / 'cmp.json').write_text(json.dumps(dict(base=side, head=side)))
    code = ("import sys, pathlib; sys.modules['numpy'] = None\n"
            "from benchmarks import dashboard\n"
            f"print(dashboard.read_state(pathlib.Path({str(tmp_path)!r}))['steps'][0]['verdict'])")
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=str(dashboard.Path(__file__).parents[2]))
    assert result.stdout.strip() == 'indistinguishable', result.stderr


def _finished_run(directory, seconds_by_step):
    directory.mkdir()
    (directory / 'system.jsonl').write_text(''.join(json.dumps(dict(step=n, seconds=s, outcome=0)) + '\n' for n, s in seconds_by_step.items()))


def test_history_comes_from_sibling_runs_newest_first_and_ignores_failed_steps(tmp_path):
    old, new, now = tmp_path / 'old', tmp_path / 'new', tmp_path / 'now'
    _finished_run(old, dict(a=10.0, b=20.0))
    _finished_run(new, dict(a=12.0))
    (new / 'system.jsonl').write_text((new / 'system.jsonl').read_text() + json.dumps(dict(step='c', seconds=5.0, outcome=3)) + '\n')
    import os
    os.utime(old, (1, 1))  # older
    now.mkdir()
    assert dashboard.load_history(now) == dict(a=12.0, b=20.0)  # newest run wins; the failed step c is not a time to expect


def test_eta_uses_history_then_group_means_and_flags_an_overdue_step(tmp_path):
    plan = [dict(name=n, group='A') for n in ('done1', 'running1', 'pending1', 'pending2')] + [dict(name='other', group='Z')]
    (tmp_path / 'plan.json').write_text(json.dumps(plan))
    (tmp_path / 'done1.done').touch()
    (tmp_path / 'system.jsonl').write_text(json.dumps(dict(step='done1', seconds=100.0)) + '\n')
    (tmp_path / 'current.json').write_text(json.dumps(dict(name='running1', started=0.0)))
    state = dashboard.read_state(tmp_path, now=300.0, history=dict(running1=100.0, pending1=50.0))
    assert state['running']['expected_s'] == 100.0 and state['running']['overdue']  # 300 s elapsed against 100 s expected
    by_name = {s['name']: s for s in state['steps']}
    assert by_name['pending1']['expected_basis'] == 'earlier run'
    assert by_name['pending2']['expected_s'] == 100.0 and 'rough' in by_name['pending2']['expected_basis']  # mean of group A's finished step
    assert by_name['other']['expected_s'] is None
    assert state['eta']['seconds'] == 0.0 + 50.0 + 100.0 and state['eta']['steps_without_estimate'] == 1  # overdue step adds 0 left


def test_a_step_that_announces_its_rows_gets_an_in_step_estimate(tmp_path):
    (tmp_path / 'plan.json').write_text(json.dumps([dict(name='g', group='G2', expected_rows=10)]))
    (tmp_path / 'current.json').write_text(json.dumps(dict(name='g', started=0.0)))
    (tmp_path / 'g.jsonl').write_text('{}\n' * 4)
    running = dashboard.read_state(tmp_path, now=200.0)['running']
    assert running['progress'] == 0.4 and running['eta_s'] == 300.0  # 200 s for 40% -> 300 s left
