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
