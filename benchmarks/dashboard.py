"""
Live view of a ``run_all`` directory in the browser (local only, no dependencies beyond the standard library).

    python -m benchmarks.dashboard benchmarks/results/full-rerun-2026-11-09 [--port 8765]
    python -m benchmarks.dashboard --demo        # a fake run plays in a temporary directory: try the page without run_all

Run it from the repository root (``-m benchmarks...`` needs it) and give the real directory name, not a placeholder.

Shows every step with its status, the running step's log tail and rows, and the machine state over time (CPU frequency, load,
AC power, governor), because a timing is only worth keeping while the machine stays in the state the run was meant for. Two
buttons write the control files ``run_all`` polls: skip the running step, or stop the run. The page asks for a token printed
at start-up, so a web page on another site cannot press them.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import webbrowser
import hmac
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from benchmarks.harness.system_state import system_snapshot
from benchmarks.harness.verdict import verdict

PAGE = Path(__file__).with_name('dashboard.html')
LOG_TAIL_BYTES, ROW_CHARS, HISTORY_SECONDS, SAMPLE_SECONDS = 4000, 400, 3 * 3600, 5


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _lines(path: Path) -> list[str]:
    try:
        return [line for line in path.read_text().splitlines() if line.strip()]
    except OSError:
        return []


def _summary(out: Path, name: str) -> dict:
    """Rows written so far by a step and, for a finished A/B comparison, its speed-up and verdict."""
    result = {}
    rows = _lines(out / f'{name}.jsonl')
    if rows:
        result.update(rows=len(rows), last_row=rows[-1][:ROW_CHARS])
    saved = _read_json(out / f'{name}.json')
    if isinstance(saved, dict) and 'base' in saved and 'head' in saved:
        result.update(speedup=saved['base']['median_s'] / saved['head']['median_s'], verdict=verdict(saved['base'], saved['head']))
    return result


def load_history(out: Path, directories: list[Path] | None = None) -> dict[str, float]:
    """
    Seconds each step took in earlier runs: the newest run (by directory time) that finished the step wins. Without explicit
    ``directories`` the sibling run directories of ``out`` are searched.
    """
    if directories is None:
        directories = sorted((d for d in out.parent.iterdir() if d.is_dir() and d != out and (d / 'system.jsonl').exists()),
                             key=lambda d: d.stat().st_mtime, reverse=True) if out.parent.exists() else []
    seconds: dict[str, float] = {}
    for directory in directories:
        for line in _lines(directory / 'system.jsonl'):
            row = json.loads(line)
            if row.get('outcome', row.get('returncode')) == 0 and row['step'] not in seconds:
                seconds[row['step']] = row['seconds']
    return seconds


def _expected(steps: list[dict], history: dict[str, float]) -> None:
    """Add ``expected_s`` and ``expected_basis`` to each step: its time in an earlier run, else the mean of this run's finished steps of the group."""
    finished = {}
    for step in steps:
        if step['status'] == 'done' and step['seconds']:
            finished.setdefault(step['group'], []).append(step['seconds'])
    for step in steps:
        if step['name'] in history:
            step['expected_s'], step['expected_basis'] = history[step['name']], 'earlier run'
        elif step['group'] in finished:
            step['expected_s'], step['expected_basis'] = sum(finished[step['group']]) / len(finished[step['group']]), 'group mean (rough)'
        else:
            step['expected_s'] = step['expected_basis'] = None


def read_state(out: Path, now: float | None = None, history: dict[str, float] | None = None) -> dict:
    """Everything the page shows about the run, from the files ``run_all`` leaves in ``out``."""
    now = time.time() if now is None else now
    plan = _read_json(out / 'plan.json') or []
    current = _read_json(out / 'current.json')
    finished = {}
    for line in _lines(out / 'system.jsonl'):
        row = json.loads(line)
        finished[row['step']] = row
    steps = []
    for entry in plan:
        name = entry['name']
        if (out / f'{name}.done').exists():
            status = 'done'
        elif current and current['name'] == name:
            status = 'running'
        elif (out / f'{name}.skipped').exists():
            status = 'skipped'
        elif name in finished:
            status = 'failed'
        else:
            status = 'pending'
        step = dict(entry, status=status, seconds=finished.get(name, {}).get('seconds'), **_summary(out, name))
        step['expected_rows'] = entry.get('expected_rows')
        steps.append(step)
    _expected(steps, history or {})
    running = None
    if current:
        log = out / f"{current['name']}.log"
        try:
            with open(log, 'rb') as handle:
                handle.seek(0, 2)
                handle.seek(max(0, handle.tell() - LOG_TAIL_BYTES))
                tail = handle.read().decode(errors='replace')
        except OSError:
            tail = ''
        running = dict(name=current['name'], elapsed=now - current['started'], log_tail=tail)
        step = next((s for s in steps if s['name'] == current['name']), None)
        if step:
            running['expected_s'], running['expected_basis'] = step['expected_s'], step['expected_basis']
            running['overdue'] = step['expected_basis'] == 'earlier run' and running['elapsed'] > 1.5 * step['expected_s']  # a group mean is no basis: step sizes differ by 100x
            expected_rows = step.get('expected_rows')
            if expected_rows and step.get('rows'):  # steps that announce their row count get an in-step estimate
                fraction = min(step['rows'] / expected_rows, 1.0)
                running['progress'] = fraction
                if 0 < fraction < 1:
                    running['eta_s'] = running['elapsed'] * (1 - fraction) / fraction
    counts = {status: sum(s['status'] == status for s in steps) for status in ('done', 'running', 'skipped', 'failed', 'pending')}
    remaining, unknown = 0.0, 0
    for step in steps:
        if step['status'] == 'pending':
            if step['expected_s']:
                remaining += step['expected_s']
            else:
                unknown += 1
    if running:
        left = running.get('eta_s')
        if left is None and running.get('expected_s'):
            left = max(running['expected_s'] - running['elapsed'], 0.0)
        remaining += left or 0.0
        unknown += left is None
    estimated = [s['expected_basis'] for s in steps if s['status'] in ('pending', 'running') and s['expected_basis']]
    eta = dict(seconds=remaining, steps_without_estimate=unknown, rough=any('rough' in b for b in estimated), from_history=any(b == 'earlier run' for b in estimated))
    return dict(steps=steps, running=running, counts=counts, finished_seconds=sum(s['seconds'] or 0 for s in steps), eta=eta)


class Monitor:
    """Samples the machine state in a thread and keeps the last hours in memory."""

    def __init__(self, out: Path):
        self.out, self.history, self.lock = out, [], threading.Lock()

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while True:
            try:
                snapshot = system_snapshot()
                current = _read_json(self.out / 'current.json')
                rows = len(_lines(self.out / f"{current['name']}.jsonl")) if current else 0
                point = dict(t=time.time(), mhz=snapshot['mean_mhz'], load=snapshot['load_1min'], ac=snapshot['ac_online'],
                             governor=snapshot['governor'], profile=snapshot['power_profile'], rows=rows)
            except Exception as error:  # noqa: BLE001  # a failed sample must not stop the monitor
                point = dict(t=time.time(), error=repr(error))
            with self.lock:
                self.history.append(point)
                self.history[:] = [p for p in self.history if p['t'] > point['t'] - HISTORY_SECONDS]
            time.sleep(SAMPLE_SECONDS)

    def snapshot(self) -> list[dict]:
        with self.lock:
            return list(self.history)


DEMO_STEPS = [('a-micro', 'A', 5, None), ('compare-B-qens-10-t1', 'B', 8, 3.3), ('compare-X-qens-40-t12', 'X', 8, 2.8),
             ('compare-E-qens-10-t1', 'E', 8, 1.01), ('d-eval_t6', 'D', 40, None), ('h-sampling', 'H', 60, None), ('i-threaded_jacobian', 'I', 40, None)]


def demo(out: Path) -> None:
    """Play a fake run into ``out`` (steps, log lines, rows, finished comparisons) so the page can be tried without ``run_all``."""
    steps = DEMO_STEPS
    (out / 'plan.json').write_text(json.dumps([dict(name=n, group=g) for n, g, *_ in steps]))
    for name, group, seconds, speedup in steps:
        started = time.time()
        (out / 'current.json').write_text(json.dumps(dict(name=name, started=started)))
        outcome = 'done'
        for tick in range(seconds):
            time.sleep(1)
            with open(out / f'{name}.log', 'a') as log:
                log.write(f'{time.strftime("%H:%M:%S")} working on {name}: {tick + 1}/{seconds}\n')
            if speedup is None and tick % 2 == 0:
                with open(out / f'{name}.jsonl', 'a') as rows:
                    rows.write(json.dumps(dict(step=name, tick=tick, median_s=0.1 + tick / 100)) + '\n')
            if (out / 'stop').exists() or (out / 'skip').exists():
                outcome = 'stop' if (out / 'stop').exists() else 'skip'
                (out / outcome).unlink()
                break
        (out / 'current.json').unlink()
        if outcome == 'stop':
            return
        if outcome == 'done':
            if speedup is not None:
                side = lambda m: dict(median_s=m, times_s=[m * 0.99, m, m * 1.01])  # noqa: E731
                (out / f'{name}.json').write_text(json.dumps(dict(base=side(speedup), head=side(1.0))))
            (out / f'{name}.done').touch()
        else:
            (out / f'{name}.skipped').touch()
        with open(out / 'system.jsonl', 'a') as handle:
            handle.write(json.dumps(dict(step=name, seconds=time.time() - started)) + '\n')


def make_handler(out: Path, monitor: Monitor, token: str, history: dict[str, float] | None = None):
    class Handler(BaseHTTPRequestHandler):
        def _local(self) -> bool:
            """Refuse requests addressed to another host name (DNS rebinding) or sent from another origin."""
            port = self.server.server_address[1]
            allowed_hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
            origin = self.headers.get('Origin')
            return self.headers.get('Host') in allowed_hosts and (origin is None or origin.removeprefix('http://') in allowed_hosts)

        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if not self._local():
                self._send(b'refused', 'text/plain', 403)
                return
            path = urlparse(self.path).path
            if path == '/':
                self._send(PAGE.read_text().replace('__TOKEN__', token).replace('__RUN__', out.name).encode(), 'text/html; charset=utf-8')
            elif path == '/api/state':
                self._send(json.dumps(dict(read_state(out, history=history), machine=monitor.snapshot())).encode(), 'application/json')
            elif path == '/favicon.ico':
                self._send(b'', 'image/x-icon', 204)
            else:
                self._send(b'not found', 'text/plain', 404)

        def do_POST(self):  # noqa: N802
            request = urlparse(self.path).path.removeprefix('/api/')
            if not self._local() or request not in ('skip', 'stop') or not hmac.compare_digest(self.headers.get('X-Token', ''), token):
                self._send(b'refused', 'text/plain', 403)
                return
            (out / request).write_text('')
            self._send(b'ok', 'text/plain')

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, nargs='?')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--demo', action='store_true', help='play a fake run so the page can be tried')
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--history', type=Path, nargs='*', help='earlier run directories to estimate step times from (default: sibling run directories)')
    args = parser.parse_args()
    if args.demo:
        args.out = Path(tempfile.mkdtemp(prefix='dashboard-demo-'))
        threading.Thread(target=demo, args=(args.out,), daemon=True).start()
    elif args.out is None:
        parser.error('give the run directory, or --demo')
    args.out.mkdir(parents=True, exist_ok=True)
    history = {name: float(seconds) for name, _, seconds, _ in DEMO_STEPS} if args.demo else load_history(args.out, args.history)
    monitor = Monitor(args.out)
    monitor.start()
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(args.out, monitor, secrets.token_urlsafe(16), history))
    except OSError as error:
        raise SystemExit(f'cannot listen on 127.0.0.1:{args.port} ({error}); pick another with --port')
    url = f'http://127.0.0.1:{args.port}/'
    print(f'time estimates: {len(history)} steps from earlier runs' if history else 'time estimates: no earlier run found, using group means of this run (rough)', flush=True)
    print(f'dashboard for {args.out}: {url}  (Ctrl-C to close; the run is not affected)', flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    server.serve_forever()


if __name__ == '__main__':
    main()
