"""
Live view of a ``run_all`` directory in the browser (local only, no dependencies beyond the standard library).

    python -m benchmarks.dashboard benchmarks/results/full-rerun-2026-11-09 [--port 8765]

Shows every step with its status, the running step's log tail and rows, and the machine state over time (CPU frequency, load,
AC power, governor), because a timing is only worth keeping while the machine stays in the state the run was meant for. Two
buttons write the control files ``run_all`` polls: skip the running step, or stop the run. The page asks for a token printed
at start-up, so a web page on another site cannot press them.
"""

from __future__ import annotations

import argparse
import json
import hmac
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from benchmarks.harness.system_state import system_snapshot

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
        from benchmarks.harness.compare import verdict

        result.update(speedup=saved['base']['median_s'] / saved['head']['median_s'], verdict=verdict(saved['base'], saved['head']))
    return result


def read_state(out: Path, now: float | None = None) -> dict:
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
        steps.append(step)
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
    counts = {status: sum(s['status'] == status for s in steps) for status in ('done', 'running', 'skipped', 'failed', 'pending')}
    return dict(steps=steps, running=running, counts=counts, finished_seconds=sum(s['seconds'] or 0 for s in steps))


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


def make_handler(out: Path, monitor: Monitor, token: str):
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
                self._send(json.dumps(dict(read_state(out), machine=monitor.snapshot())).encode(), 'application/json')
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
    parser.add_argument('out', type=Path)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    monitor = Monitor(args.out)
    monitor.start()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(args.out, monitor, secrets.token_urlsafe(16)))
    print(f'dashboard for {args.out}: http://127.0.0.1:{args.port}/  (Ctrl-C to close; the run is not affected)', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
