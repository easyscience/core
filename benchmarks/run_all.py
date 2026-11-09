"""
The full re-run of every A/B test on wall power (see ``benchmarks/PLAN-*.md``): one command, resumable.

    python -m benchmarks.run_all --out benchmarks/results/full-rerun-2026-11-09 [--only D H] [--skip I] [--dry-run]

Refuses to start unless the machine is on AC power with the ``performance`` profile and governor, re-checks before every step,
writes the machine state before and after each step to ``system.jsonl`` and stops at the first failing step. A step that
finished leaves ``<name>.done``; running the same command again skips it, so the run can be interrupted and continued.
No step is run in parallel with another (timings compete for the same CPUs).

The dashboard (``python -m benchmarks.dashboard <out>``) watches the same directory: ``plan.json`` lists the steps,
``current.json`` the running one. Creating the file ``skip`` in the directory kills the running step (its process group) and
goes on with the next; ``stop`` kills it and ends the run. A skipped step leaves ``<name>.skipped``, not ``.done``, so the
next invocation runs it again.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from benchmarks.harness.system_state import NotOnWallPower
from benchmarks.harness.system_state import cpus_for
from benchmarks.harness.system_state import require_wall_power
from benchmarks.harness.system_state import system_snapshot

FAST_ENV, SAMPLING_ENV = 'fast-spike-env', 'sampling-spike-env'
QENS = ('qens-10', 'qens-40', 'qens-qtb-40')  # the fits dynamics-lib will run: many spectra, shared parameters, dependent widths
OTHER = ('synthetic-10', 'synthetic-100', 'synthetic-1000', 'dependent-10x100', 'dependent-100x1000',
         'multi-4', 'multi-64', 'quadratic', 'gaussian')  # generic workloads: only with --full
COMPARE_FLAGS = {'B': ['--fast'], 'X': ['--legacy-fast'], 'B-scipy': ['--scipy'], 'X-scipy': ['--legacy-scipy'], 'E': ['--fast-names'], 'J': ['--fast-parameter'], 'K': ['--sparse-jacobian']}
COMPARE_THREADS = (1, 12)  # 12 only with --full: a QENS fit runs on one CPU unless the user parallelises (Test I)
D_STEPS = (('probe_t1', ['--threads', '1'], False), ('probe_t6', ['--threads', '6'], False), ('probe_t12', ['--threads', '12'], False), ('share', [], False),
           ('eval_t1', ['--threads', '1'], False), ('eval_t6', ['--threads', '6'], False), ('eval_t12', ['--threads', '12'], False),
           ('fit', [], False), ('lmfit', [], False))


def _pixi(env: str, *command: str) -> list[str]:
    return ['pixi', 'run', '-e', env, *command]


def build_steps(base: str) -> list[dict]:
    """
    All steps in run order; ``core`` steps are the default plan (QENS fits and the tests that decide something for them),
    the others run with ``--full`` or when their group is named with ``--only``. ``base`` is the develop worktree.
    """
    steps = []
    for module, group in (('micro', 'A'), ('registry_scaling', 'A'), ('test_a', 'A'), ('races', 'A')):
        steps.append(dict(name=f'a-{module}', group=group, cmd=_pixi(FAST_ENV, 'python', '-m', f'benchmarks.harness.{module}')))
    steps.append(dict(name='j-parameter-micro', group='J', cmd=_pixi(FAST_ENV, 'python', '-m', 'benchmarks.harness.fast_parameter_micro', '{out}/j-parameter-micro.jsonl')))
    for label, flags in COMPARE_FLAGS.items():
        group = label.split('-')[0]
        for workload in QENS + OTHER:
            for threads in COMPARE_THREADS:
                if label == 'K' and (workload not in QENS or threads != 1):
                    continue  # needs a declared pattern (QENS only) and is a one-CPU test
                name = f'compare-{label}-{workload}-t{threads}'
                cpus = ','.join(str(c) for c in sorted(cpus_for(threads)))  # external mask: in-process pinning leaves existing pools unlimited
                steps.append(dict(name=name, group=group, save=True, core=workload in QENS and threads == 1 and group not in ('E', 'K'), cmd=['taskset', '-c', cpus, *_pixi(
                    FAST_ENV, 'python', '-m', 'benchmarks.harness.compare', workload, '--base', base, *flags,
                    '--threads', str(threads), '--save', '{out}/' + name + '.json')]))
    steps.append(dict(name='g2-dream', group='G2', core=False, expected_rows=1 + 3 * (3 * 2 + 1), cmd=['taskset', '-c', '0', *_pixi(
        FAST_ENV, 'python', '-m', 'benchmarks.harness.dream_g2', '{out}/g2-dream.jsonl', '--repeats', '3')]))
    for workload in ('qens-10', 'qens-40', 'quadratic', 'gaussian', 'synthetic-100'):
        steps.append(dict(name=f'c-lmfit-overhead-{workload}', group='C', core=workload.startswith('qens'),
                          cmd=_pixi(FAST_ENV, 'python', '-m', 'benchmarks.harness.lmfit_overhead', workload)))
    for module, core in (('threads_i', False), ('independent_fits_i', False), ('threaded_jacobian_i', False)):
        steps.append(dict(name=f'i-{module}', group='I', core=core, cmd=_pixi(FAST_ENV, 'python', '-m', f'benchmarks.harness.{module}', '{out}/i-' + module + '.jsonl')))
    for step, extra, core in D_STEPS:
        mode = step.split('_')[0]
        steps.append(dict(name=f'd-{step}', group='D', core=core, cmd=_pixi(
            FAST_ENV, 'python', '-m', 'benchmarks.spikes.d_compiled.run_d', mode, '{out}/d-' + step + '.jsonl', *extra)))
    for mode in ('fit', 'dream'):
        steps.append(dict(name=f'fg-{mode}', group='FG', core=False, cmd=['taskset', '-c', '0', *_pixi(
            FAST_ENV, 'python', '-m', 'benchmarks.harness.engines_fg', mode, '{out}/fg-' + mode + '.jsonl', '--repeats', '3')]))
    steps.append(dict(name='h-sampling', group='H', core=False, cmd=['taskset', '-c', '0', *_pixi(
        SAMPLING_ENV, 'python', '-m', 'benchmarks.harness.sampling_h', '{out}/h-sampling.jsonl', '--seeds', '3')]))
    for n in (1, 6, 12):  # OpenMP teams are limited by an external CPU mask, never by in-process pinning
        cpus = ','.join(str(c) for c in sorted(cpus_for(n)))
        steps.append(dict(name=f'i-jacobian-openmp-cpus{n}', group='I', core=False, cmd=['taskset', '-c', cpus, *_pixi(
            FAST_ENV, 'python', '-m', 'benchmarks.harness.threaded_jacobian_i', '{out}/i-jacobian-openmp-cpus' + str(n) + '.jsonl',
            '--forms', 'cython_exact_openmp', '--workers', '1', '2', '4', '--cells', '11,10000', '33,10000')]))
    return steps


def select(steps: list[dict], only: list[str], skip: list[str], full: bool = False) -> list[dict]:
    """The default plan is the ``core`` steps; ``--full`` adds the rest, naming groups with ``--only`` runs those groups completely."""
    return [s for s in steps if (not only or s['group'] in only) and s['group'] not in skip and (full or only or s.get('core', True))]


def _run(cmd: list[str], log, out: Path) -> str | int:
    """Run ``cmd`` in its own process group; return its exit code, or 'skip' / 'stop' if the dashboard asked for that."""
    process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    while True:
        try:
            return process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        for request in ('stop', 'skip'):
            if (out / request).exists():
                (out / request).unlink()
                os.killpg(process.pid, signal.SIGTERM)  # pixi, taskset and python are one group
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                return request


def run_steps(steps: list[dict], out: Path, dry_run: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        (out / 'plan.json').write_text(json.dumps([dict(name=s['name'], group=s['group'], expected_rows=s.get('expected_rows')) for s in steps]))
        for request in ('skip', 'stop'):
            (out / request).unlink(missing_ok=True)  # left over from an earlier run
    for step in steps:
        cmd = [part.replace('{out}', str(out)) for part in step['cmd']]
        marker = out / f"{step['name']}.done"
        if marker.exists():
            print(f"skip   {step['name']} (done)")
            continue
        if dry_run:
            print(' '.join(cmd))
            continue
        try:
            before = require_wall_power()
        except NotOnWallPower as error:
            sys.exit(f"stopped before {step['name']}: {error}")
        started = time.time()
        (out / f"{step['name']}.skipped").unlink(missing_ok=True)
        (out / 'current.json').write_text(json.dumps(dict(name=step['name'], started=started)))
        with open(out / f"{step['name']}.log", 'w') as log:
            outcome = _run(cmd, log, out)
        (out / 'current.json').unlink(missing_ok=True)
        with open(out / 'system.jsonl', 'a') as handle:
            handle.write(json.dumps(dict(step=step['name'], seconds=time.time() - started, outcome=outcome,
                                         before=before, after=system_snapshot())) + '\n')
        if outcome == 'stop':
            sys.exit(f"stopped by the dashboard during {step['name']}")
        if outcome == 'skip':
            (out / f"{step['name']}.skipped").touch()
            print(f"skipped {step['name']} (dashboard)", flush=True)
            continue
        if outcome != 0:
            sys.exit(f"step {step['name']} failed with exit code {outcome}; see {out / (step['name'] + '.log')}")
        marker.touch()
        print(f"done   {step['name']} ({time.time() - started:.0f} s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', default='../easyscience-core-develop', help='develop worktree for the A/B comparisons')
    parser.add_argument('--only', nargs='*', default=[], help='groups: A B X E J C D FG G2 H I')
    parser.add_argument('--skip', nargs='*', default=[])
    parser.add_argument('--full', action='store_true', help='also the generic workloads, 12-CPU comparisons, Tests D, E, FG, G2, H and I')
    parser.add_argument('--dry-run', action='store_true', help='print the commands; run nothing')
    args = parser.parse_args()
    run_steps(select(build_steps(args.base), args.only, args.skip, args.full), args.out, args.dry_run)


if __name__ == '__main__':
    main()
