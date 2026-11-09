"""
A/B comparison: run one workload in two import trees and report a speed-up only if the fits agree.

    python -m benchmarks.harness.compare synthetic-100 --base ../easyscience-core-develop --repeats 5

``--base`` is a git worktree of ``develop``; the head tree is this checkout.
"""

from __future__ import annotations

import argparse
import json
import statistics
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from benchmarks.harness.verdict import verdict  # noqa: F401  # also re-exported: callers and tests import it from here

REPO_ROOT = Path(__file__).resolve().parents[2]


class ResultMismatch(Exception):
    """The two trees produced different fit results, so their timings are not comparable."""


def compare_results(
    base: dict, head: dict, rtol: float = 1e-6, check_evaluations: bool = True
) -> dict:
    """
    Compare two runner outputs.

    Parameters
    ----------
    base, head : dict
        Outputs of ``runner.run_workload`` for the baseline and the branch.
    rtol : float, default=1e-6
        Relative tolerance for ``chi2`` and the fitted parameter values.
    check_evaluations : bool, default=True
        Require equal ``n_evaluations``. Off for a different optimizer, which counts evaluations differently.

    Returns
    -------
    dict
        ``speedup`` (base median / head median) and both medians and spreads.

    Raises
    ------
    ResultMismatch
        If either fit failed, or ``n_evaluations``, ``chi2`` or ``p`` differ.
    """
    if not (base['success'] and head['success']):
        raise ResultMismatch(f"success differs or failed: {base['success']} vs {head['success']}")
    b, h = base['result'], head['result']
    if check_evaluations and b['n_evaluations'] != h['n_evaluations']:
        raise ResultMismatch(f"n_evaluations: {b['n_evaluations']} vs {h['n_evaluations']}")
    if not np.isclose(b['chi2'], h['chi2'], rtol=rtol):
        raise ResultMismatch(f"chi2: {b['chi2']} vs {h['chi2']}")
    if len(b['p']) != len(h['p']) or not np.allclose(b['p'], h['p'], rtol=rtol, atol=1e-9):
        raise ResultMismatch('p: fitted parameter values differ')
    return {
        'speedup': base['median_s'] / head['median_s'],
        'base_median_s': base['median_s'],
        'head_median_s': head['median_s'],
        'base_spread_s': base['spread_s'],
        'head_spread_s': head['spread_s'],
    }


def merge_runs(runs: list[dict]) -> dict:
    """Combine several runner outputs of the same workload and tree: concatenate the timings."""
    times = [t for run in runs for t in run['times_s']]
    merged = dict(runs[0])
    merged.update(
        times_s=times,
        repeats=len(times),
        median_s=statistics.median(times),
        spread_s=max(times) - min(times),
    )
    return merged


def interleaved_runs(
    base: Path, head: Path, name: str, repeats: int, rounds: int, head_fast: bool = False,
    head_legacy_fast: bool = False,
    head_scipy: bool = False,
    head_legacy_scipy: bool = False,
    head_fast_names: bool = False,
    threads: int | None = None,
    head_fast_parameter: bool = False,
    head_sparse_jacobian: bool = False,
) -> tuple[dict, dict]:
    """
    Alternate base and head subprocesses ``rounds`` times, so drift and thermal state hit both trees
    alike instead of being confounded with run order.
    """
    base_runs, head_runs = [], []
    for _ in range(rounds):
        base_runs.append(run_in_tree(base, name, repeats, threads=threads))
        head_runs.append(run_in_tree(head, name, repeats, fast=head_fast, legacy_fast=head_legacy_fast, scipy=head_scipy, legacy_scipy=head_legacy_scipy, fast_names=head_fast_names, threads=threads, fast_parameter=head_fast_parameter, sparse_jacobian=head_sparse_jacobian))
    return merge_runs(base_runs), merge_runs(head_runs)


def run_in_tree(
    tree: Path, name: str, repeats: int, fast: bool = False, legacy_fast: bool = False,
    scipy: bool = False, legacy_scipy: bool = False, fast_names: bool = False, threads: int | None = None,
    fast_parameter: bool = False, sparse_jacobian: bool = False,
) -> dict:
    """
    Run the runner in a subprocess that imports ``easyscience`` from ``<tree>/src``.

    The harness itself (``benchmarks``) always comes from this checkout, so the baseline worktree
    does not need it. The recorded ``env.easyscience_file`` shows which tree was really imported.
    """
    env = dict(os.environ)
    if fast_names:
        env['EASYSCIENCE_FAST_NAMES'] = '1'
    if fast_parameter:
        env['EASYSCIENCE_FAST_PARAMETER'] = '1'
    env['PYTHONPATH'] = os.pathsep.join([str(Path(tree).resolve() / 'src'), str(REPO_ROOT)])
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'out.json'
        subprocess.run(
            [sys.executable, '-m', 'benchmarks.harness.runner', name, '--repeats', str(repeats),
             '--out', str(out), *(['--fast'] if fast else []), *(['--legacy-fast'] if legacy_fast else []), *(['--scipy'] if scipy else []), *(['--legacy-scipy'] if legacy_scipy else []), *(['--sparse-jacobian'] if sparse_jacobian else []), *(['--threads', str(threads)] if threads else [])],
            cwd=REPO_ROOT, env=env, check=True,
        )
        return json.loads(out.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--base', type=Path, required=True, help='develop worktree')
    parser.add_argument('--head', type=Path, default=REPO_ROOT, help='default: this checkout')
    parser.add_argument('--repeats', type=int, default=5, help='fits per subprocess')
    parser.add_argument('--rounds', type=int, default=3, help='alternating base/head subprocess pairs')
    parser.add_argument('--fast', action='store_true', help='head runs the native model with FastFitter')
    parser.add_argument('--legacy-fast', action='store_true', help='head runs the legacy model with LegacyFastFitter')
    parser.add_argument('--scipy', action='store_true', help='head runs the native model through scipy least_squares (looser gate)')
    parser.add_argument('--legacy-scipy', action='store_true', help='head runs the legacy model through scipy least_squares (looser gate)')
    parser.add_argument('--fast-names', action='store_true', help='head installs the constant-time name generator')
    parser.add_argument('--fast-parameter', action='store_true', help='head installs the fast Parameter arithmetic (Test J)')
    parser.add_argument('--sparse-jacobian', action='store_true', help='head: scipy engine with the grouped finite-difference Jacobian (Test K; implies --fast --scipy)')
    parser.add_argument('--threads', type=int, help='pin both trees to this many CPUs')
    parser.add_argument('--save', type=Path, help='write both raw results to this JSON file')
    args = parser.parse_args()
    if args.sparse_jacobian:
        args.fast = args.scipy = True
    base, head = interleaved_runs(args.base, args.head, args.name, args.repeats, args.rounds, args.fast, args.legacy_fast, args.scipy, args.legacy_scipy, args.fast_names, args.threads, args.fast_parameter, args.sparse_jacobian)
    if args.save:
        args.save.write_text(json.dumps({'base': base, 'head': head}, indent=2))
    print(f"base tree: {base['env']['easyscience_file']}")
    print(f"head tree: {head['env']['easyscience_file']}")
    out = (
        compare_results(base, head, rtol=1e-4, check_evaluations=False)
        if args.scipy or args.legacy_scipy
        else compare_results(base, head)
    )
    print(
        f"{args.name}: base {out['base_median_s']:.4f}s (spread {out['base_spread_s']:.4f}) | "
        f"head {out['head_median_s']:.4f}s (spread {out['head_spread_s']:.4f}) | "
        f"speedup {out['speedup']:.3f}x | {verdict(base, head)}"
    )


if __name__ == '__main__':
    main()
