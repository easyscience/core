"""
Time one workload in the import tree that is on ``sys.path`` and write the result as JSON.

Run it in a subprocess per tree (see ``compare.py``) so the two trees never share an interpreter.

    python -m benchmarks.harness.runner synthetic-100 --repeats 7 --out out.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipp

import easyscience
from easyscience import Fitter
from easyscience import global_object
from easyscience.fitting.multi_fitter import MultiFitter

from benchmarks.harness.system_state import pinned
from benchmarks.harness.system_state import system_snapshot
from benchmarks.harness.workloads import WORKLOADS


def _canonical_p(workload, first) -> list[float]:
    """
    Fitted values in the order of the workload's own free parameters (shared ones once), so results
    from different engines compare by parameter, not by the order an engine happens to report them.
    """
    objects = workload.obj if workload.multi else [workload.obj]
    seen, ordered = set(), []
    for obj in objects:
        for parameter in obj.get_free_parameters():
            if parameter.unique_name not in seen:
                seen.add(parameter.unique_name)
                ordered.append(parameter)
    return [float(first.p['p' + q.unique_name]) for q in ordered]


def _fit_once(
    name: str, fast: bool = False, legacy_fast: bool = False, scipy: bool = False, legacy_scipy: bool = False,
    sparse_jacobian: bool = False,
) -> tuple[float, dict]:
    """
    Build the workload fresh and time only the fit call.

    Garbage is collected first: object creation costs O(live objects), so objects left over from an
    earlier repeat would slow later repeats and bias any A/B ratio. The number of live objects at
    the start is returned in the result as ``registry_at_start``.

    With ``fast=True`` the workload's native model is fitted with ``FastFitter``; with
    ``legacy_fast=True`` the legacy model with ``LegacyFastFitter``.
    """
    gc.collect()
    live = len(global_object.registry)
    workload = WORKLOADS[name]()
    if legacy_fast or legacy_scipy:
        if legacy_scipy:
            from easyscience._fast.legacy_adapter import LegacyScipyFitter as LegacyFastFitter
            from easyscience._fast.legacy_adapter import LegacyScipyMultiFitter as LegacyFastMultiFitter
        else:
            from easyscience._fast.legacy_adapter import LegacyFastFitter
            from easyscience._fast.legacy_adapter import LegacyFastMultiFitter

        if workload.multi:
            fitter = LegacyFastMultiFitter(workload.obj, workload.fit_function)
            start = time.perf_counter()
            results = fitter.fit(x=workload.x, y=workload.y, weights=workload.weights)
            elapsed = time.perf_counter() - start
            first = results[0]
            chi2 = float(sum(r.chi2 for r in results))
        else:
            fitter = LegacyFastFitter(workload.obj, workload.fit_function)
            start = time.perf_counter()
            first = fitter.fit(workload.x, workload.y, weights=workload.weights)
            elapsed = time.perf_counter() - start
            chi2 = float(first.chi2)
        used_fast_path = fitter.used_fast_path
    elif fast:
        if workload.native_fit_function is None:
            raise ValueError(f'workload {name} has no native model for the fast path')
        if scipy:
            from easyscience._fast.scipy_engine import ScipyFitter as FastFitter
            from easyscience._fast.scipy_engine import ScipyMultiFitter as FastMultiFitter
        else:
            from easyscience._fast.fast_fitter import FastFitter
            from easyscience._fast.fast_fitter import FastMultiFitter

        engine_kwargs = None
        if sparse_jacobian:  # Test K: grouped finite-difference Jacobian on the scipy lm branch
            if not (scipy and workload.multi and workload.native_uses is not None):
                raise ValueError(f'workload {name} needs scipy, multi datasets and a declared native_uses for the sparse Jacobian')
            engine_kwargs = {'jacobian_blocks': (workload.native_uses, [len(y) for y in workload.y])}
        if workload.multi:
            fitter = FastMultiFitter(
                workload.obj, workload.native_fit_function, parameters=workload.native_parameters
            )
            start = time.perf_counter()
            results = fitter.fit(x=workload.x, y=workload.y, weights=workload.weights, engine_kwargs=engine_kwargs)
            elapsed = time.perf_counter() - start
            first = results[0]
            chi2 = float(sum(r.chi2 for r in results))
        else:
            fitter = FastFitter(
                workload.obj, workload.native_fit_function, parameters=workload.native_parameters
            )
            start = time.perf_counter()
            first = fitter.fit(workload.x, workload.y, weights=workload.weights)
            elapsed = time.perf_counter() - start
            chi2 = float(first.chi2)
    elif workload.multi:
        fitter = MultiFitter(workload.obj, workload.fit_function)
        start = time.perf_counter()
        results = fitter.fit(x=workload.x, y=workload.y, weights=workload.weights)
        elapsed = time.perf_counter() - start
        first = results[0]
        chi2 = float(sum(r.chi2 for r in results))
    else:
        fitter = Fitter(workload.obj, workload.fit_function)
        start = time.perf_counter()
        first = fitter.fit(workload.x, workload.y, weights=workload.weights)
        elapsed = time.perf_counter() - start
        chi2 = float(first.chi2)
    result = {
        'success': bool(first.success),
        'p': _canonical_p(workload, first),
        'chi2': chi2,
        'n_evaluations': int(first.n_evaluations),
        'registry_at_start': live,
        'used_fast_path': locals().get('used_fast_path'),
    }
    return elapsed, result


def _git_sha(path: Path) -> str:
    try:
        out = subprocess.run(
            ['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 'unknown'


def run_workload(
    name: str, repeats: int = 7, fast: bool = False, legacy_fast: bool = False, scipy: bool = False,
    legacy_scipy: bool = False, sparse_jacobian: bool = False,
) -> dict:
    """
    Time ``repeats`` fits of workload ``name``.

    Parameters
    ----------
    name : str
        Key of ``WORKLOADS``.
    repeats : int, default=7
        Number of independent timed fits; each rebuilds the workload from the same seed.
    fast : bool, default=False
        Fit the native model with ``FastFitter`` (needs ``easyscience._fast``).

    Returns
    -------
    dict
        ``name``, ``repeats``, ``times_s``, ``median_s``, ``spread_s`` (max minus min), ``success``,
        ``registry_at_start`` (live objects before each repeat), ``result`` (``p``, ``chi2``,
        ``n_evaluations`` of the first repeat) and ``env``.

    Raises
    ------
    AssertionError
        If a repeat's result differs from the first (the fit is not deterministic).
    """
    if os.environ.get('EASYSCIENCE_FAST_NAMES') == '1':  # set for the head tree only by compare.py
        from easyscience._fast.fast_names import install_fast_names

        install_fast_names()
    if os.environ.get('EASYSCIENCE_FAST_PARAMETER') == '1':  # head tree only, set by compare.py
        from easyscience._fast.fast_parameter import install_fast_parameter

        install_fast_parameter()
    times, first, live = [], None, []
    for _ in range(repeats):
        elapsed, result = _fit_once(name, fast or scipy, legacy_fast, scipy, legacy_scipy, sparse_jacobian)
        times.append(elapsed)
        live.append(result['registry_at_start'])
        if first is None:
            first = result
        else:
            assert result['n_evaluations'] == first['n_evaluations'], 'non-deterministic fit'
            assert np.isclose(result['chi2'], first['chi2'], rtol=1e-12), 'non-deterministic fit'
    tree = Path(easyscience.__file__).resolve()
    return {
        'name': name,
        'repeats': repeats,
        'times_s': times,
        'median_s': statistics.median(times),
        'spread_s': max(times) - min(times),
        'success': first['success'],
        'registry_at_start': live,
        'result': {k: first[k] for k in ('p', 'chi2', 'n_evaluations')},
        'env': {
            'fast': fast,
            'legacy_fast': legacy_fast,
            'scipy': scipy,
            'legacy_scipy': legacy_scipy,
            'sparse_jacobian': sparse_jacobian,
            'fast_names': os.environ.get('EASYSCIENCE_FAST_NAMES') == '1',
            'fast_parameter': os.environ.get('EASYSCIENCE_FAST_PARAMETER') == '1',
            'used_fast_path': first['used_fast_path'],
            'python': platform.python_version(),
            'numpy': np.__version__,
            'scipp': scipp.__version__,
            'easyscience_file': str(tree),
            'git_sha': _git_sha(tree.parent),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=sorted(WORKLOADS))
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fast', action='store_true', help='fit the native model with FastFitter')
    parser.add_argument('--scipy', action='store_true', help='native model through scipy least_squares')
    parser.add_argument('--legacy-scipy', action='store_true', help='legacy model through scipy least_squares (looser gate)')
    parser.add_argument('--legacy-fast', action='store_true', help='fit the legacy model with LegacyFastFitter')
    parser.add_argument('--sparse-jacobian', action='store_true', help='with --scipy on a multi-dataset QENS workload: grouped finite-difference Jacobian (Test K)')
    parser.add_argument('--threads', type=int, help='pin the process to this many CPUs (one per physical core first)')
    args = parser.parse_args()
    with pinned(args.threads):
        result = run_workload(args.name, args.repeats, args.fast, args.legacy_fast, args.scipy, args.legacy_scipy, args.sparse_jacobian)
        result['env']['system'] = system_snapshot()  # inside the block: records the pinned CPU mask
    result['env']['threads'] = args.threads
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
