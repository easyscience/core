"""
Machine state for benchmark rows: CPU governor and frequency, power source and profile, CPU mask, thread environment.

Timings taken on battery or in a power-saving profile were flaky (Test D), so every full run starts with ``require_wall_power``
and every row can carry ``system_snapshot()``. Linux only (sysfs, ``powerprofilesctl``).
"""

from __future__ import annotations

import contextlib
import os
import statistics
import subprocess

THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS', 'SCIPP_NUM_THREADS')
_CPU = '/sys/devices/system/cpu'


class NotOnWallPower(RuntimeError):
    """The machine is not in the state the timings need (AC power, ``performance`` profile and governor)."""


def cpus_for(threads: int, n_cpus: int | None = None) -> set[int]:
    """
    Logical CPUs to pin the process to: one per physical core first, then their hyper-threading siblings.

    Assumes the usual Linux numbering where siblings are adjacent (0 and 1 share a core), true on the development machine
    (checked with ``lscpu -e``). Scipp's thread pool, OpenMP and numba all follow the process's CPU mask.
    """
    n_cpus = n_cpus or os.cpu_count()
    order = list(range(0, n_cpus, 2)) + list(range(1, n_cpus, 2))
    return set(order[: max(1, min(threads, n_cpus))])


@contextlib.contextmanager
def pinned(threads: int | None):
    """
    Pin the calling thread to ``cpus_for(threads)`` inside the block and restore its mask afterwards; ``None`` does nothing.

    On Linux ``sched_setaffinity(0, ...)`` sets the mask of the calling thread only. Threads created later inherit it (and keep
    it after the block ends); threads that already exist, such as an OpenMP, numba or Scipp pool created earlier, are not
    limited. To control those, pin once before they start (``taskset`` or at process start, as ``run_d`` does).
    """
    original = os.sched_getaffinity(0)
    if threads is not None:
        os.sched_setaffinity(0, cpus_for(threads) & original or original)
    try:
        yield
    finally:
        os.sched_setaffinity(0, original)


def _read(path: str) -> str | None:
    try:
        with open(path) as handle:
            return handle.read().strip()
    except OSError:
        return None


def _ac_online() -> bool | None:
    supplies = '/sys/class/power_supply'
    try:
        for entry in sorted(os.listdir(supplies)):
            if _read(f'{supplies}/{entry}/type') == 'Mains':
                return _read(f'{supplies}/{entry}/online') == '1'
    except OSError:
        pass
    return None


def _power_profile() -> str | None:
    try:
        return subprocess.run(['powerprofilesctl', 'get'], capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def system_snapshot() -> dict:
    """
    State that decides whether a timing can be trusted. The mean frequency is read from sysfs at the moment of the call, so
    taken at the start of an idle process it says little; the governor, power source and profile are the informative fields.
    """
    freqs = []
    for entry in sorted(os.listdir(_CPU)):
        if entry.startswith('cpu') and entry[3:].isdigit():
            value = _read(f'{_CPU}/{entry}/cpufreq/scaling_cur_freq')
            if value is not None:
                freqs.append(int(value) / 1000)
    return dict(
        governor=_read(f'{_CPU}/cpu0/cpufreq/scaling_governor'),
        mean_mhz=statistics.mean(freqs) if freqs else None,
        n_cpus=os.cpu_count(),
        affinity_cpus=len(os.sched_getaffinity(0)),
        load_1min=os.getloadavg()[0],
        ac_online=_ac_online(),
        power_profile=_power_profile(),
        thread_env={name: os.environ[name] for name in THREAD_ENV if name in os.environ},
    )


def require_wall_power() -> dict:
    """Return the snapshot, or raise ``NotOnWallPower`` naming every condition that is not met."""
    snap = system_snapshot()
    problems = []
    if snap['ac_online'] is not True:
        problems.append(f"AC power not confirmed (ac_online={snap['ac_online']!r})")
    if snap['power_profile'] != 'performance':
        problems.append(f"power profile is {snap['power_profile']!r}, not 'performance'")
    if snap['governor'] != 'performance':
        problems.append(f"CPU governor is {snap['governor']!r}, not 'performance'")
    if problems:
        raise NotOnWallPower('; '.join(problems))
    return snap
