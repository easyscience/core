import os

import pytest

from benchmarks.harness import system_state
from benchmarks.harness.system_state import NotOnWallPower
from benchmarks.harness.system_state import cpus_for
from benchmarks.harness.system_state import pinned
from benchmarks.harness.system_state import require_wall_power
from benchmarks.harness.system_state import system_snapshot


def test_cpus_for_takes_one_cpu_per_physical_core_before_siblings():
    assert cpus_for(1, 12) == {0}
    assert cpus_for(6, 12) == {0, 2, 4, 6, 8, 10}
    assert cpus_for(12, 12) == set(range(12))
    assert cpus_for(99, 12) == set(range(12))
    assert cpus_for(0, 12) == {0}


def test_snapshot_has_the_fields_a_row_needs_to_be_judged_later():
    snap = system_snapshot()
    assert {'governor', 'mean_mhz', 'n_cpus', 'load_1min', 'ac_online', 'power_profile', 'affinity_cpus', 'thread_env'} <= set(snap)
    assert snap['affinity_cpus'] == len(os.sched_getaffinity(0))
    assert isinstance(snap['thread_env'], dict)


def test_pinned_restores_the_cpu_mask_even_after_an_error():
    before = os.sched_getaffinity(0)
    with pytest.raises(RuntimeError):
        with pinned(1):
            assert len(os.sched_getaffinity(0)) == 1
            raise RuntimeError
    assert os.sched_getaffinity(0) == before


def test_pinned_none_leaves_the_mask_alone():
    before = os.sched_getaffinity(0)
    with pinned(None):
        assert os.sched_getaffinity(0) == before


@pytest.mark.parametrize(
    'snap, reason',
    [
        (dict(ac_online=False, power_profile='performance', governor='performance'), 'AC'),
        (dict(ac_online=True, power_profile='balanced', governor='performance'), 'profile'),
        (dict(ac_online=True, power_profile='performance', governor='powersave'), 'governor'),
        (dict(ac_online=None, power_profile='performance', governor='performance'), 'AC'),
    ],
)
def test_wall_power_check_names_what_is_wrong(snap, reason, monkeypatch):
    monkeypatch.setattr(system_state, 'system_snapshot', lambda: snap)
    with pytest.raises(NotOnWallPower, match=reason):
        require_wall_power()


def test_wall_power_check_passes_when_everything_is_right(monkeypatch):
    monkeypatch.setattr(system_state, 'system_snapshot', lambda: dict(ac_online=True, power_profile='performance', governor='performance'))
    require_wall_power()
