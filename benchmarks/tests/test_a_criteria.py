import pytest

from benchmarks.harness.test_a import CRITERIA_US
from benchmarks.harness.test_a import measure_test_a


def test_measure_test_a_keys():
    out = measure_test_a(n=10, repeats=20)
    assert set(out) == set(CRITERIA_US) and all(v > 0 for v in out.values())


@pytest.mark.benchmark
@pytest.mark.parametrize('key', sorted(CRITERIA_US))
def test_criterion_met(key):
    assert measure_test_a()[key] <= CRITERIA_US[key]
