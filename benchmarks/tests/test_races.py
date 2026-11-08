import threading

import numpy as np

from benchmarks.harness.races import unit_race_probe
from easyscience._fast.parameter_array import ParameterArray


def test_ownership_per_thread():
    """Each thread owns its array, so concurrent set_values matches a serial replay."""
    n_threads, calls = 8, 2000
    sequences = [np.random.default_rng(i).uniform(-5, 15, size=(calls, 100)) for i in range(n_threads)]
    arrays = [ParameterArray(np.full(100, 1.0), min=0.0, max=10.0) for _ in range(n_threads)]
    barrier = threading.Barrier(n_threads)

    def work(array, sequence):
        barrier.wait()
        for row in sequence:
            array.set_values(row)

    threads = [threading.Thread(target=work, args=(a, s)) for a, s in zip(arrays, sequences)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for array, sequence in zip(arrays, sequences):
        np.testing.assert_array_equal(array.values, np.clip(sequence[-1], 0.0, 10.0))


def test_legacy_unit_race_probe_runs():
    """Asserts only that the probe runs; the count is a hazard measurement, printed by the CLI."""
    out = unit_race_probe(additions=200, reads=2000)
    assert out['reads'] == 2000 and 0 <= out['wrong_unit'] <= 2000
