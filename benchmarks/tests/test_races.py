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


def test_two_fast_fitters_on_separate_objects_equal_serial():
    """Each engine owns its ParameterArray, so concurrent fits of separate objects equal serial fits."""
    from benchmarks.harness.workloads import synthetic
    from easyscience._fast.fast_fitter import FastFitter

    def fit(seed, w=None):
        # Workloads are built serially: object creation shares the global registry (a known hazard,
        # see RESULTS.md) and is not what this test is about.
        w = w or synthetic(10, seed=seed)
        r = FastFitter(w.obj, w.native_fit_function).fit(w.x, w.y, weights=w.weights)
        return list(r.p.values()), r.chi2, r.n_evaluations

    seeds = [1, 2, 3, 4]
    serial = [fit(s) for s in seeds]
    built = {s: synthetic(10, seed=s) for s in seeds}
    out, barrier = {}, threading.Barrier(len(seeds))

    def work(s):
        barrier.wait()
        out[s] = fit(s, built[s])

    threads = [threading.Thread(target=work, args=(s,)) for s in seeds]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for s, expected in zip(seeds, serial):
        np.testing.assert_allclose(out[s][0], expected[0], rtol=1e-9)
        assert out[s][2] == expected[2]


def test_pool_fit_probe_reports_zero_mismatches_for_private_state_and_counts_for_prebuilt_fitters():
    from benchmarks.harness.races import pool_fit_probe

    out = pool_fit_probe(n_q=8, workers=4)
    assert out['bare_mismatches'] == 0 and out['bare_errors'] == 0
    assert set(out) == {'bare_mismatches', 'bare_errors', 'prebuilt_mismatches', 'prebuilt_errors'}
    assert out['prebuilt_mismatches'] >= 0 and out['prebuilt_errors'] >= 0  # a hazard count, like the unit probe


def test_pool_fit_probe_keeps_the_error_when_a_driver_raises(monkeypatch):
    import benchmarks.harness.independent_fits_i as fits
    from benchmarks.harness.races import pool_fit_probe

    original = fits.fit_bare

    def broken(energy, y, sigma, workers):
        if workers > 1:
            raise RuntimeError('boom')
        return original(energy, y, sigma, 1)

    monkeypatch.setattr(fits, 'fit_bare', broken)
    out = pool_fit_probe(n_q=4, workers=2)
    assert out['bare_errors'] == 1 and 'boom' in out['error_details']['bare']
