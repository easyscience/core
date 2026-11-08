import os
import time

import numpy as np
import pytest

from benchmarks.harness.threads_i import gil_forms
from benchmarks.harness.threads_i import thread_scaling

pytestmark = pytest.mark.skipif(os.cpu_count() < 4, reason='needs at least 4 CPUs')


def _sleeper():
    time.sleep(0.01)


def _busy_python():
    total = 0
    for i in range(60000):
        total += i * i
    return total


def _row(rows, threads):
    return next(r for r in rows if r['threads'] == threads)


def test_a_function_that_releases_the_gil_scales_with_threads():
    rows = thread_scaling(_sleeper, total_calls=40, thread_counts=(1, 4), repeats=2)
    assert _row(rows, 4)['speedup'] > 2.5


def test_a_pure_python_loop_does_not_scale_with_threads():
    rows = thread_scaling(_busy_python, total_calls=40, thread_counts=(1, 4), repeats=2)
    assert _row(rows, 4)['speedup'] < 1.6


def test_rows_report_threads_seconds_speedup_and_efficiency_and_restore_the_cpu_mask():
    before = os.sched_getaffinity(0)
    rows = thread_scaling(_sleeper, total_calls=8, thread_counts=(1, 2), repeats=1)
    assert os.sched_getaffinity(0) == before
    assert [r['threads'] for r in rows] == [1, 2]
    assert _row(rows, 1)['speedup'] == pytest.approx(1.0)
    assert _row(rows, 2)['efficiency'] == pytest.approx(_row(rows, 2)['speedup'] / 2)
    assert all(r['seconds'] > 0 for r in rows)


def test_total_calls_not_divisible_by_threads_still_runs_every_call():
    calls = []
    thread_scaling(lambda: calls.append(1), total_calls=7, thread_counts=(2, 3), repeats=1)
    assert len(calls) == 14  # 7 per thread count, repeats=1


def test_gil_forms_contains_the_expected_forms_and_each_returns_the_same_values():
    forms = gil_forms(n_points=200, n_gaussians=4)
    assert {'numpy_small', 'numpy_large', 'numba_gil_held', 'numba_nogil', 'cython_exact'} <= set(forms)
    reference = forms['numba_nogil']()
    for name in ('numba_gil_held', 'cython_exact'):
        np.testing.assert_allclose(forms[name](), reference, rtol=1e-12)
