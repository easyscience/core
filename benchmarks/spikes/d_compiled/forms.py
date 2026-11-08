"""
The Gaussian-sum model ``y(x) = sum_k A_k exp(-0.5 ((x - c_k) / w_k)^2)`` in the forms of ``PLAN-test-d.md``.

Every form is ``f(x, p) -> y`` with ``x`` a float64 array and ``p = [A_0, c_0, w_0, A_1, ...]``.
Thread counts are fixed by the environment (``OMP_NUM_THREADS``, ``NUMBA_NUM_THREADS``) before this module is imported.
"""

from __future__ import annotations

import numba
import numpy as np
import scipp as sc

from benchmarks.spikes.d_compiled import gauss_cy_exact
from benchmarks.spikes.d_compiled import gauss_cy_fast


def numpy_loop(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    y = np.zeros_like(x, dtype=np.float64)
    for a, c, w in zip(p[0::3], p[1::3], p[2::3]):
        y += a * np.exp(-0.5 * ((x - c) / w) ** 2)
    return y


def scipp_vectorised(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    xs = sc.array(dims=['x'], values=np.asarray(x, dtype=np.float64))
    y = sc.zeros(dims=['x'], shape=xs.shape)
    for a, c, w in zip(p[0::3], p[1::3], p[2::3]):
        y += sc.scalar(float(a)) * sc.exp(-0.5 * ((xs - sc.scalar(float(c))) / sc.scalar(float(w))) ** 2)
    return y.values


def _kernel(x, a, c, w):
    return a * np.exp(-0.5 * ((x - c) / w) ** 2)


_scipp_kernel = sc.elemwise_func(_kernel, unit_func=lambda x, a, c, w: a)  # exp is not defined on units, so give the unit rule


def scipp_elemwise(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    xs = sc.array(dims=['x'], values=np.asarray(x, dtype=np.float64))
    y = sc.zeros(dims=['x'], shape=xs.shape)
    for a, c, w in zip(p[0::3], p[1::3], p[2::3]):
        y += _scipp_kernel(xs, sc.scalar(float(a)), sc.scalar(float(c)), sc.scalar(float(w)))
    return y.values


def _cython(function):
    def run(x, p):
        out = np.empty(len(x), dtype=np.float64)
        function(np.asarray(x, dtype=np.float64), np.ascontiguousarray(p, dtype=np.float64), out)
        return out

    return run


@numba.njit(fastmath=True)
def _numba_serial(x, p):
    out = np.empty(x.shape[0])
    for i in range(x.shape[0]):
        s = 0.0
        for k in range(p.shape[0] // 3):
            t = (x[i] - p[3 * k + 1]) / p[3 * k + 2]
            s += p[3 * k] * np.exp(-0.5 * t * t)
        out[i] = s
    return out


@numba.njit(fastmath=True, parallel=True)
def _numba_parallel(x, p):
    out = np.empty(x.shape[0])
    for i in numba.prange(x.shape[0]):
        s = 0.0
        for k in range(p.shape[0] // 3):
            t = (x[i] - p[3 * k + 1]) / p[3 * k + 2]
            s += p[3 * k] * np.exp(-0.5 * t * t)
        out[i] = s
    return out


def _numba(function):
    return lambda x, p: function(np.asarray(x, dtype=np.float64), np.ascontiguousarray(p, dtype=np.float64))


FORMS = {
    'numpy_loop': numpy_loop,
    'scipp_vectorised': scipp_vectorised,
    'scipp_elemwise': scipp_elemwise,
    'cython_exact': _cython(gauss_cy_exact.serial),
    'cython_exact_openmp': _cython(gauss_cy_exact.openmp),
    'cython_fastmath': _cython(gauss_cy_fast.serial),
    'cython_fastmath_openmp': _cython(gauss_cy_fast.openmp),
    'numba_fastmath': _numba(_numba_serial),
    'numba_fastmath_parallel': _numba(_numba_parallel),
}
PILOT = 'cython_fastmath_openmp'  # the fastest form; fits first with this to see whether the problem converges


# Threads a form really uses. NumPy ufuncs, the "serial" compiled forms and the Python loops are single-threaded by design;
# the Scipp forms are None because Scipp's C++ core may use its own threads (measured through cpu_per_wall instead).
ACTUAL_THREADS = {
    'cython_exact_openmp': gauss_cy_exact.max_threads,
    'cython_fastmath_openmp': gauss_cy_fast.max_threads,
    'numba_fastmath_parallel': numba.get_num_threads,
}


def actual_threads(name: str):
    """Threads the form is configured to use, 1 for single-threaded forms, ``None`` for the Scipp forms (unknown)."""
    if name.startswith('scipp'):
        return None
    return ACTUAL_THREADS[name]() if name in ACTUAL_THREADS else 1
