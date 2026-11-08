# cython: boundscheck=False, wraparound=False, cdivision=True, language_level=3
cimport openmp
from cython.parallel cimport prange
from libc.math cimport exp


def serial(const double[:] x, const double[::1] p, double[::1] out):
    cdef Py_ssize_t i, k, n = x.shape[0], m = p.shape[0] // 3
    cdef double s, t
    for i in range(n):
        s = 0.0
        for k in range(m):
            t = (x[i] - p[3 * k + 1]) / p[3 * k + 2]
            s += p[3 * k] * exp(-0.5 * t * t)
        out[i] = s


def openmp(const double[:] x, const double[::1] p, double[::1] out):
    cdef Py_ssize_t i, k, n = x.shape[0], m = p.shape[0] // 3
    cdef double s, t
    for i in prange(n, nogil=True, schedule='static'):
        s = 0.0
        for k in range(m):
            t = (x[i] - p[3 * k + 1]) / p[3 * k + 2]
            s = s + p[3 * k] * exp(-0.5 * t * t)  # not `+=`: Cython would treat s as a reduction variable
        out[i] = s


def max_threads():
    """Threads an ``openmp`` call will use (from OMP_NUM_THREADS or the core count); lets the benchmark verify the setting."""
    return openmp.omp_get_max_threads()
