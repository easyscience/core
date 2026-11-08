"""
How much of a fit is lmfit itself? Same native model, same start values, four drivers:

    python -m benchmarks.harness.lmfit_overhead synthetic-100

1. ``FastFitter``                      (lmfit, covariance estimate on: the default)
2. ``FastFitter`` with calc_covar=False (a NO-OP for leastsq in this lmfit: the covariance comes from MINPACK
   regardless; kept to show that, see RESULTS.md)
2b. ``FastFitter`` with lmfit's uncertainty step stubbed out (MEASUREMENT ONLY: stderr are then None)
3. ``scipy.optimize.least_squares``    (method 'lm', the same MINPACK routine lmfit's leastsq wraps)
4. ``scipy.optimize.least_squares``    (method 'trf', with the bounds, as a bounded alternative)

Prints median seconds over ``--repeats`` fits, evaluations and chi2 for each. Same workloads as the A/B harness.
"""

from __future__ import annotations

import argparse
import statistics
from contextlib import contextmanager
import time

import numpy as np
from lmfit.minimizer import Minimizer
from scipy.optimize import least_squares

from benchmarks.harness.workloads import WORKLOADS
from easyscience._fast.fast_fitter import FastFitter


def _lmfit(workload, calc_covar: bool) -> tuple[float, int, float]:
    fitter = FastFitter(workload.obj, workload.native_fit_function, parameters=workload.native_parameters)
    kwargs = {} if calc_covar else {'engine_kwargs': {'calc_covar': False}}
    start = time.perf_counter()
    result = fitter.fit(workload.x, workload.y, weights=workload.weights, **kwargs)
    return time.perf_counter() - start, int(result.n_evaluations), float(result.chi2)


@contextmanager
def _without_uncertainty_step():
    """Measurement only: skip lmfit's stderr/correlation step (``uncertainties`` package) for the block."""
    original = Minimizer._calculate_uncertainties_correlations
    Minimizer._calculate_uncertainties_correlations = lambda self: None
    try:
        yield
    finally:
        Minimizer._calculate_uncertainties_correlations = original


def _lmfit_no_uncertainty(workload) -> tuple[float, int, float]:
    with _without_uncertainty_step():
        return _lmfit(workload, True)


def _scipy(workload, method: str) -> tuple[float, int, float]:
    parameters = workload.native_parameters
    p0 = np.array([q.value for q in parameters])
    low = np.array([q.min for q in parameters])
    high = np.array([q.max for q in parameters])
    function, x, y, w = workload.native_fit_function, workload.x, workload.y, workload.weights

    def residual(p):
        return (function(x, p) - y) * w

    start = time.perf_counter()
    if method == 'lm':
        result = least_squares(residual, p0, method='lm')
    else:
        result = least_squares(residual, p0, bounds=(low, high), method=method)
    return time.perf_counter() - start, int(result.nfev), float(np.sum(result.fun**2))


DRIVERS = {
    'lmfit (covar on)': lambda w: _lmfit(w, True),
    'lmfit (calc_covar=False)': lambda w: _lmfit(w, False),
    'lmfit (uncertainty step stubbed)': _lmfit_no_uncertainty,
    'scipy least_squares lm': lambda w: _scipy(w, 'lm'),
    'scipy least_squares trf (bounded)': lambda w: _scipy(w, 'trf'),
}


def measure(name: str, repeats: int = 5) -> dict[str, dict[str, float]]:
    """Median seconds, evaluations and chi2 per driver for single-dataset workload ``name``."""
    rows = {}
    for label, driver in DRIVERS.items():
        runs = [driver(WORKLOADS[name]()) for _ in range(repeats)]
        rows[label] = {
            'median_s': statistics.median(r[0] for r in runs),
            'evaluations': runs[0][1],
            'chi2': runs[0][2],
        }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    print(f'{args.name}  (single dataset, native model)')
    for label, row in measure(args.name, args.repeats).items():
        print(f"{label:36s} {row['median_s']:9.4f} s  evals {row['evaluations']:6d}  chi2 {row['chi2']:.6g}")


if __name__ == '__main__':
    main()
