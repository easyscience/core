"""
Model-only time per fit for the QENS workloads, the extra measurement behind ``benchmarks/AMDAHL.md``.

    taskset -c 0 python -m benchmarks.harness.amdahl [qens-10 qens-40 qens-qtb-40]

Times one call of the native model over all spectra at the start values (median of 200) and multiplies it by the
evaluation count of the fit; both numbers are printed.
"""

from __future__ import annotations

import statistics
import sys
import time

import numpy as np

from benchmarks.harness.workloads import WORKLOADS


def model_call_seconds(workload, calls: int = 200) -> float:
    p = np.array([q.value for q in workload.native_parameters])
    pairs = list(zip(workload.native_fit_function, workload.x))
    times = []
    for _ in range(calls):
        start = time.perf_counter()
        for function, x in pairs:
            function(x, p)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def main() -> None:
    for name in sys.argv[1:] or ['qens-10', 'qens-40', 'qens-qtb-40']:
        workload = WORKLOADS[name]()
        print(f'{name}  n_params {len(workload.native_parameters)}  n_spectra {len(workload.x)}  '
              f'model_call_s {model_call_seconds(workload):.6f}')


if __name__ == '__main__':
    main()
