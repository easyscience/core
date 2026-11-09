"""
Figure for ``benchmarks/ADR-fast.md``: measured speed-up over develop per configuration and QENS workload.
The numbers are copied from ``benchmarks/REPORT.md`` / ``RESULTS.md`` (nothing new is measured here).

    python -m benchmarks.harness.adr_plots [out_dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

WORKLOADS = ['qens-10', 'qens-40', 'qens-qtb-40']
# configuration: speed-up over develop (base median / head median), one CPU, quick local proof of concept
SPEEDUPS = {
    'J fast Parameter (lmfit)': [1.17, 1.08, 1.08],
    'X+C legacy adapter, compiled dependents': [2.86, 2.57, 3.00],
    'B native model (lmfit)': [3.78, 3.17, 3.63],
    'B + E fast names': [4.12, 3.59, 3.72],
    'B + scipy, plain finite differences': [3.50, 2.68, 1.84],
    'K native model, scipy, grouped Jacobian': [4.35, 6.21, 6.09],
}
AA_BAND = (0.94, 1.08)  # A/A noise band of the harness


def plot_speedups(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    width = 0.8 / len(SPEEDUPS)
    x = np.arange(len(WORKLOADS))
    for i, (label, values) in enumerate(SPEEDUPS.items()):
        bars = ax.bar(x + (i - (len(SPEEDUPS) - 1) / 2) * width, values, width, label=label)
        ax.bar_label(bars, fmt='%.1f', fontsize=7, padding=1)
    ax.axhspan(*AA_BAND, color='grey', alpha=0.3, label='A/A noise band (0.94-1.08)')
    ax.axhline(1.0, color='black', lw=0.8)
    ax.set_xticks(x, WORKLOADS)
    ax.set_ylabel('speed-up over develop (x)')
    ax.set_title('Measured speed-up per configuration (one CPU, local proof of concept)')
    ax.legend(fontsize=7, loc='upper left')
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == '__main__':
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    plot_speedups(out / 'adr_speedups.png')
