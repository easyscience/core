"""
Figures for ``benchmarks/AMDAHL.md``; the numbers are the measured ones recorded in ``benchmarks/RESULTS.md`` and ``AMDAHL.md``.

    python -m benchmarks.harness.amdahl_plots [out_dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# workload: (parameters, develop fit s, fast-path fit s, evaluations, model call s)
DATA = {
    'qens-10': (13, 0.176, 0.047, 57, 0.000292),
    'qens-40': (43, 1.481, 0.468, 221, 0.001169),
    'qens-qtb-40': (45, 4.667, 1.287, 740, 0.001191),
}

MEASURED = {'qens-10': 3.78, 'qens-40': 3.17, 'qens-qtb-40': 3.63}  # speed-ups from the comparison JSON (medians of 15 fits, unrounded)


def shares():
    for name, (n_params, develop, fast, evaluations, call) in DATA.items():
        model = evaluations * call
        yield name, n_params, develop, fast, model


def plot_time_split(path: Path) -> None:
    """Seconds per fit, split into model and everything else, for develop and for the fast path."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, (name, _, develop, fast, model) in zip(axes, shares()):
        ax.bar(['develop', 'fast path'], [model, model], color='#2a7ab0', label='model')
        ax.bar(['develop', 'fast path'], [develop - model, fast - model], bottom=[model, model], color='#d9a441', label='everything else')
        ax.set_title(f'{name}  ({MEASURED[name]:.2f}x)')
        ax.set_ylabel('seconds per fit')
        for x, total in enumerate([develop, fast]):
            ax.text(x, total, f'{model / total:.0%} model', ha='center', va='bottom', fontsize=8)
        ax.set_ylim(0, develop * 1.15)
    axes[0].legend(loc='upper right', fontsize=8)
    fig.suptitle('Where the fit time goes (one CPU, local proof of concept)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def plot_ceilings(path: Path) -> None:
    """Amdahl ceiling of threading the model against the thread count, with the 12-thread machine marked."""
    threads = np.arange(1, 25)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, n_params, _, fast, model in shares():
        p = model / fast * n_params / (n_params + 1)  # Jacobian calls are P/(P+1) of the model calls
        ax.plot(threads, 1 / ((1 - p) + p / threads), label=f'{name}  p = {p:.2f}, limit {1 / (1 - p):.1f}x')
    ax.plot(threads, threads, color='grey', ls=':', label='ideal')
    ax.axvline(12, color='grey', lw=0.8)
    ax.text(12.2, 1.1, '12 threads\n(this machine)', fontsize=8)
    ax.set_xlabel('threads')
    ax.set_ylabel('speed-up of the fast path (ceiling)')
    ax.set_ylim(1, 6)
    ax.set_title('Amdahl ceiling for threading the model')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def plot_progress(path: Path) -> None:
    """Achieved speed-up against the ceiling for removing all non-model work."""
    names = list(DATA)
    achieved = [MEASURED[n] for n in names]
    ceiling = [develop / model for _, _, develop, _, model in shares()]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(x - 0.2, achieved, 0.4, label='achieved (fast path, lmfit kept)', color='#2a7ab0')
    ax.bar(x + 0.2, ceiling, 0.4, label='ceiling (all non-model work removed)', color='#bbbbbb')
    for i, (a, c) in enumerate(zip(achieved, ceiling)):
        ax.text(i - 0.2, a, f'{a:.1f}x', ha='center', va='bottom', fontsize=8)
        ax.text(i + 0.2, c, f'{c:.1f}x', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylabel('speed-up over develop')
    ax.set_title('How much of the possible gain is taken')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'benchmarks/figures')
    out.mkdir(parents=True, exist_ok=True)
    plot_time_split(out / 'amdahl_time_split.png')
    plot_progress(out / 'amdahl_gain_vs_ceiling.png')
    plot_ceilings(out / 'amdahl_thread_ceiling.png')


if __name__ == '__main__':
    main()
