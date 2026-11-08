"""
Independent per-Q fits (the notebook's ``fit_method="independent"``) with five drivers, answering: does
``scipp.curve_fit`` with ``unsafe_numpy_f=True`` and/or ``workers>1`` help?

    python -m benchmarks.harness.scipp_curve_fit --n-q 40 --repeats 3

Every Q is fitted separately with 3 free parameters (scale, delta fraction, Lorentzian width). Model, in meV:
``scale * (f * Gauss(sigma) + (1 - f) * Lorentz(width))``, written once with Scipp operations and once with NumPy, identical math.
Unbounded parameters, so every driver runs MINPACK ``lm`` (no bound transformation). Drivers:

1. stock ``Fitter`` (lmfit), one fit per Q, legacy ``Parameter`` model
2. ``ScipyFitter`` (scipy-direct engine), one fit per Q, native model
3. ``scipp.curve_fit`` default (Scipp-operation model)
4. ``scipp.curve_fit`` ``unsafe_numpy_f=True``
5. ``scipp.curve_fit`` ``unsafe_numpy_f=True, workers=W``
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np
import scipp as sc
from scipp.curve_fit import curve_fit

from easyscience import Fitter
from easyscience import Parameter
from easyscience.base_classes import ModelBase
from easyscience._fast.scipy_engine import ScipyFitter

SIGMA = 0.01  # meV, resolution
HBAR = 0.6582119569


def numpy_model(energy, scale, fraction, width):
    gauss = np.exp(-0.5 * (energy / SIGMA) ** 2) / (SIGMA * np.sqrt(2 * np.pi))
    lorentz = width / (np.pi * (energy**2 + width**2))
    return scale * (fraction * gauss + (1 - fraction) * lorentz)


def scipp_model(energy, scale, fraction, width):
    sigma = sc.scalar(SIGMA, unit='meV')
    gauss = sc.exp(-0.5 * (energy / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    lorentz = width / (np.pi * (energy**2 + width**2))
    return scale * (fraction * gauss + (1 - fraction) * lorentz)


def make_data(n_q: int, n_energy: int = 160, seed: int = 0):
    rng = np.random.default_rng(seed)
    energy = np.linspace(-0.4, 0.4, n_energy)
    q = np.linspace(0.3, 2.0, n_q)
    width = HBAR * 0.046 * q**2 / (1 + 0.046 * q**2 * 22.0)
    scale = rng.uniform(0.8, 1.2, size=n_q)
    truth = np.array([numpy_model(energy, s, 0.15, w) for s, w in zip(scale, width)])
    sigma = 0.02 * truth + 0.05
    y = truth + rng.normal(scale=sigma)
    return energy, y, sigma, width


START = (1.0, 0.3, 0.02)  # scale, fraction, width


def _stock(energy, y, sigma):
    out = []
    for yq, sq in zip(y, sigma):
        pars = {k: Parameter(v, fixed=False) for k, v in zip(('scale', 'fraction', 'width'), START)}

        class M(ModelBase):
            scale = property(lambda self: pars['scale'])
            fraction = property(lambda self: pars['fraction'])
            width = property(lambda self: pars['width'])

            def __call__(self, x):
                return numpy_model(x, pars['scale'].value, pars['fraction'].value, pars['width'].value)

        m = M()
        Fitter(m, m).fit(energy, yq, weights=1 / sq)
        out.append([pars[k].value for k in ('scale', 'fraction', 'width')])
    return np.array(out)


def _scipy_direct(energy, y, sigma):
    out = []
    for yq, sq in zip(y, sigma):
        pars = [Parameter(v, fixed=False) for v in START]

        class M(ModelBase):
            a = property(lambda self: pars[0])
            b = property(lambda self: pars[1])
            c = property(lambda self: pars[2])

        m = M()
        ScipyFitter(m, lambda x, p: numpy_model(x, p[0], p[1], p[2]), parameters=pars).fit(
            energy, yq, weights=1 / sq
        )
        out.append([p.value for p in pars])
    return np.array(out)


def _scipp(energy, y, sigma, unsafe, workers):
    da = sc.DataArray(
        sc.array(dims=['Q', 'energy'], values=y, variances=sigma**2),
        coords={'energy': sc.array(dims=['energy'], values=energy, unit='meV')},
    )
    p0 = {
        'scale': sc.scalar(START[0]),
        'fraction': sc.scalar(START[1]),
        'width': sc.scalar(START[2], unit='meV'),
    }
    popt, _ = curve_fit(
        ['energy'],
        numpy_model if unsafe else scipp_model,
        da,
        p0=p0,
        reduce_dims=['energy'],
        unsafe_numpy_f=unsafe,
        workers=workers,
    )
    return np.array([popt[k].values for k in ('scale', 'fraction', 'width')]).T


def measure(n_q: int = 40, repeats: int = 3, workers: int = 4) -> dict[str, dict[str, float]]:
    """Median seconds per driver for ``n_q`` independent fits; raises if the fitted values disagree (rtol 1e-3)."""
    energy, y, sigma, _ = make_data(n_q)
    drivers = {
        'stock Fitter (lmfit), loop': lambda: _stock(energy, y, sigma),
        'ScipyFitter, loop': lambda: _scipy_direct(energy, y, sigma),
        'scipp.curve_fit default': lambda: _scipp(energy, y, sigma, False, 1),
        'scipp.curve_fit unsafe_numpy_f': lambda: _scipp(energy, y, sigma, True, 1),
        f'scipp.curve_fit unsafe_numpy_f, workers={workers}': lambda: _scipp(energy, y, sigma, True, workers),
    }
    reference, rows = None, {}
    for label, driver in drivers.items():
        times, values = [], None
        for _ in range(repeats):
            start = time.perf_counter()
            values = driver()
            times.append(time.perf_counter() - start)
        if reference is None:
            reference = values
        np.testing.assert_allclose(values, reference, rtol=1e-3, err_msg=f'{label} disagrees with the first driver')
        rows[label] = {'median_s': statistics.median(times), 'min_s': min(times), 'max_s': max(times)}
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-q', type=int, default=40)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    print(f'{args.n_q} independent fits, 3 free parameters each, 160 points each')
    for label, row in measure(args.n_q, args.repeats, args.workers).items():
        print(f"{label:48s} median {row['median_s']:8.4f} s  (min {row['min_s']:.4f}, max {row['max_s']:.4f})")


if __name__ == '__main__':
    main()
