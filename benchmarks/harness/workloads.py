"""
Deterministic fit workloads for the A/B harness.

Each builder returns a fresh ``Workload`` (new ``Parameter`` objects, same seed, same data), so a
workload can be rebuilt for every timing repeat. The models are linear in their free parameters on
purpose: the benchmark is about the cost of parameter handling per evaluation, not about the cost of
a physics model, and a linear model converges in a handful of iterations on any parameter count.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from easyscience import Parameter
from easyscience.base_classes import ModelBase

_NOISE_SIGMA = 0.01
_BOUND = 10.0


@dataclass
class Workload:
    """
    Everything a fit needs.

    For ``multi=False`` the ``x``, ``y``, ``weights`` fields are arrays and ``obj`` / ``fit_function``
    a single model. For ``multi=True`` they are lists with one entry per dataset.
    """

    name: str
    obj: object
    fit_function: object
    x: object
    y: object
    weights: object
    n_free: int
    multi: bool = False
    native_fit_function: object = None  # f(x, p) (one per dataset if multi); None if not available
    native_parameters: object = None  # the free Parameters in the order p has; None if not available
    native_uses: object = None  # bool (n_spectra, n_parameters): spectrum i reads parameter j (multi only; Test K)


class _BasisModel(ModelBase):
    """
    ``y = basis @ coefficients (+ 1e-3 * sum(dependents))`` on a fixed grid.

    The basis is precomputed, so ``__call__`` ignores its ``x`` argument; the grid is fixed per
    workload. ``ModelBase`` discovers parameters through class-level names (``EasyBase.__dir__``
    ignores instance attributes), so ``_basis_model`` builds a subclass with one property per
    parameter: ``c0000``, ``c0001``, ... and ``d0000``, ... for dependents.
    """

    def __init__(self, basis: np.ndarray, coefficients: np.ndarray, n_dependents: int = 0):
        super().__init__()
        self._basis = basis
        self._named: dict[str, Parameter] = {}
        self._coefficients: list[Parameter] = []
        for i, value in enumerate(coefficients):
            parameter = Parameter(float(value), min=-_BOUND, max=_BOUND, fixed=False)
            self._named[f'c{i:04d}'] = parameter
            self._coefficients.append(parameter)
        self._dependents: list[Parameter] = []
        for j in range(n_dependents):
            dependent = Parameter(0.0)
            dependent.make_dependent_on('a * 2', {'a': self._coefficients[j % len(coefficients)]})
            self._named[f'd{j:04d}'] = dependent
            self._dependents.append(dependent)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        values = np.fromiter((p.value for p in self._coefficients), float, len(self._coefficients))
        y = self._basis @ values
        if self._dependents:
            y = y + 1e-3 * sum(d.value for d in self._dependents)
        return y

    def set_coefficients(self, values: np.ndarray) -> None:
        for parameter, value in zip(self._coefficients, values):
            parameter.value = float(value)


def _basis_model(
    basis: np.ndarray, coefficients: np.ndarray, n_dependents: int
) -> _BasisModel:
    names = [f'c{i:04d}' for i in range(len(coefficients))]
    names += [f'd{j:04d}' for j in range(n_dependents)]
    properties = {n: property(lambda self, n=n: self._named[n]) for n in names}
    return type('BasisModel', (_BasisModel,), properties)(basis, coefficients, n_dependents)


def _grid_and_basis(n_free: int, n_points: int) -> tuple[np.ndarray, np.ndarray]:
    # Midpoint grid: the cosine basis is orthogonal on it for n_free <= n_points.
    x = (np.arange(n_points) + 0.5) / n_points
    return x, np.cos(np.pi * np.outer(x, np.arange(n_free)))


def _linear(
    name: str, n_free: int, n_dependents: int, n_points: int | None, seed: int
) -> Workload:
    n_points = max(2000, 2 * n_free) if n_points is None else n_points
    rng = np.random.default_rng(seed)
    x, basis = _grid_and_basis(n_free, n_points)
    truth = rng.normal(size=n_free)
    model = _basis_model(basis, truth, n_dependents)
    y = model(x) + rng.normal(scale=_NOISE_SIGMA, size=n_points)
    model.set_coefficients(np.clip(truth + 0.3, -_BOUND, _BOUND))
    weights = np.full(n_points, 1.0 / _NOISE_SIGMA)
    native = (lambda x, p: basis @ p) if n_dependents == 0 else None
    return Workload(
        name, model, model, x, y, weights, n_free, native_fit_function=native,
        native_parameters=list(model._coefficients) if native else None,
    )


def synthetic(n_free: int, n_points: int | None = None, seed: int = 0) -> Workload:
    """
    Linear cosine-basis model with ``n_free`` free parameters and no dependents.

    Parameters
    ----------
    n_free : int
        Number of free parameters.
    n_points : int | None, default=None
        Number of data points; ``max(2000, 2 * n_free)`` when ``None``.
    seed : int, default=0
        Seed for truth coefficients and noise.

    Returns
    -------
    Workload
        Single-dataset workload.
    """
    return _linear(f'synthetic-{n_free}', n_free, 0, n_points, seed)


def dependent_heavy(
    n_free: int, n_dependents: int, n_points: int | None = None, seed: int = 0
) -> Workload:
    """
    As ``synthetic`` plus ``n_dependents`` asteval-dependent parameters.

    Each dependent is ``2 * free_parameter[j % n_free]`` and is read by the model, so every write of a
    free parameter triggers the observer cascade of its dependents.
    """
    return _linear(f'dependent-{n_free}x{n_dependents}', n_free, n_dependents, n_points, seed)


class _DetectorModel(ModelBase):
    """``y = c0 + c1 * x + c2 * x**2 + shared * sin(x)`` on a fixed grid."""

    def __init__(self, x: np.ndarray, coefficients: np.ndarray, shared: Parameter):
        super().__init__()
        self._x = x
        self._sin = np.sin(x)
        self._c0 = Parameter(float(coefficients[0]), min=-_BOUND, max=_BOUND, fixed=False)
        self._c1 = Parameter(float(coefficients[1]), min=-_BOUND, max=_BOUND, fixed=False)
        self._c2 = Parameter(float(coefficients[2]), min=-_BOUND, max=_BOUND, fixed=False)
        self._shared = shared

    @property
    def c0(self) -> Parameter:
        return self._c0

    @property
    def c1(self) -> Parameter:
        return self._c1

    @property
    def c2(self) -> Parameter:
        return self._c2

    @property
    def shared(self) -> Parameter:
        return self._shared

    def __call__(self, x: np.ndarray) -> np.ndarray:
        xs = self._x
        return self.c0.value + self.c1.value * xs + self.c2.value * xs**2 + self.shared.value * self._sin


def multi_detector(n_datasets: int, n_points: int = 500, seed: int = 0) -> Workload:
    """
    ``n_datasets`` detectors, each with 3 own free parameters, sharing one free parameter.

    Parameters
    ----------
    n_datasets : int
        Number of detectors (datasets).
    n_points : int, default=500
        Points per dataset.
    seed : int, default=0
        Seed for truth and noise.

    Returns
    -------
    Workload
        ``multi=True`` workload with lists for ``obj``, ``fit_function``, ``x``, ``y``, ``weights``.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 10.0, n_points)
    shared_truth = 1.5
    shared = Parameter(shared_truth + 0.3, min=-_BOUND, max=_BOUND, fixed=False)
    models, ys, xs, ws = [], [], [], []
    for _ in range(n_datasets):
        truth = rng.normal(size=3)
        model = _DetectorModel(x, truth + 0.3, shared)
        y = truth[0] + truth[1] * x + truth[2] * x**2 + shared_truth * np.sin(x)
        models.append(model)
        ys.append(y + rng.normal(scale=_NOISE_SIGMA, size=n_points))
        xs.append(x)
        ws.append(np.full(n_points, 1.0 / _NOISE_SIGMA))
    sin = np.sin(x)

    def native_for(i: int):
        base = 1 + 3 * i  # p = [shared, c0, c1, c2 of dataset 0, c0, c1, c2 of dataset 1, ...]
        return lambda xx, p: p[base] + p[base + 1] * x + p[base + 2] * x**2 + p[0] * sin

    order = [shared] + [q for m in models for q in (m.c0, m.c1, m.c2)]
    return Workload(
        f'multi-{n_datasets}', models, models, xs, ys, ws, 3 * n_datasets + 1, multi=True,
        native_fit_function=[native_for(i) for i in range(n_datasets)], native_parameters=order,
    )


# ---- workloads adapted from the DMSC school notebooks (ess-dmsc-dram/dmsc-school-notebooks, 5-analysis)

def _model_with(name_to_parameter: dict[str, Parameter], call) -> ModelBase:
    """A ``ModelBase`` exposing the given parameters as class-level properties, evaluated by ``call``."""

    class _Model(ModelBase):
        def __init__(self):
            super().__init__()
            self._named = dict(name_to_parameter)

        def __call__(self, x):
            return call(self, x)

    for key in name_to_parameter:
        setattr(_Model, key, property(lambda self, key=key: self._named[key]))
    return _Model()


def quadratic() -> Workload:
    """Notebook 1, intro: ``y = a x^2 + b x + c`` with 3 free parameters, 25 points, seed 123."""
    np.random.seed(123)
    a_true, b_true, c_true, n = -0.9594, 7.294, 3.102, 25
    x = np.linspace(0, 10, n)
    yerr = 1 + 1 * np.random.rand(n)
    y = a_true * x**2 + b_true * x + c_true
    y += np.abs(y) * 0.1 * np.random.randn(n)
    pars = {k: Parameter(v, fixed=False) for k, v in (('a', a_true), ('b', b_true), ('c', c_true))}
    model = _model_with(
        pars, lambda m, xx: m.a.value * xx**2 + m.b.value * xx + m.c.value
    )
    return Workload(
        'quadratic', model, model, x, y, 1 / yerr, 3,
        native_fit_function=lambda xx, p: p[0] * xx**2 + p[1] * xx + p[2],
        native_parameters=[pars['a'], pars['b'], pars['c']],
    )


def gaussian() -> Workload:
    """Notebook 1, exercise: amplitude * normal pdf(mu, sigma), 40 points, seed 1337, bounded start guesses."""
    np.random.seed(1337)
    n = 40
    x = np.linspace(-10, 10, n)
    mu = (np.random.rand(1) - 0.5) * 4
    sigma = np.random.rand(1) * 2 + 1
    amplitude = np.random.rand(1) * 20

    def shape(xx, a, m, s):
        return a * np.exp(-0.5 * ((xx - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))

    y = shape(x, amplitude, mu, sigma)
    y += 0.1 * np.random.rand(n) + 0.1 * y * np.random.rand(n)
    yerr = 0.1 * np.random.rand(n) + 0.1 * y * np.random.rand(n) + 0.05 + 0.05 * y
    pars = {
        'amplitude': Parameter(float(amplitude[0]) * 0.8, min=0.0, max=100.0, fixed=False),
        'mu': Parameter(float(mu[0]) + 0.5, min=-10.0, max=10.0, fixed=False),
        'sigma': Parameter(float(sigma[0]) * 1.2, min=0.1, max=10.0, fixed=False),
    }
    model = _model_with(
        pars, lambda m, xx: shape(xx, m.amplitude.value, m.mu.value, m.sigma.value)
    )
    return Workload(
        'gaussian', model, model, x, y, 1 / yerr, 3,
        native_fit_function=lambda xx, p: shape(xx, p[0], p[1], p[2]),
        native_parameters=[pars['amplitude'], pars['mu'], pars['sigma']],
    )


_HBAR = 0.6582119569  # meV ps
_RESOLUTION = 0.01  # meV, Gaussian sigma


def _qens_lineshape(energy, scale, delta_fraction, width):
    """``scale * (f * Gaussian(sigma) + (1 - f) * Voigt(sigma, width))`` on the energy axis (meV)."""
    from scipy.special import wofz

    norm = 1.0 / (_RESOLUTION * np.sqrt(2 * np.pi))
    gauss = norm * np.exp(-0.5 * (energy / _RESOLUTION) ** 2)
    voigt = norm * wofz((energy + 1j * width) / (_RESOLUTION * np.sqrt(2))).real
    return scale * (delta_fraction * gauss + (1 - delta_fraction) * voigt)


def _shared_and_own_scale(n_shared: int, n_spectra: int) -> np.ndarray:
    """Columns [shared..., scale_0 ... scale_{n-1}]: shared parameters are read by every spectrum, a scale by its own."""
    return np.hstack([np.ones((n_spectra, n_shared), bool), np.eye(n_spectra, dtype=bool)])


def qens(n_q: int, n_energy: int = 160, seed: int = 0) -> Workload:
    """
    Notebook 3b, step 4: simultaneous jump-diffusion fit over ``n_q`` Q values.

    Shared free parameters: diffusion coefficient ``D`` (A^2/ps), relaxation time ``tau`` (ps) and the
    elastic (delta) fraction; per-Q free scale. The Lorentzian width at each Q is a *dependent*
    parameter ``hbar * D * Q**2 / (1 + D * Q**2 * tau)`` (asteval on the legacy path), so every write
    of ``D`` or ``tau`` cascades to ``n_q`` dependents. Truth: D = 4.6e-10 m^2/s = 0.046 A^2/ps, tau = 22 ps.
    """
    rng = np.random.default_rng(seed)
    energy = np.linspace(-0.4, 0.4, n_energy)
    q_values = np.linspace(0.3, 2.0, n_q)
    d_true, tau_true, f_true = 0.046, 22.0, 0.15
    scales = rng.uniform(0.8, 1.2, size=n_q)
    D = Parameter(0.025, min=1e-4, max=1.0, fixed=False)
    tau = Parameter(18.0, min=1e-2, max=1e3, fixed=False)
    frac = Parameter(0.3, min=0.0, max=1.0, fixed=False)
    hbar = Parameter(_HBAR)

    def width_of(d, t, q):
        return _HBAR * d * q**2 / (1 + d * q**2 * t)

    models, xs, ys, ws, natives, scale_parameters = [], [], [], [], [], []
    for i, q in enumerate(q_values):
        truth = _qens_lineshape(energy, scales[i], f_true, width_of(d_true, tau_true, q))
        sigma = 0.02 * truth + 0.05
        ys.append(truth + rng.normal(scale=sigma))
        ws.append(1.0 / sigma)
        xs.append(energy)
        scale = Parameter(1.0, min=0.0, max=10.0, fixed=False)
        gamma = Parameter(0.0)
        q_parameter = Parameter(float(q))
        gamma.make_dependent_on(
            'hbar * D * Q**2 / (1 + D * Q**2 * tau)',
            {'hbar': hbar, 'D': D, 'Q': q_parameter, 'tau': tau},
        )
        models.append(
            _model_with(
                {'D': D, 'tau': tau, 'frac': frac, f'scale{i:03d}': scale, f'gamma{i:03d}': gamma},
                lambda m, xx, i=i: _qens_lineshape(
                    xx, m._named[f'scale{i:03d}'].value, m.frac.value, m._named[f'gamma{i:03d}'].value
                ),
            )
        )
        scale_parameters.append(scale)
        natives.append(
            lambda xx, p, i=i, q=float(q): _qens_lineshape(
                xx, p[3 + i], p[2], width_of(p[0], p[1], q)
            )
        )
    return Workload(
        f'qens-{n_q}', models, models, xs, ys, ws, 3 + n_q, multi=True,
        native_fit_function=natives, native_parameters=[D, tau, frac] + scale_parameters,
        native_uses=_shared_and_own_scale(3, n_q),
    )


def qens_qtb(n_q: int = 5, n_t: int = 4, n_b: int = 2, n_energy: int = 160, seed: int = 0) -> Workload:
    """
    Jump diffusion over a Q x temperature x field grid (one spectrum per grid point), the multi-variable case dynamics must support.

    Shared free parameters: ``D0``, ``tau0`` (at the reference temperature), a temperature slope ``a``, the elastic fraction and a
    field shift per tesla; free scale per spectrum. Dependents, three levels deep:
    ``D_T = D0 * (1 + a * (T - Tref) / Tref)`` and ``tau_T = tau0 / (1 + a * (T - Tref) / Tref)`` per temperature (both depend on
    ``a``: a diamond), the width ``hbar * D_T * Q**2 / (1 + D_T * Q**2 * tau_T)`` per (Q, T), and the line shift
    ``shift * B`` per field.
    """
    rng = np.random.default_rng(seed)
    energy = np.linspace(-0.4, 0.4, n_energy)
    q_values = np.linspace(0.3, 2.0, n_q)
    temperatures = np.linspace(150.0, 300.0, n_t)
    fields = np.linspace(0.0, 2.0, n_b)
    t_ref = 300.0
    truth = dict(d0=0.046, tau0=22.0, a=0.8, frac=0.15, shift=0.05)
    grid = [(q, t, b) for q in q_values for t in temperatures for b in fields]
    scales = rng.uniform(0.8, 1.2, size=len(grid))

    def width(d0, tau0, a, q, t):
        factor = 1 + a * (t - t_ref) / t_ref
        d, tau = d0 * factor, tau0 / factor
        return _HBAR * d * q**2 / (1 + d * q**2 * tau)

    D0 = Parameter(0.025, min=1e-4, max=1.0, fixed=False)
    tau0 = Parameter(18.0, min=1e-2, max=1e3, fixed=False)
    slope = Parameter(0.5, min=0.0, max=1.6, fixed=False)
    frac = Parameter(0.3, min=0.0, max=1.0, fixed=False)
    shift = Parameter(0.0, min=-1.0, max=1.0, fixed=False)
    hbar, tref = Parameter(_HBAR), Parameter(t_ref)
    d_of_t, tau_of_t, shift_of_b = {}, {}, {}
    for t in temperatures:
        t_parameter = Parameter(float(t))
        d_of_t[t], tau_of_t[t] = Parameter(0.0), Parameter(0.0)
        d_of_t[t].make_dependent_on('D0 * (1 + a * (T - Tref) / Tref)', {'D0': D0, 'a': slope, 'T': t_parameter, 'Tref': tref})
        tau_of_t[t].make_dependent_on('tau0 / (1 + a * (T - Tref) / Tref)', {'tau0': tau0, 'a': slope, 'T': t_parameter, 'Tref': tref})
    for b in fields:
        shift_of_b[b] = Parameter(0.0)
        shift_of_b[b].make_dependent_on('shift * B', {'shift': shift, 'B': Parameter(float(b))})
    gamma_of_qt = {}
    for q in q_values:
        for t in temperatures:
            gamma_of_qt[q, t] = Parameter(0.0)
            gamma_of_qt[q, t].make_dependent_on(
                'hbar * D * Q**2 / (1 + D * Q**2 * tau)', {'hbar': hbar, 'D': d_of_t[t], 'Q': Parameter(float(q)), 'tau': tau_of_t[t]})

    models, xs, ys, ws, natives, scale_parameters = [], [], [], [], [], []
    for i, (q, t, b) in enumerate(grid):
        line = _qens_lineshape(energy - truth['shift'] * b, scales[i], truth['frac'], width(truth['d0'], truth['tau0'], truth['a'], q, t))
        sigma = 0.02 * line + 0.05
        ys.append(line + rng.normal(scale=sigma))
        ws.append(1.0 / sigma)
        xs.append(energy)
        scale = Parameter(1.0, min=0.0, max=10.0, fixed=False)
        scale_parameters.append(scale)
        shared = {'D0': D0, 'tau0': tau0, 'a': slope, 'frac': frac, 'shift': shift,
                  f's{i:03d}': scale, f'g{i:03d}': gamma_of_qt[q, t], f'o{i:03d}': shift_of_b[b]}
        models.append(_model_with(shared, lambda m, xx, i=i: _qens_lineshape(
            xx - m._named[f'o{i:03d}'].value, m._named[f's{i:03d}'].value, m.frac.value, m._named[f'g{i:03d}'].value)))
        natives.append(lambda xx, p, i=i, q=float(q), t=float(t), b=float(b): _qens_lineshape(
            xx - p[4] * b, p[5 + i], p[3], width(p[0], p[1], p[2], q, t)))
    return Workload(
        f'qens-qtb-{len(grid)}', models, models, xs, ys, ws, 5 + len(grid), multi=True,
        native_fit_function=natives, native_parameters=[D0, tau0, slope, frac, shift] + scale_parameters,
        native_uses=_shared_and_own_scale(5, len(grid)),
    )


WORKLOADS: dict[str, Callable[[], Workload]] = {
    'synthetic-10': lambda: synthetic(10),
    'synthetic-100': lambda: synthetic(100),
    'synthetic-1000': lambda: synthetic(1000),
    'dependent-10x100': lambda: dependent_heavy(10, 100),
    'dependent-100x1000': lambda: dependent_heavy(100, 1000),
    'multi-4': lambda: multi_detector(4),
    'multi-64': lambda: multi_detector(64),
    'quadratic': quadratic,
    'gaussian': gaussian,
    'qens-10': lambda: qens(10),
    'qens-40': lambda: qens(40),
    'qens-qtb-40': qens_qtb,
}
