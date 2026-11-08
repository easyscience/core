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
    native_fit_function: object = None  # f(x, p), p in get_free_parameters() order; None if not available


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
    return Workload(name, model, model, x, y, weights, n_free, native_fit_function=native)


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
    return Workload(
        f'multi-{n_datasets}', models, models, xs, ys, ws, 3 * n_datasets + 1, multi=True
    )


WORKLOADS: dict[str, Callable[[], Workload]] = {
    'synthetic-10': lambda: synthetic(10),
    'synthetic-100': lambda: synthetic(100),
    'synthetic-1000': lambda: synthetic(1000),
    'dependent-10x100': lambda: dependent_heavy(10, 100),
    'dependent-100x1000': lambda: dependent_heavy(100, 1000),
    'multi-4': lambda: multi_detector(4),
    'multi-64': lambda: multi_detector(64),
}
