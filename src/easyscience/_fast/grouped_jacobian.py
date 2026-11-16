# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""
Grouped finite-difference Jacobian for multi-spectrum fits.

Parameters that are read by different spectra can be perturbed in the
same model call: each column is then filled only in the rows of the
spectra that read it. A fit with 40 per-spectrum scales and 3 shared
parameters needs 4 calls per Jacobian instead of 43.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence

import numpy as np

_STEP = np.sqrt(np.finfo(float).eps)  # scipy's '2-point' relative step
_CHECK_TOLERANCE = 5e-3  # per-spectrum relative prediction error that triggers the dense check


def column_groups(uses: np.ndarray) -> list[np.ndarray]:
    """
    Group parameter columns that no spectrum shares.

    Parameters
    ----------
    uses : np.ndarray
        Boolean ``(n_spectra, n_params)``; ``uses[i, j]`` is true when
        spectrum ``i`` reads parameter ``j``.

    Returns
    -------
    list[np.ndarray]
        Column indices per group (greedy, ascending columns, first group
        that fits).

    Raises
    ------
    ValueError
        If ``uses`` is not 2-D or a column is read by no spectrum (its
        Jacobian column would be zero).
    """
    uses = np.asarray(uses, dtype=bool)
    if uses.ndim != 2:
        raise ValueError(f'`uses` must be 2-D (n_spectra, n_params), got shape {uses.shape}.')
    unread = np.flatnonzero(~uses.any(axis=0))
    if unread.size:
        raise ValueError(f'parameter column(s) {unread.tolist()} are read by no spectrum.')
    groups: list[list[int]] = []
    taken: list[np.ndarray] = []
    for j in range(uses.shape[1]):
        for members, rows in zip(groups, taken):
            if not (rows & uses[:, j]).any():
                members.append(j)
                rows |= uses[:, j]
                break
        else:
            groups.append([j])
            taken.append(uses[:, j].copy())
    return [np.array(members) for members in groups]


def _inside(
    p: np.ndarray, step: np.ndarray, bounds: tuple[np.ndarray, np.ndarray] | None
) -> np.ndarray:
    """
    ``step`` with its sign flipped where ``p + step`` would leave the
    bounds (as scipy does).
    """
    if bounds is None:
        return step
    step = np.where(p + step > bounds[1], -np.abs(step), step)
    return np.where(p + step < bounds[0], np.abs(step), step)


def _forward_steps(p: np.ndarray, bounds: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    """
    Scipy's '2-point' step ``sqrt(eps) * sign(p) * max(1, |p|)``, taken
    backwards where it would leave the bounds.
    """
    return _inside(p, _STEP * np.where(p >= 0, 1.0, -1.0) * np.maximum(1.0, np.abs(p)), bounds)


def make_jacobian(
    residual: Callable[[np.ndarray], np.ndarray],
    uses: np.ndarray,
    sizes: Sequence[int],
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Build ``jac(p)`` for a residual that concatenates the spectra
    (spectrum ``i`` has ``sizes[i]`` rows).

    The returned function has an attribute ``jac.residual``: a caching
    wrapper of ``residual`` that the optimiser must call, so that the
    Jacobian reuses the residual already computed at the same ``p`` (one
    call saved per Jacobian). Forward differences with scipy's step
    ``sqrt(eps) * sign(p) * max(1, |p|)``; with
    ``bounds=(lower, upper)`` a step that would leave the bounds is
    taken backwards, as scipy does.


    Parameters
    ----------
    residual : Callable[[np.ndarray], np.ndarray]
        Residual of all spectra concatenated, as a function of the
        parameter vector.
    uses : np.ndarray
        Boolean ``(n_spectra, n_params)``; ``uses[i, j]`` is true when
        spectrum ``i`` reads parameter ``j``.
    sizes : Sequence[int]
        Number of residual rows of each spectrum.
    bounds : tuple[np.ndarray, np.ndarray] | None, default=None
        Lower and upper bounds; a step that would leave them is taken
        backwards.

    Returns
    -------
    Callable[[np.ndarray], np.ndarray]
        ``jac(p)`` returning the ``(sum(sizes), n_params)`` Jacobian,
        with the caching residual as ``jac.residual``.

    Raises
    ------
    ValueError
        At construction if ``uses`` and ``sizes`` disagree; when called
        if ``p`` does not have one entry per column of ``uses`` or the
        residual does not have ``sum(sizes)`` entries (the Jacobian
        would silently miss columns or rows).
    """
    uses = np.asarray(uses, dtype=bool)
    groups = column_groups(uses)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    if uses.shape[0] != len(sizes):
        raise ValueError(f'`uses` has {uses.shape[0]} spectra but `sizes` has {len(sizes)}.')
    rows_of = [
        np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in np.flatnonzero(uses[:, j])])
        for j in range(uses.shape[1])
    ]
    cache: dict = {}

    def cached(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if 'p' not in cache or not np.array_equal(cache['p'], p):
            r = np.array(
                residual(p), dtype=float
            )  # a copy: the model may return a buffer it reuses
            if r.shape != (offsets[-1],):
                raise ValueError(
                    f'the residual has shape {r.shape} but `sizes` add up to ({offsets[-1]},).'
                )
            cache['p'], cache['r'] = p.copy(), r
        return cache['r'].copy()  # a caller (scipy's robust loss) may scale the residual in place

    def jac(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if p.size != uses.shape[1]:
            raise ValueError(
                f'{p.size} parameter values but `uses` has {uses.shape[1]} parameter columns.'
            )
        r0 = cached(p)
        out = np.zeros((offsets[-1], p.size))
        h = _forward_steps(p, bounds)
        for group in groups:
            shifted = p.copy()
            shifted[group] += h[group]
            r = np.asarray(residual(shifted))
            for j in group:
                rows = rows_of[j]
                out[rows, j] = (r[rows] - r0[rows]) / (
                    (p[j] + h[j]) - p[j]
                )  # the step actually taken
        return out

    jac.residual = cached
    return jac


def _require_finite(values: np.ndarray, where: np.ndarray) -> None:
    if not np.isfinite(values).all():
        raise ValueError(
            f'the residual or its difference is not finite near p={np.array2string(where, threshold=6)}: the declared pattern '
            'cannot be verified. Pass `bounds` that keep the model inside its domain.'
        )


def check_pattern(
    residual: Callable[[np.ndarray], np.ndarray],
    p: np.ndarray,
    uses: np.ndarray,
    sizes: Sequence[int],
    rtol: float = 1e-8,
    directions: int = 2,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """
    Raise if a parameter changes rows of a spectrum that ``uses`` does
    not declare for it.

    A wrong pattern otherwise gives a fit that reports success with the
    wrong parameters. At ``p`` and at one random point nearby (within
    ``bounds`` if given; a dependence that vanishes at one point is seen
    at the other) the grouped Jacobian must predict the residual change
    for a few random small steps of all parameters at once
    (``groups + 1 + directions`` model calls per point). The steps have
    random signs *and* random magnitudes: equal magnitudes would let an
    undeclared leak cancel exactly against the declared column that
    shares its rows. Only if the prediction fails, one dense
    forward-difference Jacobian (``n_params`` more calls) names the
    offending columns. Steps never leave ``bounds``. Declaring more than
    is read is allowed (it only costs groups).


    Parameters
    ----------
    residual : Callable[[np.ndarray], np.ndarray]
        Residual of all spectra concatenated.
    p : np.ndarray
        Parameter vector at which the pattern is checked.
    uses : np.ndarray
        Declared boolean ``(n_spectra, n_params)`` pattern.
    sizes : Sequence[int]
        Number of residual rows of each spectrum.
    rtol : float, default=1e-8
        Derivative below this fraction of the largest one is not counted
        as a dependence.
    directions : int, default=2
        Number of random step directions tried per check point.
    bounds : tuple[np.ndarray, np.ndarray] | None, default=None
        Lower and upper bounds that the steps and the second point stay
        within.

    Raises
    ------
    ValueError
        If the pattern misses a dependence (the message names the
        columns), if ``p`` does not match ``uses``, or if the residual
        is not finite at a point that must be checked (a NaN would hide
        a wrong pattern).

    Notes
    -----
    Limitations: a dependence that vanishes at both points is not seen;
    a cross-term below about 0.5 % of the change of its spectrum
    (``_CHECK_TOLERANCE``) or below ``rtol`` of the largest derivative
    is not seen.
    """
    p = np.asarray(p, dtype=float)
    uses = np.asarray(uses, dtype=bool)
    if uses.ndim != 2 or p.size != uses.shape[1]:
        raise ValueError(
            f'{p.size} parameter values but `uses` has shape {uses.shape}: one column per parameter is needed.'
        )
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    rng = np.random.default_rng(0)
    other = p + 0.2 * np.maximum(1.0, np.abs(p)) * rng.uniform(-1.0, 1.0, p.size)
    if bounds is not None:
        other = np.clip(other, bounds[0], bounds[1])
    for point in (p, other):
        jac = make_jacobian(residual, uses, sizes, bounds=bounds)
        r0 = jac.residual(point)
        _require_finite(r0, point)
        jacobian = jac(point)
        _require_finite(jacobian, point)
        suspicious = False
        for _ in range(directions):
            step = (
                rng.choice([-1.0, 1.0], size=p.size)
                * rng.uniform(0.5, 1.5, size=p.size)
                * 1e-6
                * np.maximum(1.0, np.abs(point))
            )
            step = _inside(point, step, bounds)
            actual = np.asarray(residual(point + step)) - r0
            _require_finite(actual, point + step)
            error = actual - jacobian @ step
            # per spectrum: a missed entry is a large share of its own block; the forward-difference error of a correct Jacobian is ~1e-4
            suspicious |= any(
                np.linalg.norm(error[a:b])
                > _CHECK_TOLERANCE * np.linalg.norm(actual[a:b]) + 1e-300
                for a, b in zip(offsets[:-1], offsets[1:])
            )
        if not suspicious:
            continue
        h = _forward_steps(point, bounds)
        dense = np.empty((r0.size, p.size))
        for j in range(p.size):
            shifted = point.copy()
            shifted[j] += h[j]
            dense[:, j] = (np.asarray(residual(shifted)) - r0) / ((point[j] + h[j]) - point[j])
        _require_finite(dense, point)
        declared = np.zeros_like(dense, dtype=bool)
        for i in range(len(sizes)):
            declared[offsets[i] : offsets[i + 1]] = uses[i]
        scale = max(np.abs(dense).max(), np.finfo(float).tiny)
        missed = np.flatnonzero((np.abs(dense) * ~declared > rtol * scale).any(axis=0))
        if (
            missed.size
        ):  # none missed: the prediction error was finite-difference noise, not a wrong pattern
            raise ValueError(
                f'declared pattern misses parameter(s) {missed.tolist()}: they change rows of spectra that `uses` does not list for them.'
            )
