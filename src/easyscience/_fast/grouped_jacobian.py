"""
Grouped finite-difference Jacobian for multi-spectrum fits (Test K, ``benchmarks/PLAN-test-k.md``).

Parameters that are read by different spectra can be perturbed in the same model call: each column is then filled only in
the rows of the spectra that read it. A fit with 40 per-spectrum scales and 3 shared parameters needs 4 calls per Jacobian
instead of 43.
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
        Boolean ``(n_spectra, n_params)``; ``uses[i, j]`` is true when spectrum ``i`` reads parameter ``j``.

    Returns
    -------
    list[np.ndarray]
        Column indices per group (greedy, ascending columns, first group that fits).

    Raises
    ------
    ValueError
        If ``uses`` is not 2-D or a column is read by no spectrum (its Jacobian column would be zero).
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


def make_jacobian(
    residual: Callable[[np.ndarray], np.ndarray], uses: np.ndarray, sizes: Sequence[int]
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Build ``jac(p)`` for a residual that concatenates the spectra (spectrum ``i`` has ``sizes[i]`` rows).

    The returned function has an attribute ``jac.residual``: a caching wrapper of ``residual`` that the optimiser must
    call, so that the Jacobian reuses the residual already computed at the same ``p`` (one call saved per Jacobian).
    Forward differences with scipy's step ``sqrt(eps) * sign(p) * max(1, |p|)``.
    """
    uses = np.asarray(uses, dtype=bool)
    groups = column_groups(uses)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    if uses.shape[0] != len(sizes):
        raise ValueError(f'`uses` has {uses.shape[0]} spectra but `sizes` has {len(sizes)}.')
    rows_of = [np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in np.flatnonzero(uses[:, j])]) for j in range(uses.shape[1])]
    cache: dict = {}

    def cached(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if 'p' not in cache or not np.array_equal(cache['p'], p):
            cache['p'], cache['r'] = p.copy(), np.asarray(residual(p))
        return cache['r']

    def jac(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        r0 = cached(p)
        out = np.zeros((offsets[-1], p.size))
        h = _STEP * np.where(p >= 0, 1.0, -1.0) * np.maximum(1.0, np.abs(p))
        for group in groups:
            shifted = p.copy()
            shifted[group] += h[group]
            r = np.asarray(residual(shifted))
            for j in group:
                rows = rows_of[j]
                out[rows, j] = (r[rows] - r0[rows]) / ((p[j] + h[j]) - p[j])  # the step actually taken
        return out

    jac.residual = cached
    return jac


def check_pattern(
    residual: Callable[[np.ndarray], np.ndarray], p: np.ndarray, uses: np.ndarray, sizes: Sequence[int],
    rtol: float = 1e-8, directions: int = 3,
) -> None:
    """
    Raise if a parameter changes rows of a spectrum that ``uses`` does not declare for it.

    A wrong pattern otherwise gives a fit that reports success with the wrong parameters. The check is cheap: the grouped Jacobian at ``p``
    must predict the residual change for a few random small steps of all parameters at once (``groups + 1 + directions`` model calls).
    Only if that fails, one dense forward-difference Jacobian (``n_params`` more calls) names the offending columns.
    Shortcut: only the point ``p`` is checked, so a dependence whose derivative vanishes there is not seen; declaring more than is read
    is allowed (it only costs groups).
    """
    p = np.asarray(p, dtype=float)
    uses = np.asarray(uses, dtype=bool)
    r0 = np.asarray(residual(p))
    jacobian = make_jacobian(residual, uses, sizes)(p)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    rng = np.random.default_rng(0)
    suspicious = False
    for _ in range(directions):
        step = rng.choice([-1.0, 1.0], size=p.size) * 1e-6 * np.maximum(1.0, np.abs(p))
        actual = np.asarray(residual(p + step)) - r0
        error = actual - jacobian @ step
        # per spectrum: a missed entry is a large share of its own block; the forward-difference error of a correct Jacobian is ~1e-4
        suspicious |= any(
            np.linalg.norm(error[a:b]) > _CHECK_TOLERANCE * np.linalg.norm(actual[a:b]) + 1e-300 for a, b in zip(offsets[:-1], offsets[1:])
        )
    if not suspicious:
        return
    h = _STEP * np.where(p >= 0, 1.0, -1.0) * np.maximum(1.0, np.abs(p))
    dense = np.empty((r0.size, p.size))
    for j in range(p.size):
        shifted = p.copy()
        shifted[j] += h[j]
        dense[:, j] = (np.asarray(residual(shifted)) - r0) / ((p[j] + h[j]) - p[j])
    declared = np.zeros_like(dense, dtype=bool)
    for i in range(len(sizes)):
        declared[offsets[i] : offsets[i + 1]] = uses[i]
    scale = max(np.abs(dense).max(), np.finfo(float).tiny)
    missed = np.flatnonzero((np.abs(dense) * ~declared > rtol * scale).any(axis=0))
    if missed.size:  # none missed: the prediction error was finite-difference noise, not a wrong pattern
        raise ValueError(f'declared pattern misses parameter(s) {missed.tolist()}: they change rows of spectra that `uses` does not list for them.')
