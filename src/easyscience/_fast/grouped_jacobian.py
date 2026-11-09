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
