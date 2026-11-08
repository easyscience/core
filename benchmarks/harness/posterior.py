"""
Reference posteriors, effective sample size and accuracy metrics for Test H (sampling backends).

For a model linear in its parameters, ``y = A p`` with Gaussian noise and a flat prior, the posterior is Gaussian in closed form, so
a sampler's accuracy can be measured against the exact answer, not against another sampler.
"""

from __future__ import annotations

import numpy as np

from benchmarks.harness.workloads import Workload
from benchmarks.harness.workloads import _grid_and_basis


def linear_design(workload: Workload) -> np.ndarray:
    """
    Design matrix ``A`` (points x parameters, in the order of ``native_parameters``) of a workload linear in its parameters.

    Raises
    ------
    ValueError
        If the workload has no linear design here (only ``quadratic`` and ``synthetic-*``).
    """
    x = workload.x
    if workload.name == 'quadratic':
        return np.stack([x**2, x, np.ones_like(x)], axis=1)
    if workload.name.startswith('synthetic'):
        return _grid_and_basis(workload.n_free, len(x))[1]
    raise ValueError(f'No linear design for workload {workload.name!r}.')


def linear_posterior(design: np.ndarray, y: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Mean and covariance of the Gaussian posterior of ``p`` for ``y = design @ p`` with likelihood ``exp(-sum((w (design p - y))^2) / 2)``.

    ``weights`` is the EasyScience convention, ``1 / sigma``. The flat prior's bounds are ignored: the caller checks that the mass lies inside.
    """
    squared = np.broadcast_to(np.asarray(weights, dtype=float) ** 2, y.shape)
    covariance = np.linalg.inv(design.T @ (squared[:, None] * design))
    return covariance @ (design.T @ (squared * y)), covariance


def effective_sample_size(samples: np.ndarray) -> np.ndarray:
    """
    Effective sample size per column of ``samples`` (draws x parameters) of one chain.

    Geyer's initial positive sequence of the autocorrelation (computed with an FFT): ``n / (2 * sum_k Gamma_k - 1)`` with
    ``Gamma_k`` the sums of consecutive autocorrelation pairs, truncated at the first non-positive or increasing pair.
    """
    samples = np.asarray(samples, dtype=float)
    n = samples.shape[0]
    result = np.empty(samples.shape[1])
    for column in range(samples.shape[1]):
        centred = samples[:, column] - samples[:, column].mean()
        spectrum = np.fft.rfft(centred, 2 * n)
        autocovariance = np.fft.irfft(spectrum * np.conj(spectrum))[:n] / n
        if autocovariance[0] <= 0:
            result[column] = np.nan
            continue
        rho = autocovariance / autocovariance[0]
        pairs = rho[: n - n % 2].reshape(-1, 2).sum(axis=1)
        total, previous = 0.0, np.inf
        for pair in pairs:
            if pair <= 0 or pair > previous:
                break
            total += pair
            previous = pair
        result[column] = n / (2.0 * total - 1.0)
    return result


def kish_effective_sample_size(weights: np.ndarray) -> float:
    """``(sum w)^2 / sum w^2``: how many equally weighted samples the weighted sample is worth (nested sampling output)."""
    weights = np.asarray(weights, dtype=float)
    return float(weights.sum() ** 2 / np.sum(weights**2))


def accuracy(samples: np.ndarray, mean_exact: np.ndarray, std_exact: np.ndarray, weights: np.ndarray | None = None) -> dict:
    """
    How far the (optionally weighted) sample is from the exact posterior.

    Returns ``max_mean_error_sigma`` (largest ``|mean - exact| / sigma_exact`` over parameters) and the smallest and largest
    ``std / std_exact``.
    """
    samples = np.asarray(samples, dtype=float)
    w = np.ones(len(samples)) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    mean = w @ samples
    std = np.sqrt(w @ (samples - mean) ** 2)
    return dict(
        max_mean_error_sigma=float(np.max(np.abs(mean - mean_exact) / std_exact)),
        std_ratio_min=float(np.min(std / std_exact)),
        std_ratio_max=float(np.max(std / std_exact)),
    )
