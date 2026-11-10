# Test G2: DREAM on realistic multi-spectrum QENS fits (plan, 2026-11-09)

## Why

Test G sampled 3- and 10-parameter models with no dependent parameters:
stock and fast DREAM were equal at 3 parameters and 1.35x apart at 10.
Realistic QENS fits are different in the way that matters for the stock
path: every spectrum is a dataset, the line widths are dependent
parameters, and every evaluation of the stock path writes all
`Parameter`s and runs the cascade. Test G cannot say anything about
that, so it cannot be generalised to it (developer, 2026-11-09). The
`Sampler` is also what dynamics will use for fits over several variables
(Q, T, B, ...).

## Cases (all multi-dataset, all with dependents; `benchmarks/harness/workloads.py`)

1. `qens-10`: 10 Q values, 13 free parameters, 10 dependent widths (one
   level).
2. `qens-40`: 40 Q values, 43 free parameters, 40 dependent widths.
3. `qens-qtb-40`: Q (5) x temperature (4) x field (2) = 40 spectra, 45
   free parameters (D0, tau0, a, frac, shift + 40 scales). Dependents
   three levels deep: `D_T` and `tau_T` per temperature (both depend on
   the slope `a`: a diamond), 20 widths per (Q, T), 2 field shifts.
   Native and legacy models are checked equal by the shared workload
   tests.

## Method

Stock side = what the public `Sampler` does: `reshape_datasets`,
`inject_x_multi`, `DreamSampler.run` (without the result trimming, which
is the same for both). Fast side = `FastDreamSampler` on the same
flattened data with the native functions. Both start from the same numpy
seed (BUMPS DREAM draws from numpy's global state); one seed per repeat,
three repeats, one pinned CPU, a discarded warm-up run for the numba
kernels. Run size: burn 10 generations + 10 sampled generations, chains
= ceil(10 x parameters), so about 2600 (qens-10), 8600 (qens-40) and
9000 (qens-qtb-40) model evaluations per run. These sizes are chosen to
bound the run time, not to converge: the question is cost per
evaluation, not posterior accuracy (Test H covers accuracy per second).

## Success criteria (before any number is read)

- Equality: for every repeat the two engines' draws agree, with the
  largest difference of the mean at most 0.25 pooled sigma (the gate of
  Test G); a speed-up is reported only for cases that pass, and the
  likelihoods are checked equal at random points in the unit tests.
- Speed: the fast engine is faster beyond the spread of the repeats.
  "Worth wiring into `Sampler`" needs at least 2x on qens-40 and on
  qens-qtb-40 (the realistic cases), not on qens-10 alone.

## Status

Built and unit-tested (workload, flattening, likelihood equality,
agreement function, summary rows). Not measured: the run is `g2-dream`
in `run_all` (group G2). Expected from the cost structure, not measured:
the stock path costs more than the fast one by the cascade, so a large
gain is possible; the equality gate and the repeats decide.
