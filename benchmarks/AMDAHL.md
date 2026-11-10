# Where is the bottleneck? Amdahl's law on the QENS fits (quick local proof of concept, 2026-11-09)

Amdahl's law: if a fraction `p` of the run time is sped up by a factor
`s`, the whole run is faster by `1 / ((1-p) + p/s)`. The limit for
`s -> infinity` is `1/(1-p)`: 50% parallelisable gives at most 2x, 95%
gives at most 20x. With `N` threads the ceiling is `1 / ((1-p) + p/N)`.
One machine (6 cores, 12 threads), one CPU for every measurement, no
repeats beyond those in `RESULTS.md`. Treat every figure as an
indication for the ADR discussion.

## Inputs (measured)

|                                                      | qens-10   | qens-40   | qens-qtb-40 | source                         |
| ---------------------------------------------------- | --------- | --------- | ----------- | ------------------------------ |
| free parameters `P`                                  | 13        | 43        | 45          | `benchmarks/harness/amdahl.py` |
| develop fit time (s)                                 | 0.176     | 1.481     | 4.667       | `RESULTS.md` QENS core re-run  |
| fast fit time, lmfit kept (B) (s)                    | 0.047     | 0.468     | 1.287       | same                           |
| model evaluations in a fit (lmfit counts every call) | 57        | 221       | 740         | same                           |
| one native model call over all spectra (s)           | 0.000292  | 0.001169  | 0.001191    | `amdahl.py`, median of 200     |
| **model time per fit** = evaluations x call (s)      | **0.017** | **0.258** | **0.881**   | product                        |

## What the develop time is made of

| share of the develop time                                                                             | qens-10 | qens-40 | qens-qtb-40 |
| ----------------------------------------------------------------------------------------------------- | ------- | ------- | ----------- |
| the model itself (cannot be removed)                                                                  | 9%      | 17%     | 19%         |
| everything else (Parameter bookkeeping, lmfit residual wrapper, dependency evaluation, unit handling) | 91%     | 83%     | 81%         |

**First bottleneck, now mostly removed.** Everything except the model is
81-91% of the develop time. Removing all of it would give at most 10.6x,
5.7x and 5.3x (`develop / model time`). The fast native path achieved
3.78x, 3.17x and 3.63x, so it has taken about 56%, 66% and 77% of the
possible gain on a log scale (`log(achieved)/log(ceiling)`); the rest is
what lmfit itself still costs per evaluation (see below).

![Seconds per fit, split into model and everything else](figures/amdahl_time_split.png)

![What the fit spends time on, from one profile](figures/amdahl_profile.png)

"Everything else" in the first figure is a remainder (fit time minus
evaluations x one model call). One `cProfile` run of a `qens-40` fit
(one CPU; profiling inflates call-heavy code, develop 3.4 s profiled
against 1.48 s real, so read the shares as indicative) splits it:
**unique-name generation is 58% of the develop fit and 30% of the fast
path** (1280 temporary `Parameter`s are still created per fast fit, by
asteval evaluating the dependents in the write-back after convergence,
each paying the registry scan); the model is 9% and 39%. Measured gain
of removing it (Test E on top of B): 4.12x / 3.59x / 3.72x against 3.78x
/ 3.17x / 3.63x, i.e. about +9% / +13% / +2%, much less than the profile
share suggests.

![Achieved speed-up against the ceiling](figures/amdahl_gain_vs_ceiling.png)

## What is left in the fast path (B)

| share of the fast-path time                                                                  | qens-10 | qens-40 | qens-qtb-40 |
| -------------------------------------------------------------------------------------------- | ------- | ------- | ----------- |
| the model                                                                                    | 35%     | 55%     | 68%         |
| optimiser (lmfit/MINPACK linear algebra and bookkeeping), residual assembly, Python overhead | 65%     | 45%     | 32%         |

Cross-check: in the same-run Test C (`RESULTS.md` item 5), scipy
`least_squares(method='lm')` on the same model needs 0.029 s (qens-10)
and 0.419 s (qens-40) in total against 0.047 s and 0.468 s for the fast
lmfit path. The remaining non-model time of the fast path (0.030 s and
0.21 s) is therefore partly lmfit and partly the residual assembly and
Python around the model, and the lmfit part is at most the 0.02-0.05 s
difference to scipy. Those differences are of the size of the run-to-run
noise (+/- 0.1-0.2 s on qens-40), so the split of the non-model part is
not established.

**Second bottleneck: the model call.** As the model grows (more spectra,
more parameters) the fit becomes model-bound: 35% -> 68%. That is the
part a compiled or threaded kernel can attack, and it is also the only
part that is parallel in principle: the finite-difference Jacobian makes
`P` independent model calls per iteration, and the spectra within a call
are independent. With lmfit's `leastsq`, roughly `P/(P+1)` of all model
calls (93-98% here) belong to the Jacobian; the rest are the single
residual evaluations per step.

## Amdahl ceilings for threading the model (assuming perfect scaling of the Jacobian calls)

`p` = model share of the fast-path time x `P/(P+1)`. Everything else
(the optimiser step, Python, assembling the residual) stays serial.

|                                             | qens-10 | qens-40 | qens-qtb-40 |
| ------------------------------------------- | ------- | ------- | ----------- |
| parallel share `p`                          | 0.33    | 0.54    | 0.67        |
| ceiling `1/(1-p)` (infinitely many threads) | 1.5x    | 2.2x    | 3.0x        |
| 6 threads                                   | 1.4x    | 1.8x    | 2.3x        |
| 12 threads                                  | 1.4x    | 2.0x    | 2.6x        |

So threading the existing fit cannot pay on `qens-10` (at most 1.4x for
12 threads), is worth at most 2x on `qens-40`, and at most about 2.6x on
the Q x T x B grid. These are ceilings: they ignore thread start-up, the
GIL and memory traffic.

![Amdahl ceiling for threading the model](figures/amdahl_thread_ceiling.png)

Figures are made by `python -m benchmarks.harness.amdahl_plots` from the
numbers in the input table above.

A batched 2-D model call (all spectra in one array expression,
`benchmarks/harness/batched_model.py`) took 0.290 -> 0.178 ms on
`qens-10` and 1.216 -> 0.691 ms on `qens-40` (1.63x, 1.76x, equal to
1e-12): about 40% of one model call is Python/NumPy dispatch, not
arithmetic.

## What would move the ceiling

1. **Make the model call faster (serial).** Applies to the 35-68% model
   share. If the model were 2x faster, `qens-qtb-40` would gain
   `1/(0.32 + 0.68/2) = 1.5x` more. Test D found compiled single-thread
   kernels at about 1.0x NumPy for the Gaussian-sum model, so this lever
   is unproven for QENS.
2. **Reduce the number of model calls.** The Jacobian dominates (`P`
   calls per iteration). An analytic or forward-mode Jacobian would cut
   calls by up to `P`x, not by a thread count. It is the largest single
   lever on `qens-40` and `qens-qtb-40`, since the model share is 55-68%
   of the run and 93-98% of that is Jacobian calls. Unmeasured; needs
   analytic derivatives per model component.
3. **Exploit the structure of the problem.** Spectra only share
   parameters; each Jacobian column of a spectrum-specific parameter
   (the 40 scales) touches one spectrum only. Calling the model only for
   the spectra a parameter affects removes most Jacobian work without
   any threads (a sparse Jacobian). Unmeasured.
4. **Independent spectra as independent fits** (Test I harness
   `independent_fits_i.py`): parallel over spectra with no shared serial
   part, but only valid when the spectra do not share parameters, which
   the QENS grids do.

## Jacobian options (information gathering, 2026-11-09; the grouped-difference part was built and measured as Test K: 4.35x / 6.21x / 6.09x over develop, see RESULTS.md)

Structure of the QENS problem (read from
`benchmarks/harness/workloads.py`): spectrum `i` calls
`scale_i * (f * Gauss + (1 - f) * Voigt(width_i))` with
`width_i = hbar*D*Q_i**2 / (1 + D*Q_i**2*tau)`. So spectrum `i` depends
on the shared parameters (`D`, `tau`, `frac`; `qens-qtb-40` has five)
and on **its own** scale only. The residual is the concatenation over
spectra, so the Jacobian is block-sparse: one dense block of shared
columns plus one column per scale that is non-zero in a single block of
rows.

**Sparse finite differences by column grouping.** Columns whose non-zero
rows do not overlap can be perturbed in the same model call. All 40
scale columns form one group, so a Jacobian costs (number of shared
parameters + 1) calls instead of 43: 4 on `qens-40`, 6 on `qens-qtb-40`
(estimate).

- _How, in `_fast`:_ give the engine the parameter-to-spectrum
  dependency (a list of the parameter indices each spectrum reads),
  build the groups, and pass `jac=` (a callable) to
  `scipy.optimize.least_squares(method='lm')`, or `Dfun` to lmfit's
  `leastsq`. The callable perturbs one group per call and fills the
  dense Jacobian from the rows of each column. Do **not** use scipy's
  own `jac_sparsity`: per its documentation it has no effect with `lm`,
  and it forces the `lsmr` trust-region solver with `trf`, which may
  cost more per iteration on a problem this small (untested).
- _Where the dependency comes from:_ declared by the native model
  (cheapest and explicit); for legacy models it is not knowable from
  outside because the model reads `Parameter`s freely, except by probing
  (perturb each parameter once and see which spectra change), which
  costs `P` calls once and can miss accidental zeros.
- _Tests:_ (1) grouped Jacobian equals the full finite-difference
  Jacobian (`allclose`, rtol 1e-6) on `qens-10`, `qens-40`,
  `qens-qtb-40` at the start values and at random points; (2) a counting
  model asserts calls per Jacobian = groups + 1; (3) a deliberately
  too-sparse pattern is caught by a dense check; (4) fit equality
  against the existing scipy engine (values and chi2 rtol 1e-4, errors
  rtol 1e-3, evaluation counts not compared); (5) A/B with `--scipy` as
  the base.

**Analytic columns for the scale parameters.** The model is exactly
linear in `scale_i`, so `d model_i / d scale_i = model_i / scale_i`,
available from the forward pass. Caveats: (a) the model must return the
unscaled shape, or divide by `scale` (breaks at `scale = 0`, which is
inside the allowed range 0 to 10); (b) it is exact only while nothing
else multiplies the model differently (a background term or a
convolution that is not linear in the scale would break it); (c) `scale`
itself may be a dependent parameter (then the chain rule is needed); (d)
residual weights must multiply the column; (e) with grouping the scale
columns already cost one call, so this saves one call out of 4-6 per
Jacobian and is only worth doing after grouping if that call shows up in
a profile.

**Analytic or automatic derivatives for the shared parameters.**
`AutoDiff` by P. Nobel (BSD-3, pure Python on NumPy, forward mode, 0.3,
last commit 2025-02-27, about 40 stars;
[repository](https://github.com/PTNobel/AutoDiff)): it overrides NumPy
functions and also offers `SparseAutoDiff` returning scipy sparse
matrices. From its source (read through a fetch summary, not run here)
derivatives exist for `exp`, `log`, `sqrt`, `power`, the arithmetic
operations and the trigonometric/hyperbolic functions, and **not** for
`wofz`, `erf`, `sum`, `concatenate` or `where`; no complex support. The
QENS model needs `wofz`, so it cannot differentiate our Voigt line shape
without extending it. Forward mode with dense seeds also does the same
arithmetic as finite differences (one sweep per input), so it saves
calls only through its sparse variant. Other routes: SymPy derivatives
(we already differentiate dependent expressions in `compile_variance`);
the closed form `d wofz(z)/dz = -2 z wofz(z) + 2i/sqrt(pi)` for the
Voigt term; JAX, autograd and PyTorch are not installed in the project
environments. Scipy's complex-step option (`jac='cs'`, with `lm` since
scipy 1.16) is not usable as it stands: the model already feeds a
complex argument to `wofz`, so a complex step on `width` would corrupt
it (reasoned, not tried). Scipp has no differentiation functions at top
level of the installed 26.9.0.

**Interfaces: how a Jacobian reaches each optimiser** (from the code and
scipy's documentation; none of the combinations below was tried except
iminuit):

| optimiser                                              | way to supply the Jacobian                                                                                                                                       |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scipy.optimize.least_squares` `lm` / `trf` / `dogbox` | `jac=callable` returning shape `(n_residuals, n_params)`; `lm` ignores bounds and sparse patterns                                                                |
| `lmfit` `leastsq` (MINPACK)                            | `Dfun` (with `col_deriv`) in the minimise call                                                                                                                   |
| `iminuit` (our `IminuitLeastSquares`)                  | `engine_kwargs={'jacobian': g}` with `g(p) -> (N, n)`; Test F found no gain (MIGRAD's iterations dominate), so it is not the engine to give an exact Jacobian to |

Note on a claim in the discussion: the record here does not contain a
proposal to pass scipy's Levenberg-Marquardt into iminuit; what exists
is the table above. A Levenberg-Marquardt engine (scipy `lm`) fed a
cheap Jacobian is the combination that has _not_ been tested, and
iminuit with an analytic gradient is the one that was (Test F).

## What is not established here

- Thread scaling of the QENS model itself was not measured in this pass
  (Tests D and I were deferred). Test D measured 4.7-6.3x on 6-12
  threads for large Gaussian-sum cells, which are much bigger than one
  QENS call (about 0.3-1.2 ms), where start-up costs dominate.
- The `P/(P+1)` Jacobian share assumes lmfit's finite-difference
  Jacobian; it was not counted from the run.
- The model call time was measured at the start values, with all
  spectra, one CPU. It varies with the parameters; the model share
  carries a few percent uncertainty and the shares above are rounded.
- The fast-path time includes lmfit's covariance step and the
  legacy-adapter variance step; the cost of the exact-variance step was
  not isolated.

## Short answer

On these QENS fits the dominant remaining bottleneck depends on the
size. Small (10 spectra): the serial optimiser and Python overhead (65%
of the fast path), so nothing parallel can help beyond 1.5x. Large (40
spectra, or 40 spectra on a Q x T x B grid): the model, via the
finite-difference Jacobian (55-68%), where the Amdahl ceiling for
threads is 2-3x, and where cutting the number of model calls (analytic
or sparse Jacobian) is the lever that threads cannot match. The 3-4x
already obtained comes from the 81-91% that was bookkeeping, not model.

## After Test K

The finite-difference Jacobian was the largest model-call cost for
40-spectrum fits, as estimated above. Grouping the columns (Test K,
`RESULTS.md`) gave 4.35x / 6.21x / 6.09x over develop on `qens-10` /
`qens-40` / `qens-qtb-40` against 3.78x / 3.17x / 3.63x for the fast
path with lmfit, so the Amdahl tables above describe the situation
_before_ K. After K the model is called 4-6 times per iteration instead
of 14-46, so its share of the run, and with it the threading ceilings,
drop; the new split (optimiser steps, Python overhead, the pattern
check) was not profiled.
