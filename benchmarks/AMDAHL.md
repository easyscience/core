# Where is the bottleneck? Amdahl's law on the QENS fits (quick local proof of concept, 2026-11-09)

Amdahl's law: if a fraction `p` of the run time is sped up by a factor `s`, the whole run is faster by `1 / ((1-p) + p/s)`. The
limit for `s -> infinity` is `1/(1-p)`: 50% parallelisable gives at most 2x, 95% gives at most 20x. With `N` threads the ceiling is
`1 / ((1-p) + p/N)`. One machine (6 cores, 12 threads), one CPU for every measurement, no repeats beyond those in `RESULTS.md`.
Treat every figure as an indication for the ADR discussion.

## Inputs (measured)

| | qens-10 | qens-40 | qens-qtb-40 | source |
|---|---|---|---|---|
| free parameters `P` | 13 | 43 | 45 | `benchmarks/harness/amdahl.py` |
| develop fit time (s) | 0.176 | 1.481 | 4.667 | `RESULTS.md` QENS core re-run |
| fast fit time, lmfit kept (B) (s) | 0.047 | 0.468 | 1.287 | same |
| model evaluations in a fit (lmfit counts every call) | 57 | 221 | 740 | same |
| one native model call over all spectra (s) | 0.000292 | 0.001169 | 0.001191 | `amdahl.py`, median of 200 |
| **model time per fit** = evaluations x call (s) | **0.017** | **0.258** | **0.881** | product |

## What the develop time is made of

| share of the develop time | qens-10 | qens-40 | qens-qtb-40 |
|---|---|---|---|
| the model itself (cannot be removed) | 9% | 17% | 19% |
| everything else (Parameter bookkeeping, lmfit residual wrapper, dependency evaluation, unit handling) | 91% | 83% | 81% |

**First bottleneck, now mostly removed.** Everything except the model is 81-91% of the develop time. Removing all of it would give
at most 10.6x, 5.7x and 5.3x (`develop / model time`). The fast native path achieved 3.78x, 3.17x and 3.63x, so it has taken
about 56%, 66% and 77% of the possible gain on a log scale (`log(achieved)/log(ceiling)`); the rest is what lmfit itself still costs per evaluation (see below).

![Seconds per fit, split into model and everything else](figures/amdahl_time_split.png)

![Achieved speed-up against the ceiling](figures/amdahl_gain_vs_ceiling.png)

## What is left in the fast path (B)

| share of the fast-path time | qens-10 | qens-40 | qens-qtb-40 |
|---|---|---|---|
| the model | 35% | 55% | 68% |
| optimiser (lmfit/MINPACK linear algebra and bookkeeping), residual assembly, Python overhead | 65% | 45% | 32% |

Cross-check: in the same-run Test C (`RESULTS.md` item 5), scipy `least_squares(method='lm')` on the same model needs 0.029 s (qens-10)
and 0.419 s (qens-40) in total against 0.047 s and 0.468 s for the fast lmfit path. The remaining non-model time of the fast path
(0.030 s and 0.21 s) is therefore partly lmfit and partly the residual assembly and Python around the model, and the lmfit part is at
most the 0.02-0.05 s difference to scipy. Those differences are of the size of the run-to-run noise (+/- 0.1-0.2 s on qens-40), so the split
of the non-model part is not established.

**Second bottleneck: the model call.** As the model grows (more spectra, more parameters) the fit becomes model-bound: 35% -> 68%.
That is the part a compiled or threaded kernel can attack, and it is also the only part that is parallel in principle:
the finite-difference Jacobian makes `P` independent model calls per iteration, and the spectra within a call are independent.
With lmfit's `leastsq`, roughly `P/(P+1)` of all model calls (93-98% here) belong to the Jacobian; the rest are the single residual
evaluations per step.

## Amdahl ceilings for threading the model (assuming perfect scaling of the Jacobian calls)

`p` = model share of the fast-path time x `P/(P+1)`. Everything else (the optimiser step, Python, assembling the residual) stays serial.

| | qens-10 | qens-40 | qens-qtb-40 |
|---|---|---|---|
| parallel share `p` | 0.33 | 0.54 | 0.67 |
| ceiling `1/(1-p)` (infinitely many threads) | 1.5x | 2.2x | 3.0x |
| 6 threads | 1.4x | 1.8x | 2.3x |
| 12 threads | 1.4x | 2.0x | 2.6x |

So threading the existing fit cannot pay on `qens-10` (at most 1.4x for 12 threads), is worth at most 2x on `qens-40`, and
at most about 2.6x on the Q x T x B grid. These are ceilings: they ignore thread start-up, the GIL and memory traffic.

![Amdahl ceiling for threading the model](figures/amdahl_thread_ceiling.png)

Figures are made by `python -m benchmarks.harness.amdahl_plots` from the numbers in the input table above.

## What would move the ceiling

1. **Make the model call faster (serial).** Applies to the 35-68% model share. If the model were 2x faster, `qens-qtb-40` would gain
   `1/(0.32 + 0.68/2) = 1.5x` more. Test D found compiled single-thread kernels at about 1.0x NumPy for the Gaussian-sum model, so
   this lever is unproven for QENS.
2. **Reduce the number of model calls.** The Jacobian dominates (`P` calls per iteration). An analytic or forward-mode Jacobian
   would cut calls by up to `P`x, not by a thread count. It is the largest single lever on `qens-40` and `qens-qtb-40`, since
   the model share is 55-68% of the run and 93-98% of that is Jacobian calls. Unmeasured; needs analytic derivatives per model component.
3. **Exploit the structure of the problem.** Spectra only share parameters; each Jacobian column of a spectrum-specific parameter
   (the 40 scales) touches one spectrum only. Calling the model only for the spectra a parameter affects removes most Jacobian work
   without any threads (a sparse Jacobian). Unmeasured.
4. **Independent spectra as independent fits** (Test I harness `independent_fits_i.py`): parallel over spectra with no shared serial
   part, but only valid when the spectra do not share parameters, which the QENS grids do.

## What is not established here

- Thread scaling of the QENS model itself was not measured in this pass (Tests D and I were deferred). Test D measured 4.7-6.3x on 6-12
  threads for large Gaussian-sum cells, which are much bigger than one QENS call (about 0.3-1.2 ms), where start-up costs dominate.
- The `P/(P+1)` Jacobian share assumes lmfit's finite-difference Jacobian; it was not counted from the run.
- The model call time was measured at the start values, with all spectra, one CPU. It varies with the parameters; the model share
  carries a few percent uncertainty and the shares above are rounded.
- The fast-path time includes lmfit's covariance step and the legacy-adapter variance step; the cost of the exact-variance step was not
  isolated.

## Short answer

On these QENS fits the dominant remaining bottleneck depends on the size. Small (10 spectra): the serial optimiser and Python overhead
(65% of the fast path), so nothing parallel can help beyond 1.5x. Large (40 spectra, or 40 spectra on a Q x T x B grid): the model, via
the finite-difference Jacobian (55-68%), where the Amdahl ceiling for threads is 2-3x, and where cutting the number of model
calls (analytic or sparse Jacobian) is the lever that threads cannot match. The 3-4x already obtained comes from the 81-91% that was
bookkeeping, not model.
