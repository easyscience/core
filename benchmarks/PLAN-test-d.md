# Test D: compiled model functions (Cython, numba) - plan, revision 2

Spec section 8. Throwaway spike: the output is a recommendation, the code lives in `benchmarks/spikes/d_compiled/`.

## Revision history (read this first)

Revision 1 (2026-11-08) was run partly and then stopped by the developer. What went wrong, found by re-reading the design
(`systematic-debugging` + `ponytail-audit`), nothing re-run since:
- The build forbade `-ffast-math`, which most likely stops GCC from using its vectorised `exp`, while NumPy's `exp` is vectorised
  on CPUs that support it. Criterion 1 ("compiled >= 2x on one thread") was nearly decided before measuring.
- The fit run had no evaluation cap (scipy's `lm` default is 100*n*(n+1) evaluations, about 990 000 for 99 parameters), no time
  budget, wrote its JSON only at the very end (killed after ~13 min with nothing saved), and never compared results with the
  NumPy fit although the plan required it.
- The fit problem was probably badly conditioned (Gaussian width = half the spacing, 999 parameters for 1000 points); unverified.
- The grid was not anchored to real use (up to 10^6 points; real QENS data has ~160 points per Q).
- Ten forms for one question (three compilers for the same loop), and parallel forms (12 threads) were compared with a
  one-thread NumPy without separating the compiler effect from the core count.

What survived from revision 1 (exact-build evaluation grid, partial, single run, not rerun): serial compiled code was about
0.8x-1.3x of the NumPy loop in most cells (2.4x-2.8x only with one Gaussian and >= 10^5 points); the 12-thread forms were
4x-13x. These numbers are kept only as the motivation for revision 2, not as findings.

## Step 0: gate (new, runs first, cheap)

Question: how much of a real fit is the model call? `run_d.py share` times one model evaluation of the native model of
`quadratic`, `gaussian`, `qens-10`, `qens-40` and `synthetic-100`, and the scipy-engine and lmfit fits of the same workloads
(existing harness), and reports `share = nfev * t_eval / t_fit` and the Amdahl cap `1 / (1 - share)`: the most a faster model
could give the whole fit.
**Gate:** the grid below is only worth running if the cap is >= 1.5 for at least one real workload. If every real workload has a
cap < 1.5, the answer to Test D is "model evaluation is not the bottleneck at realistic sizes" and the grid is optional.

## Question and success criteria (fixed before running)

Does an ahead-of-time compiled model function make a fit faster than plain NumPy at realistic sizes?
1. **Model evaluation, compiler effect:** a compiled form is >= 2x faster than the NumPy loop at **one thread** (`OMP_NUM_THREADS=1`,
   `NUMBA_NUM_THREADS=1`) in the cells with N >= 10^4 points or >= 33 Gaussians, in the exact build or the fast-math build; the
   fast-math build is reported separately because it relaxes strict IEEE behaviour (results must still agree to rtol 1e-10, else
   the looser tolerance is stated).
2. **Model evaluation, with threads:** reported per form at 12 threads, with the scaling efficiency against its own one-thread run.
3. **Whole fit** (`scipy.optimize.least_squares`, `lm`): >= 1.5x faster than the NumPy model at equal results (chi2 rtol 1e-6,
   values rtol 1e-4, asserted per form against the NumPy fit, or against the pilot when the NumPy fit was skipped), on cells where
   the fit converged within the cap. Also through `FastFitter` (lmfit) on two cells, where the optimizer overhead dilutes the gain.

## Probe

Gaussian sum `y(x) = sum_k A_k exp(-0.5 ((x - c_k) / w_k)^2)`, parameters interleaved `[A_0, c_0, w_0, ...]`, 3K parameters.
Truth: centres spaced 1/K, **widths 0.15/K** (well separated), start = truth perturbed by 2%.
Evaluation grid: K in {1, 11, 33, 333}, N in {10^3, 10^4, 10^5, 10^6}; skipped when K*N > 10^8.
Fit cells: (K, N) = (11, 10^4), (11, 10^5), (33, 10^4), (33, 10^5), (333, 10^4); N >= 10 x parameters.
Forms (9): `numpy_loop`; `scipp_vectorised`; `scipp_elemwise` (numba-compiled kernel inside Scipp's C++ core; numba 0.68.1 added to
the `fast-spike` pixi feature on the developer's OK); Cython exact `cython_exact` and `cython_exact_openmp`; Cython built with
`-O3 -march=native -ffast-math`: `cython_fastmath`, `cython_fastmath_openmp`; numba `fastmath=True`: `numba_fastmath`,
`numba_fastmath_parallel`. pybind11 was dropped (developer chose the best option for the use case: Cython, same loop, simpler build; spec says "Cython or pybind11"). Ruling
recorded in `LEDGER.md`; cost if wrong: no C++ data point.

## Fit protocol (guards against the revision-1 failures)
- `max_nfev = 40 * (n_params + 1)`; a fit that stops on the cap is recorded `converged: false`, never timed as a result.
- A **pilot** fit with the fastest form (`cython_fastmath_openmp`) runs first per cell; if it does not converge within the cap the
  cell is skipped for all forms (the problem, not the form, is at fault).
- Before each fit: `estimate = max_nfev * t_eval`; skipped (and recorded) if above 60 s.
- Every result is appended to a JSONL file as soon as it exists; nothing is held until the end.
- Each row is compared with the reference fit (NumPy; the pilot if NumPy was skipped); a mismatch is recorded in the row.

## Honest limits stated in advance
- Scipp operators are C++ but reachable from Cython only as normal Python calls; compiled forms work on the buffer behind the
  data (`.values`), so units and variances are not handled in the kernel.
- The Gaussian sum is `exp`-bound and parallel over points; models that are matrix products (`synthetic-N`) already run in BLAS.
  One model family is not a general result.
- Single machine (12 cores); `-march=native` builds are not portable.

## Results (2026-11-08, revision 2; partial)

Run conditions: one machine (12 cores), one run per cell, the developer's limit of 5 minutes in total for test and benchmark
runs. `eval` at 1 and at 12 threads completed (131 rows each). `fit` was stopped by the developer (19 rows: cells (11, 10^4) and
(11, 10^5) complete, (33, 10^4) only the NumPy reference, (33, 10^5) and (333, 10^4) not run). `lmfit` never ran (crash, see
defects). Unit suite before the last code edits: 411 passed, 4 skipped. Raw rows: scratchpad `d2/*.jsonl` (not in the repo).

### Step 0: share of a fit spent in the model call (gate: cap >= 1.5 on a real workload)
Corrected for scipy's counting (see defects): scipy-engine calls = `nfev * (n_free + 1)`, an upper bound; lmfit counts all calls.

| workload | n_free | engine | share | Amdahl cap |
|---|---|---|---|---|
| quadratic | 3 | scipy / lmfit | 0.01 / 0.01 | 1.01 / 1.01 |
| gaussian | 3 | scipy / lmfit | 0.06 / 0.04 | 1.06 / 1.04 |
| qens-10 | 13 | scipy / lmfit | 0.44 / 0.32 | 1.80 / 1.46 |
| qens-40 | 43 | scipy / lmfit | 0.55 / 0.42 | 2.21 / 1.73 |
| synthetic-100 (BLAS matrix product) | 100 | scipy / lmfit | 0.33 / 0.08 | 1.49 / 1.09 |

**Gate: passes narrowly for the QENS workloads** (scipy engine 1.8x-2.2x, lmfit 1.5x-1.7x); the small models have no room.
But a QENS dataset has ~160 points per Q (one model call is 0.36 ms for 10 Q, 1.5 ms for 40), and the one-thread evaluation
table below shows compiled code gains only 1.0x-1.5x at N = 10^3 and threads lose at N <= 10^4. If the model call became 1.5x
faster at share 0.55 the whole fit would gain 1 / (0.45 + 0.55 / 1.5) = 1.22x (arithmetic, not a measurement).

### Model evaluation, one thread (speed-up over the NumPy loop; >1 faster)
Selected cells; all 15 in `d2/eval_t1.jsonl`. Scipp forms: `scipp_vectorised` / `scipp_elemwise`.

| K, N | Scipp ops / elemwise | cython exact | cython fast-math | numba fast-math |
|---|---|---|---|---|
| 1, 10^3 | 0.09 / 0.13 | 0.91 | 0.79 | 2.26 |
| 1, 10^5 | 1.42 / 1.67 | 2.19 | 1.08 | 2.28 |
| 11, 10^4 | 0.68 / 0.96 | 0.99 | 0.92 | 0.86 |
| 11, 10^6 | 1.44 / 4.43 | 2.23 | 2.34 | 2.15 |
| 33, 10^4 | 0.93 / 1.36 | 1.11 | 0.94 | 0.81 |
| 33, 10^5 | 2.48 / 2.39 | 1.07 | 0.89 | 0.77 |
| 333, 10^4 | 1.01 / 1.40 | 1.16 | 0.87 | 0.79 |
| 333, 10^5 | - | 1.14 | 0.85 | 0.75 |

**Criterion 1 (>= 2x at one thread in cells with N >= 10^4 or K >= 33): not met.** 13 such cells: Cython exact reaches 2x in 3
(K = 1 at 10^5 and 10^6, K = 11 at 10^6), numba in 3 (the same), Cython fast-math in 1. **The fast-math build is not faster
than the exact build** (0.85-1.08x at most large cells), so the hypothesis that the exact-only build had handicapped compiled
code is not supported by these data. Why the vectorised `exp` did not help was not investigated (the extension links
`libmvec`; whether GCC vectorised this loop is unchecked). `scipp.elemwise_func` reaches 4.4x only at (11, 10^6).

### Model evaluation, 12 threads (speed-up over the one-thread NumPy loop; efficiency = own one-thread / 12-thread time / 12)
Large cells (N >= 10^5 or K >= 33): Cython exact OpenMP 5.1x-12.0x, Cython fast-math OpenMP 3.7x-10.7x, numba parallel 3.9x-10.7x;
efficiency typically 0.34-0.60. Small cells (K <= 11, N <= 10^4): numba parallel is slower than NumPy (0.5x-0.9x). One
unexplained outlier (Cython exact OpenMP at (11, 10^4): 0.1x, one measurement). **Criterion 2: reported.**

### Whole fit, `scipy.optimize.least_squares` (`lm`), all rows converged and equal to the NumPy fit (chi2 rtol 1e-6, values rtol 1e-4)

| cell | NumPy loop | serial compiled (3 forms) | OpenMP exact | OpenMP fast-math | numba parallel | Scipp ops / elemwise |
|---|---|---|---|---|---|---|
| K=11, N=10^4 (33 params) | 0.318 s | 0.92-0.95x | 1.64x | 1.33x | 2.03x | 0.63x / 0.94x |
| K=11, N=10^5 (33 params) | 3.471 s | 0.96-1.01x | 2.26x | 2.12x | 2.19x | 1.29x / 1.27x |
| K=33, N=10^4 (99 params) | 40.06 s (nfev 125) | not run | | | | |

**Criterion 3 (>= 1.5x at equal results): met by the threaded forms on the two completed cells** (1.33x-2.03x at N = 10^4,
2.1x-2.3x at N = 10^5), **not by any single-thread compiled form** (0.92x-1.01x). Not measured: larger parameter counts, lmfit leg.

### Defects found in my own revision-2 tooling (the first two change how to read the data)
1. `least_squares(method='lm')` runs MINPACK's analytic-Jacobian routine and builds the finite-difference Jacobian in a Python
   wrapper, so `result.nfev` and `max_nfev` count residual calls only, not the ~n_params model calls per Jacobian. The first
   `share` numbers for the scipy engine were therefore too low by ~(n+1); the table above is recomputed (upper bound,
   njev <= nfev assumed). The cap and the time estimate ignored these calls; `estimate_fit_seconds` and `max_nfev`'s docstring are
   corrected in `run_d.py`, untested.
2. `run_share` crashed on multi-dataset workloads (fixed with `model_call`, tested: part of the 411 passed).
3. The `lmfit` leg passed `max_evaluations` as a keyword, but `Fitter` takes it from a property; fixed (`fitter.max_evaluations`),
   untested, leg not run.

### Recommendation (for the developer to decide)
- **Not worth adding compiled model kernels to EasyScience for its typical sizes.** At QENS sizes the model call is ~1/3-1/2
  of a fit, single-thread compiled code gains ~1.0x-1.5x there and threads lose, so the whole-fit gain is ~1.2x at best. The
  scipy-direct engine (Test X/B follow-ups, 2.6x-10x) is the far larger lever, and it works for any model.
- **Worth it only for large models** (N >= 10^5 points, expensive per-point math): an opt-in threaded kernel gave 2.1x-2.3x on
  whole fits at equal results; users can already get this with `numba`/Cython in their own native model, which the `FastFitter`
  and scipy engines accept as `f(x, p)`.
- Open: why fast-math did not help; larger parameter counts; the lmfit leg; Scipp `elemwise_func` at the cells where it won.
- Limits: one machine, one model family (exp-bound), one run per cell, 5-minute total budget, fit data partial.
