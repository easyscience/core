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

## Status / results
Revision 2 written, code edited, **nothing run yet** (developer instruction: no tests or benchmarks until told).
