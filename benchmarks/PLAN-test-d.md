# Test D: compiled model functions (Cython, numba) - plan, revision 2

Spec section 8. Throwaway spike: the output is a recommendation, the
code lives in `benchmarks/spikes/d_compiled/`.

## Revision history (read this first)

Revision 1 (2026-11-08) was run partly and then stopped by the
developer. What went wrong, found by re-reading the design
(`systematic-debugging` + `ponytail-audit`), nothing re-run since:

- The build forbade `-ffast-math`, which most likely stops GCC from
  using its vectorised `exp`, while NumPy's `exp` is vectorised on CPUs
  that support it. Criterion 1 ("compiled >= 2x on one thread") was
  nearly decided before measuring.
- The fit run had no evaluation cap (scipy's `lm` default is 100*n*(n+1)
  evaluations, about 990 000 for 99 parameters), no time budget, wrote
  its JSON only at the very end (killed after ~13 min with nothing
  saved), and never compared results with the NumPy fit although the
  plan required it.
- The fit problem was probably badly conditioned (Gaussian width = half
  the spacing, 999 parameters for 1000 points); unverified.
- The grid was not anchored to real use (up to 10^6 points; real QENS
  data has ~160 points per Q).
- Ten forms for one question (three compilers for the same loop), and
  parallel forms (12 threads) were compared with a one-thread NumPy
  without separating the compiler effect from the core count.

What survived from revision 1 (exact-build evaluation grid, partial,
single run, not rerun): serial compiled code was about 0.8x-1.3x of the
NumPy loop in most cells (2.4x-2.8x only with one Gaussian and >= 10^5
points); the 12-thread forms were 4x-13x. These numbers are kept only as
the motivation for revision 2, not as findings.

## Step 0: gate (new, runs first, cheap)

Question: how much of a real fit is the model call? `run_d.py share`
times one model evaluation of the native model of `quadratic`,
`gaussian`, `qens-10`, `qens-40` and `synthetic-100`, and the
scipy-engine and lmfit fits of the same workloads (existing harness),
and reports `share = nfev * t_eval / t_fit` and the Amdahl cap
`1 / (1 - share)`: the most a faster model could give the whole fit.
**Gate:** the grid below is only worth running if the cap is >= 1.5 for
at least one real workload. If every real workload has a cap < 1.5, the
answer to Test D is "model evaluation is not the bottleneck at realistic
sizes" and the grid is optional.

## Question and success criteria (fixed before running)

Does an ahead-of-time compiled model function make a fit faster than
plain NumPy at realistic sizes?

1. **Model evaluation, compiler effect:** a compiled form is >= 2x
   faster than the NumPy loop at **one thread** (`OMP_NUM_THREADS=1`,
   `NUMBA_NUM_THREADS=1`) in the cells with N >= 10^4 points or >= 33
   Gaussians, in the exact build or the fast-math build; the fast-math
   build is reported separately because it relaxes strict IEEE behaviour
   (results must still agree to rtol 1e-10, else the looser tolerance is
   stated).
2. **Model evaluation, with threads:** reported per form at 12 threads,
   with the scaling efficiency against its own one-thread run.
3. **Whole fit** (`scipy.optimize.least_squares`, `lm`): >= 1.5x faster
   than the NumPy model at equal results (chi2 rtol 1e-6, values rtol
   1e-4, asserted per form against the NumPy fit, or against the pilot
   when the NumPy fit was skipped), on cells where the fit converged
   within the cap. Also through `FastFitter` (lmfit) on two cells, where
   the optimizer overhead dilutes the gain.

## Probe

Gaussian sum `y(x) = sum_k A_k exp(-0.5 ((x - c_k) / w_k)^2)`,
parameters interleaved `[A_0, c_0, w_0, ...]`, 3K parameters. Truth:
centres spaced 1/K, **widths 0.15/K** (well separated), start = truth
perturbed by 2%. Evaluation grid: K in {1, 11, 33, 333}, N in {10^3,
10^4, 10^5, 10^6}; skipped when K*N > 10^8. Fit cells: (K, N) = (11,
10^4), (11, 10^5), (33, 10^4), (33, 10^5), (333, 10^4); N >= 10 x
parameters. Forms (9): `numpy_loop`; `scipp_vectorised`;
`scipp_elemwise` (numba-compiled kernel inside Scipp's C++ core; numba
0.68.1 added to the `fast-spike` pixi feature on the developer's OK);
Cython exact `cython_exact` and `cython_exact_openmp`; Cython built with
`-O3 -march=native -ffast-math`: `cython_fastmath`,
`cython_fastmath_openmp`; numba `fastmath=True`: `numba_fastmath`,
`numba_fastmath_parallel`. pybind11 was dropped (developer chose the
best option for the use case: Cython, same loop, simpler build; spec
says "Cython or pybind11"). Ruling recorded in `LEDGER.md`; cost if
wrong: no C++ data point.

## Fit protocol (guards against the revision-1 failures)

- `max_nfev = 40 * (n_params + 1)`; a fit that stops on the cap is
  recorded `converged: false`, never timed as a result.
- A **pilot** fit with the fastest form (`cython_fastmath_openmp`) runs
  first per cell; if it does not converge within the cap the cell is
  skipped for all forms (the problem, not the form, is at fault).
- Before each fit: `estimate = max_nfev * t_eval`; skipped (and
  recorded) if above 60 s.
- Every result is appended to a JSONL file as soon as it exists; nothing
  is held until the end.
- Each row is compared with the reference fit (NumPy; the pilot if NumPy
  was skipped); a mismatch is recorded in the row.

## Honest limits stated in advance

- Scipp operators are C++ but reachable from Cython only as normal
  Python calls; compiled forms work on the buffer behind the data
  (`.values`), so units and variances are not handled in the kernel.
- The Gaussian sum is `exp`-bound and parallel over points; models that
  are matrix products (`synthetic-N`) already run in BLAS. One model
  family is not a general result.
- Single machine (12 cores); `-march=native` builds are not portable.

## Results (2026-11-08, rerun on wall power; supersedes the earlier partial results)

**The earlier results of this day are superseded.** They were taken on
battery power with the `powersave` profile, and their "one-thread" table
let the Scipp forms use about 11 threads (OpenMP and numba were limited
to one thread, Scipp's own pool was not). This rerun: AC power,
`performance` power profile and governor, the whole process pinned to N
logical CPUs with `os.sched_setaffinity` (one CPU per physical core
first), every row records thread counts, `cpu_per_wall` (CPU time / wall
time, measured about 1.0 / 6.0 / 11.3-11.9 for 1 / 6 / 12 threads) and a
reliability flag (spread above 25% of the median). Raw rows: scratchpad
`d4/*.jsonl` (not in the repo). One run per cell, one machine (Ryzen 5
PRO 5650U: 6 cores, 12 threads), about one CPU of background load (VS
Code). The frequency snapshots written at the start of each run were
taken while the machine was idle and say little about the clock during
the run.

Not run: `fit` cells (33, 10^5) and (333, 10^4), stopped by the
developer after the third cell; the `lmfit` leg has only the two
threaded forms (no exact build, no serial forms).

### Step 0: share of a fit spent in the model call (gate: Amdahl cap >= 1.5 on a real workload)

| workload             | n_free | scipy engine share / cap | lmfit share / cap |
| -------------------- | ------ | ------------------------ | ----------------- |
| quadratic            | 3      | 0.01 / 1.01              | 0.00 / 1.00       |
| gaussian             | 3      | 0.06 / 1.06              | 0.03 / 1.03       |
| qens-10              | 13     | 0.39 / 1.63              | 0.32 / 1.47       |
| qens-40              | 43     | 0.54 / 2.16              | 0.48 / 1.91       |
| synthetic-100 (BLAS) | 100    | 0.16 / 1.18              | 0.12 / 1.13       |

**Gate: met for qens-10 and qens-40 with the scipy engine, and for
qens-40 with lmfit (1.91); qens-10 with lmfit is just below (1.47). Not
met for the small models and the BLAS workload.** (scipy engine calls =
nfev x (n_free + 1), an upper bound.)

### Model evaluation, speed-up over the NumPy loop at the same pinning (`*` = timing flagged unreliable, so read with care)

One thread (selected cells; all 15 in `d4/eval_t1.jsonl`):

| K, N      | Scipp ops | Scipp elemwise | cython exact | cython fast-math | numba fast-math |
| --------- | --------- | -------------- | ------------ | ---------------- | --------------- |
| 1, 10^5   | 0.67      | 0.69           | 2.14         | 1.04             | 2.17            |
| 11, 10^4  | 0.54      | 0.48           | 0.97         | 0.91             | 0.86            |
| 11, 10^6  | 0.73      | 0.73           | 1.37         | 1.29             | 1.22            |
| 33, 10^4  | 0.61      | 0.53           | 1.08         | 0.91             | 0.78            |
| 33, 10^6  | -         | -              | 1.44         | 1.24             | 1.05            |
| 333, 10^4 | 0.65      | 0.57           | 1.16         | 0.85             | 0.78            |
| 333, 10^5 | -         | -              | 1.14         | 0.84             | 0.76            |

**Criterion 1 (>= 2x at one thread for N >= 10^4 or K >= 33): not met.**
Cython exact and numba reach 2x in one cell (K = 1, N = 10^5); Cython
fast-math in none. **The fast-math build is not faster than the exact
build** (0.76-1.29x; slower in most cells), so the hypothesis that the
exact-only build had handicapped compiled code is not supported. Scipp
on one thread is slower than the NumPy loop in every cell (0.26-0.80x at
N >= 10^4).

Threads (large cells, N >= 10^5 or K >= 33): time_1 / time_t median,
with the spread over cells:

| form                    | 6 threads (ideal 6) | 12 threads (6 cores, ideal 6-12) |
| ----------------------- | ------------------- | -------------------------------- |
| Cython exact OpenMP     | 4.9x (3.6-5.9)      | 6.3x (5.4-6.9)                   |
| Cython fast-math OpenMP | 4.7x (3.6-5.2)      | 5.4x (4.1-6.7)                   |
| numba parallel          | 4.8x (4.1-4.9)      | 5.3x (3.7-5.9)                   |
| Scipp ops               | 2.0x (1.0-3.4)      | 1.6x (0.7-3.2)                   |

Against the one-thread NumPy loop at 12 threads: threaded compiled forms
4x-13x at large cells; slower than NumPy only for K = 1 with numba
parallel at N <= 10^4 (0.46-0.50x). 12 threads give about 1.1x-1.3x over
6 threads (hyper-threading), so the efficiency per core at 6 threads is
about 0.8 and the 12-thread "efficiency" against 12 is not a meaningful
figure on this CPU. **Criterion 2: reported.** Scipp with its own pool
gets 1.2x-2.8x over the one-thread NumPy loop at 6 threads for N >= 10^5
but scales poorly.

### Whole fits, `scipy.optimize.least_squares` (lm); threaded forms use all 12 threads

| cell                     | NumPy loop         | serial compiled                    | Cython exact OpenMP | Cython fast-math OpenMP | numba parallel     | Scipp ops / elemwise |
| ------------------------ | ------------------ | ---------------------------------- | ------------------- | ----------------------- | ------------------ | -------------------- |
| K=11, N=10^4 (33 params) | 0.32 s             | 0.92-1.02x                         | 2.51x               | 1.77x                   | 2.24x              | 0.77x / 1.06x        |
| K=11, N=10^5 (33 params) | 3.12 s             | 0.88-0.96x                         | 2.39x               | 2.29x                   | 2.15x              | 1.64x / 1.58x        |
| K=33, N=10^4 (99 params) | 38.15 s (nfev 125) | 1.08x exact; fast-math 0.59x-0.65x | 3.56x               | 1.78x, **unequal**      | 1.32x, **unequal** | 0.87x / 1.23x        |

Equality: all forms equal the NumPy fit at K = 11. At K = 33 **all four
fast-math forms fail the gate** (chi2 differs from the reference by
0.0003%-0.0007%: 763979.06-763986.28 against 763988.73): fast-math
reorders the arithmetic and the fit stopped at a slightly different
point of a poorly conditioned problem. Their speed-ups there are not
valid results.

`lmfit` leg (two threaded forms only): K=11, N=10^5: 2.35x (Cython
fast-math OpenMP) and 2.42x (numba parallel), equal results. K=33,
N=10^4: NumPy 55.4 s / 13435 evaluations; Cython fast-math OpenMP 29.2 s
/ 19024 evaluations (unequal chi2); numba parallel 22.5 s / 13930
evaluations (unequal values). Different evaluation counts mean the runs
followed different paths, so the times are not comparable.

**Criterion 3 (>= 1.5x at equal results): met by the exact-build
threaded form (2.4x-3.6x on all three cells, equal), and by the
fast-math/numba threaded forms only at K = 11 (1.8x-2.4x). Not met by
any single-thread compiled form (0.6x-1.1x).**

### Recommendation (for the developer to decide)

- Compiled single-thread kernels: **do not add** (about NumPy speed; the
  fast-math build adds result differences and no speed).
- Threaded kernels: **worth an opt-in only for large models**; use the
  exact build, not fast-math. Gains whole-fit 2.4x-3.6x at N >= 10^4
  with 33-99 parameters, but the real EasyScience cases (QENS: about 160
  points per Q) sit at N where threads gain little (see K = 11, N =
  10^3-10^4 above), and the model call is only about 40-55% of a QENS
  fit (cap 1.5x-2.2x).
- Users can already supply such a kernel as the native model `f(x, p)`;
  no EasyScience code is needed for it.
- Limits: one machine, one model family (exp-bound), one run per cell,
  two `fit` cells not run, `lmfit` leg partial, many threaded small-cell
  timings flagged unreliable.
