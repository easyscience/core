# Fast-path A/B programme: design spec

Branch: `faster-fitting` (off `develop`). Status: draft for review,
uncommitted.

## 1. Goal and method

Measure, with A/B numbers, how much fitting speeds up when the
object-oriented overhead is bypassed.

- **Strangler fig.** New code lives beside the old in a sibling package
  `src/easyscience/_fast/`. Existing files are not edited. A file is
  copied into `_fast/` only when its internals must change. Minor
  changes (a few lines) may edit the original, but only after being
  listed in the plan.
- **Reference.** `develop` is the baseline, checked out in a git
  worktree. Deleting `_fast/` and `benchmarks/` reverts the programme
  completely.
- **Implementation.** Claude implements everything. The developer
  reviews. (Explicit exception to the hands-on learning rule in
  `Projects/CLAUDE.md`, decided 2026-11-08.)
- **Success means:** identical fit results to `develop` (within a stated
  tolerance) _and_ a measured speed-up. A faster run with different
  answers is a failure.
- **Reporting.** Timing numbers come only from the harness output.
  Anything not run is labelled "unverified".

## 2. Decomposition

Each item gets its own plan and implementation cycle, in this order:

```
Harness (on develop) -> A ParameterArray -> B Fast path (lmfit first) -> X Legacy adapter
                     \-> C SymPy (independent; feeds X)
                     \-> D Cython/pybind11 spike (throwaway)

Added after Test A (user request, 2026-11-08), to run after the current plan: E = fast versions of Parameter and
DescriptorNumber (cheap scalar objects), motivated by the registry-scan and object-creation costs found in Test A.
```

## 3. Benchmark harness (`benchmarks/`)

- One runner runs identical workloads against two installs: the
  `develop` worktree (baseline) and this branch.
- Each result records: median of N repeats, spread, Python/scipp/numpy
  versions, commit SHA.
- Workloads:
  1. **Synthetic scaling:** Gaussian-sum model, 10 / 100 / 1000 free
     parameters.
  2. **Dependent-heavy:** 1 to 100 free parameters with up to 1000
     dependents.
  3. **Multi-detector:** `MultiFitter`, 4 to 64 datasets, shared
     parameters.
- Before timing, every run asserts result equality with baseline (`p`,
  `chi2`, `n_evaluations`).
- Micro-benchmarks from the survey stay (see section 9) so per-operation
  costs remain visible.
- Also measured: `EasyBase.__init__` cost (decides whether
  `descriptor_base.py` is copied, see A).

## 4. Test A: `ParameterArray`

- Module `_fast/parameter_array.py`, class
  `ParameterArray(DescriptorArray)`; a fast copy
  `_fast/descriptor_array.py` of `variable/descriptor_array.py` with the
  arithmetic dunders and `_apply_operation` helpers removed (about 600
  of its 1080 lines). `_fast/descriptor_base.py` is copied only if the
  harness shows `EasyBase.__init__` is a bottleneck; otherwise the
  original is imported.
- Kept in the copy: constructor validation, `from_scipp`, `value` /
  `variance` / `error`, `convert_unit`, `to_dict`, `__repr__`, `sum`.
  The `value` setter gets a no-copy path (today it does
  `astype('float')` then assigns).
- Data: contiguous float64 `values`, `mins`, `maxs`, `variances`, a
  boolean `free` mask, per-element names. Properties return **views**
  (test: `np.shares_memory`).
- No arithmetic dunders: using it as a math operand raises `TypeError`.
  Deliberate: forces array-first code.
- Bounds are enforced by one vectorised `np.clip` on write. No
  observers; dependents arrive in C / X.
- **Decision (2026-11-08): `set_values` honours the `free` mask**: fixed
  elements keep their value, so a caller can pass a full-length vector
  without overwriting fixed parameters. Test B passes the full-length
  vector; it need not mask.
- **Criteria (proposed, adjustable):** setting 1000 values <= 10 us
  (today 1385 us); reading `.values` / `.mins` / `.maxs` < 1 us.
- Open: how much of `DescriptorArray`'s scipp internals to reuse vs
  override. Decide in the plan.

## 5. Test B: fast path (lmfit first)

- `_fast/fast_engine.py` subclasses `EngineBase`, overriding
  `_generate_fit_function`. `EngineBase` is untouched.
- **Once, before the loop:** build a `ParameterArray` snapshot from
  `get_free_parameters()` (values, mins, maxs, plus the `Parameter`
  objects as index map); build the wrapped function with a flat
  signature `f(x, p_vec)`.
- **In the loop:** no per-`Parameter` writes, no observer calls; one
  `np.clip`.
- **After convergence:** write values and errors back once, fire one
  notify cascade; reuse `_restore_parameter_values` on failure.
- **Two modes:** _native_ (model takes the flat vector; large win) and
  _legacy_ (model reads `Parameter` objects; handled by X).
- `_fast/fast_fitter.py`: a `FastFitter(Fitter)` selects the engine; the
  `Fitter` public API is unchanged.
- Equivalence: same data and start values give identical `p`, `chi2`,
  `n_evaluations` (tolerance stated in the plan).
- Later: bumps (named kwargs) and DFO (flat vector) follow once the
  lmfit pattern is proven.

## 6. Test X: legacy adapter

- `_fast/legacy_adapter.py`. Eligibility check on the free parameters:
  all independent and unobserved -> fast path; otherwise **fall back to
  the unmodified legacy engine** (correctness by default).
- Fast write for legacy models: set `Parameter._scalar.value` directly
  (measured 0.28 us vs 1.67 us for the setter; the setter was 100 us
  when a dependent existed); bounds enforced by one `np.clip` on the
  vector. Expected gain about 6x on writes only; the model still loops
  over `Parameter`s in Python. Report it as limited.
- Dependents: with C, recomputed in one pass per evaluation; until then
  they trigger the fallback.
- One write-back and one notify after convergence.
- Tests: existing integration fixtures pass unchanged through the
  adapter; the suite asserts result equality _and_ the fallback
  decision.

## 7. Test C: SymPy in place of asteval

- `_fast/sympy_dependency.py` compiles the dependency string once (at
  `make_dependent_on`) to a lambdified float function. No `Interpreter`,
  no temporary `Parameter` per update.
- **Security.** `sympy.parse_expr` uses `eval` internally and SymPy
  documents it as unsafe for untrusted input, so raw use would be
  _worse_ than asteval. Gate:
  1. Parse with Python `ast`; walk with a whitelist: names, numeric
     constants, `+ - * / ** %`, unary minus, comparisons, `if` / `ifexp`
     (both allowed by the current asteval config), calls only to a fixed
     function table.
  2. Reject everything else: attributes, subscripts, lambdas,
     comprehensions, f-strings, names starting with `_`, names not in
     `dependency_map`.
  3. Only then call `parse_expr`, with `global_dict` limited to that
     function table.
- **Proof nothing breaks.** Existing dependency tests parametrised over
  both engines (same values, units, error types). New injection corpus
  (`__import__('os')`, `().__class__.__mro__`, attribute chains,
  `lambda` / comprehension tricks); each must raise the documented
  error.
- **Equivalence limit.** Today a dependent's value, unit, min, max and
  variance come from `Parameter` arithmetic (scipp variance propagation,
  corner-combination bounds). A lambdified function gives the value
  only; variance would come from SymPy derivatives and bounds from
  endpoint evaluation, which can differ for repeated symbols (`x*x`) and
  non-monotonic expressions. **Compile only the cases proven equal by
  test; fall back to asteval for the rest.**
- Dependency: `sympy` is not installed here; installing needs the
  developer's OK.

## 8. Test D: Cython / pybind11 spike (throwaway)

Code in `benchmarks/spikes/d_compiled/`. Output is a recommendation, not
kept code.

- **Question:** does an ahead-of-time compiled model function, working
  on flat vectors and the buffers behind Scipp objects, make a fit
  faster than plain NumPy at realistic sizes?
- **Probe:** Gaussian-sum model, 10 / 100 / 1000 parameters, 10^3 to
  10^6 points, in four forms: NumPy, Scipp vectorised, Cython (typed
  memoryviews), pybind11 (if a compiler is available). Then each through
  the B fast path with lmfit.
- **Honest limit.** Scipp operators run in its C++ core but are
  reachable from Cython only as normal Python calls, so they gain no
  compile-time speed-up. The probe uses Scipp for the data container and
  units, and compiled loops for the arithmetic.
- Expectation (not a result): at small N, model evaluation is probably
  not the bottleneck; gains should appear at large N and many
  parameters.
- Needs a C compiler and `Cython`. Availability not yet checked;
  installing needs the developer's OK.

## 9. Current behaviour: bounds, variance, error propagation, correlation

From code reading and probes (`var_probe.py`, run on this branch; the
micro-benchmark timings are from `bench.py`, scipp 26.9.0, one machine):

| Topic                                 | Today                                                                                                                                                                                                                                    | Rating           |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| Bounds                                | `Parameter` arithmetic uses interval corner combinations, with special cases for `0*inf`, even powers, negative exponents, ranges spanning zero. Probes: `p*q -> [-3, 15]`, `q**2 -> [0, 25]`, `1/q` for `q in [-1, 5]` -> min `-inf`.   | Well             |
| Variance, uncorrelated                | Scipp first-order propagation.                                                                                                                                                                                                           | Well             |
| Variance, same operand                | Scipp detects the same object: `p*p` -> 4.0 (correlated `x^2`), `p-p` -> 0.0. Also holds through asteval dependents (same object in the symbol table).                                                                                   | Well, but narrow |
| Correlation between different objects | Not tracked. `DescriptorArray` ops warn "Correlations introduced by this operation will not be considered". No covariance object exists in `src` (grep: comments only).                                                                  | Badly            |
| Fit errors                            | Each minimizer writes a per-parameter standard error only (lmfit `stderr`, bumps `stderr[index]`, DFO matrix diagonal). The covariance of fitted parameters is discarded, so `a + b` on two fitted parameters is treated as independent. | Badly            |
| DFO error scale                       | `_error_from_jacobian` (`minimizer_base.py:124-139`) uses `stats.norm.pdf(z)` where `ppf` is expected, and `sqrt` of the whole matrix though only the diagonal is used. **From reading only; not run.**                                  | Suspect          |

**What can be faster:** `ParameterArray` vectors for `variances` /
`mins` / `maxs`; SymPy Jacobians for first-order propagation in vector
form. **Correlation** (`J Sigma J^T` from a kept covariance matrix) is a
recorded follow-up, not part of A to X. Current behaviour, known-bad
cases included, becomes golden values in the equivalence tests; a
divergence is flagged for the developer's decision, not silently
"fixed".

## 10. Race conditions

Found while reading:

- `EngineBase._fit_function` carries `# TODO THIS IS NOT THREAD SAFE`.
- `Parameter.__add__` and related operators temporarily convert
  `other`'s unit in place, then convert back. Another thread reading
  `other` in between sees the wrong unit; an exception in between leaves
  it changed. `DescriptorArray._rapply_operation` does the same to
  `self`.
- `ObjectRegistry` is global shared state.

Rules for every fast-path test:

1. **Ownership:** the fast engine owns a private buffer and does not
   touch shared `Parameter`s until rehydration, which happens once,
   under a lock.
2. **Stress tests:** two engines fitting the same object concurrently in
   threads; concurrent arithmetic on one shared `Parameter` with mixed
   units; repeated runs with `threading.Barrier` to force interleavings;
   the Dream sampler under multiprocessing (per-process buffers).
   Results must equal serial; the same tests also run on `develop` to
   show which hazards already exist.
3. **Limit:** these tests can show a race exists, not that none does.
   Results are reported that way; never "race-free".

## 11. Out of scope

Covariance propagation (follow-up), bumps and DFO fast paths until the
lmfit pattern is proven, anything touching the `release-3.0` rewrite
beyond rebasing, and committing: the developer decides about commits.

## 12. Not yet verified

The DFO error-scale suspicion; whether lmfit's per-evaluation overhead
hides the write savings at small parameter counts.

Resolved since drafting (details in `benchmarks/RESULTS.md`):
`EasyBase.__init__` costs 94 us against 261 us for a 1000-element
`DescriptorArray` (36%), and its cost grows linearly with the number of
live objects because `generate_unique_name` scans the whole registry;
`sympy` 1.14.0, `pybind11` 3.1.0, `Cython` 3.3.1 and GCC 16.2.1 are
installed (`fast-spike-env`).

## 13. Further backends to explore (user request, 2026-11-08, after the scipy-direct result)

The scipy-direct measurement (4-8x faster than lmfit at equal chi2)
shows that the optimizer driver, not the model or the parameter writes,
dominates a native-model fit. Candidates, each its own plan with the
same equality gate and noise band:

- **F: iminuit / Minuit2** (C++). Different algorithm (MIGRAD/HESSE);
  errors are Hessian-based, so parity with lmfit's Jacobian-based stderr
  must be tested, not assumed.
- **G: Bumps/DREAM** with the native-vector path (bumps is already an
  EasyScience minimizer; DREAM is the sampler path).
- **H: sampling/inference packages** (PyMC, Dynesty): different problem
  class (posteriors, not point estimates); compare time per effective
  sample, not time per fit. Needs its own success criterion before any
  code. Note: `scipy.optimize.least_squares(method='lm')` is MINPACK
  (Fortran); Scipp is not involved in the optimizer call. Whether any of
  these packages is installed in the pixi environments has not been
  checked.

### 13.1 Test F design (iminuit / Minuit2), deferred by the developer on 2026-11-08

Status: not started; nothing installed or checked yet (`iminuit` in a
pixi environment is unverified).

**Question.** Does Minuit2 (C++) fit a native model faster than the
scipy-direct engine at an acceptable accuracy of the result and of the
errors?

**Success criterion (to confirm before any code).** On the workloads
where scipy-direct is the reference (synthetic-100, synthetic-1000,
qens-10, qens-40, multi-4), `chi2` agrees with `develop` to rtol 1e-4,
fitted values to rtol 1e-4, and the median time is lower than
scipy-direct's by more than the A/A noise band (0.94-1.08). Errors are
reported separately.

**Design.**

1. Engine `IminuitLeastSquares` next to `ScipyLeastSquares` in `_fast/`,
   same `FastLMFit` snapshot (flat vector, mins/maxs/free), same
   `FitResults` fields. Tests first, mirroring `test_scipy_engine.py`.
2. Cost function: `iminuit.cost.LeastSquares` is not usable (it takes y
   errors, not our weights and model signature); use a plain callable
   returning `sum(((model - y) * weights)**2)` with `errordef=1`. Check
   the vectorised-gradient option is not needed first: Minuit uses
   numerical derivatives of a scalar, which scales worse than
   least-squares Jacobians for many parameters, so expect it to lose at
   100+ parameters and to be competitive only at few.
3. Bounds: Minuit maps limits with a sin transform; fixed parameters via
   `fixed`. Compare the path with the `lm` result.
4. Errors: MIGRAD gives Hessian errors (`m.errors`), HESSE refines them,
   MINOS gives asymmetric ones. Compare each with lmfit's
   `sqrt(diag(inv(J^T J) * chi2/(N-n)))` and with the scipy engine's, on
   a well-conditioned and a correlated problem. Record which convention
   lmfit's stderr matches; do not assume.
5. Report: time per fit, n_evaluations (Minuit counts function calls;
   Jacobian-based engines count differently), errors, and the parameter
   count at which the ranking changes.
6. Race and fallback behaviour as for the other engines (two fitters in
   threads; progress callback refused or supported).

7. **Analytic-gradient variant** (developer question, 2026-11-08: would
   a fast `Parameter`/`ParameterArray` fix the many-parameter
   weakness?). Not by itself: the cost is the number of evaluations
   (about 2n per numerical gradient), not the cost of one. What can help
   is passing iminuit an analytic gradient, e.g. from SymPy derivatives
   (`compile_variance` shows the machinery) held next to the
   `ParameterArray`. Test it as a second engine variant; unmeasured, so
   no claim until then.

**Risks to state in the result.** Different algorithm: a multi-minimum
problem may end elsewhere. Errors are not Jacobian based. `iminuit` is a
new dependency; it would live in `fast-spike` only until a decision is
made (ADR).

### 13.2 Test I design (Dask / thread-level parallelism), deferred by the developer on 2026-11-08

Status: not started. Whether `dask` is installed in any pixi environment
is unchecked; nothing is to be installed without the developer's OK.

**Origin.** A Scipp developer noted (2024) that Scipp does not use Dask,
but that Scipp functions calling the C++ core release the GIL, so Dask
in "threaded" mode can give speed-ups for trivially parallel steps.

**Question.** Where does thread-level parallelism pay for fitting: (a)
many independent fits, (b) the columns of one finite-difference
Jacobian?

**Success criterion (to confirm before any code).** >= 1.5x faster than
the serial run at equal results (chi2 rtol 1e-6, values rtol 1e-4), on
the 40 and 400 independent-fit sizes of
`benchmarks/harness/scipp_curve_fit.py`, for (a); and for (b) on the
Gaussian-sum cells of Test D where the model evaluation dominates the
fit.

**Design.**

1. (a) A stdlib `ThreadPoolExecutor` over independent per-Q fits (what
   Dask's threaded scheduler amounts to here), with each fit owning its
   own `ParameterArray` / native model. Compare with the serial loop,
   with `scipp.curve_fit(workers=4)` (processes: 1.30 s vs 0.057 s at 40
   fits because of the ~1.2 s start-up) and, only if the pool wins, with
   `dask.delayed` / `dask.bag` to see whether Dask adds anything beyond
   the pool.
2. (b) `scipy.optimize.least_squares(jac=callable)` where the callable
   evaluates the n columns in threads; only for models that release the
   GIL (numba `nogil`, Cython `prange`/`nogil`, pybind11
   `gil_scoped_release`, large NumPy `exp`). Compare with the built-in
   finite differences and with the OpenMP-inside-the-kernel forms of
   Test D (which already use all cores; threads on top may oversubscribe
   them).
3. Report the GIL release per form (measured, e.g. by thread scaling of
   the bare model call), not assumed.
4. Races: the earlier probe found `Parameter` arithmetic temporarily
   changes another parameter's unit, so shared `Parameter` objects are
   not thread-safe; only the native `ParameterArray` path is in scope.
   Extend `benchmarks/harness/races.py` with the pool case.

**Expected limits (stated in advance, not results).** The Python parts
of each evaluation hold the GIL, so threads can help only when the
compiled model call dominates; fits of tiny models (hundreds of points)
are Python-bound and may not scale at all. Run after Test D, since both
compete for the same 12 cores.
