# Test K: grouped finite-difference Jacobian Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps
> use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cut the model calls per Jacobian in multi-spectrum fits from
`P + 1` to `(number of column groups) + 1` by perturbing parameters that
act on different spectra in the same call, and measure the effect on the
QENS fits.

**Architecture:** A new pure-NumPy module
`src/easyscience/_fast/grouped_jacobian.py` builds column groups from a
declared "which parameter is read by which spectrum" matrix and returns
a `jac(p)` callable. `ScipyLeastSquares` (existing) passes it to
`least_squares(method='lm')` through a new `engine_kwargs` entry. The
QENS workloads declare the matrix; the harness gets a
`--sparse-jacobian` flag; the A/B compares against `--scipy`, `--fast`
and `develop`.

**Tech Stack:** NumPy, `scipy.optimize.least_squares`, existing `_fast`
engines and `benchmarks/harness`. No new dependency.

**Spec:** `benchmarks/AMDAHL.md` section "Jacobian options" and the
conversation of 2026-11-09 (developer: "A background term or a
non-linear convolution are natural components of advanced QENS
fitting"). Context: `benchmarks/REPORT.md` item 5.

## Global Constraints

- All new code in `src/easyscience/_fast/` and `benchmarks/`; no edits
  to the rest of `src/easyscience/` (A/B rule).
- Unit tests in `tests/unit/fast/`, harness tests in
  `benchmarks/tests/`; run with
  `pixi run -e fast-spike-env python -m pytest <path> -q`.
- Equality gate: fitted values and chi2 rtol 1e-4 against the existing
  scipy engine, errors rtol 1e-3, evaluation counts not compared (the
  Jacobian path changes them). The grouped Jacobian itself equals the
  full finite-difference Jacobian to rtol 1e-6.
- Step size identical to scipy's `'2-point'`:
  `h_j = sqrt(eps) * sign(p_j) * max(1, |p_j|)` with `sign(0) = 1`, so
  results match the default path.
- Only the `lm` branch of `ScipyLeastSquares` uses the new Jacobian. The
  bounded `trf` fallback keeps scipy's own differences (documented
  limit).
- Verification tools are always allowed; `pixi run check` is NOT RUN
  (project rule: name it for the user).
- Local proof of concept: one CPU (`taskset -c 0`), wall power; report
  ratios with the label "quick local run", not as benchmarks.
- Timings only when nothing else is running; no repeats beyond the
  harness defaults.

## Review Focus

- **Model reads a parameter the declared matrix omits** (a too-sparse
  pattern): the fit silently converges to a wrong or stalled solution.
  Expected: a check against the dense Jacobian detects it. Pinned in
  Task 4.
- **Per-spectrum background or convolution parameter**: it belongs to
  one spectrum, but it shares that spectrum's rows with the scale, so it
  cannot be perturbed together with it: it adds one group (not one per
  spectrum). Pinned in Task 1.
- **Background shared by all spectra**: one more shared column, one more
  group; result still equal to the full Jacobian. Pinned in Task 2.
- **A parameter no spectrum reads**: its column is all zero, `J^T J` is
  singular. Expected: `ValueError` naming the column at build time, not
  a silent `LinAlgError` later. Pinned in Task 1.
- **A single spectrum, or all parameters read by all spectra**: no
  grouping gain; must equal the plain finite-difference Jacobian and not
  error. Pinned in Task 2.
- **Parameter value 0, and a parameter at a bound**: the step uses
  `max(1, |p|)`; `lm` ignores bounds, so a bound only matters on the
  `trf` fallback, which does not use this Jacobian. Pinned in Task 3.

---

### Task 1: Column groups

**Files:**

- Create: `src/easyscience/_fast/grouped_jacobian.py`
- Test: `tests/unit/fast/test_grouped_jacobian.py`

**Interfaces:**

- Produces: `column_groups(uses: np.ndarray) -> list[np.ndarray]`.
  `uses` is a boolean array of shape `(n_spectra, n_params)`,
  `uses[i, j]` true when spectrum `i` reads parameter `j`. Returns lists
  of column indices; columns in one group read no spectrum in common;
  every column appears in exactly one group; order is deterministic
  (greedy, columns in ascending order, first group that fits).
- Raises
  `ValueError('parameter column(s) [..] are read by no spectrum')` for
  an all-false column, and `ValueError` if `uses` is not 2-D
  boolean-convertible.

- [ ] **Step 1: Write the failing tests** in
      `tests/unit/fast/test_grouped_jacobian.py`:
  - `test_scales_form_one_group_and_shared_parameters_one_each`: `uses`
    for 4 spectra, columns `[D, tau, frac, s0..s3]` (shared columns all
    true, `s_i` true only in row `i`); `len(column_groups(uses)) == 4`
    (three shared plus one group holding all four scales); the scale
    group equals `[3, 4, 5, 6]`.
  - `test_per_spectrum_background_adds_one_group_not_one_per_spectrum`:
    add a column `b_i` per spectrum; 5 groups (scales in one,
    backgrounds in another).
  - `test_every_column_in_exactly_one_group_and_groups_are_disjoint`:
    random 6x9 boolean matrices (seeded, 20 draws, every column forced
    to have one true entry); assert partition and that no two columns in
    a group share a true row.
  - `test_all_false_column_raises` with `match='read by no spectrum'`.
  - `test_all_parameters_read_by_all_spectra_gives_one_group_per_parameter`.
- [ ] **Step 2: Run, expect FAIL** (`ModuleNotFoundError`):
      `pixi run -e fast-spike-env python -m pytest tests/unit/fast/test_grouped_jacobian.py -q`.
- [ ] **Step 3: Implement `column_groups`** in `grouped_jacobian.py`
      (greedy: keep one boolean "rows used" mask per group; put each
      column in the first group whose mask does not overlap its rows).
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit**
      `git add src/easyscience/_fast/grouped_jacobian.py tests/unit/fast/test_grouped_jacobian.py && git commit -m "Test K: column groups for a grouped Jacobian"`.

### Task 2: Jacobian builder

**Files:**

- Modify: `src/easyscience/_fast/grouped_jacobian.py`
- Test: `tests/unit/fast/test_grouped_jacobian.py`

**Interfaces:**

- Consumes: `column_groups` from Task 1.
- Produces:
  `make_jacobian(residual: Callable[[np.ndarray], np.ndarray], uses: np.ndarray, sizes: Sequence[int]) -> Callable[[np.ndarray], np.ndarray]`.
  `residual(p)` returns the concatenated residual of all spectra
  (spectrum `i` occupies `sizes[i]` consecutive rows, in order). The
  returned `jac(p)` returns a C-contiguous `(sum(sizes), n_params)`
  array. It evaluates `residual` once at `p` unless the last call was at
  exactly the same `p` (cache of the last `(p, r)`; the caller's own
  evaluations count), then once per group with all that group's columns
  perturbed together, and fills column `j` only in the rows of the
  spectra with `uses[:, j]` from `(r_group - r0) / h_j`.
- Produces: attribute `jac.calls` is not used; counting is done by the
  test's own counting residual.

- [ ] **Step 1: Write the failing tests:**
  - `test_grouped_equals_full_finite_difference`: a toy model of 4
    spectra (`sizes=[5, 5, 7, 6]`), spectrum `i` =
    `p[3+i] * (p[0] * x_i**2 + np.exp(-p[1] * x_i)) + p[2]`; `uses`
    declared accordingly; compare `jac(p)` with scipy's
    `approx_derivative(residual, p, method='2-point')` at 5 random
    points, `np.testing.assert_allclose(..., rtol=1e-6, atol=1e-9)`.
  - `test_calls_per_jacobian_are_groups_plus_one`: counting residual;
    cold call costs `groups + 1`; a second call at the same `p` costs
    `groups` (cache).
  - `test_shared_background_is_one_more_group_and_still_equal`: add a
    parameter read by all spectra; same equality assertion; groups count
    increases by one.
  - `test_single_spectrum_and_fully_shared_equal_plain_difference`.
  - `test_zero_parameter_value_uses_unit_step`: `p[0] = 0.0` still
    equals the full difference.
- [ ] **Step 2: Run, expect FAIL** (`ImportError: make_jacobian`).
- [ ] **Step 3: Implement `make_jacobian`** with the step
      `h_j = sqrt(np.finfo(float).eps) * np.where(p >= 0, 1.0, -1.0) * np.maximum(1.0, np.abs(p))`
      (scipy's rule, written out once).
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit**
      `git commit -am "Test K: grouped finite-difference Jacobian"`.

### Task 3: Engine hook

**Files:**

- Modify: `src/easyscience/_fast/scipy_engine.py`
  (`ScipyLeastSquares.fit`, around the `residual` closure and the `lm`
  call)
- Test: `tests/unit/fast/test_scipy_engine.py`

**Interfaces:**

- Consumes: `make_jacobian` (Task 2).
- Produces: `engine_kwargs={'jacobian_blocks': (uses, sizes)}` accepted
  by `ScipyLeastSquares.fit` (and so by
  `ScipyMultiFitter.fit(..., engine_kwargs=...)`). The key is removed
  from the kwargs passed to `least_squares`. For the `lm` call the
  engine passes `jac=make_jacobian(residual, uses, sizes)`; the `trf`
  call is unchanged. `uses.shape[1]` must equal the number of free
  parameters and `sum(sizes)` must equal `len(y)`; otherwise `FitError`
  wrapping a `ValueError` that names both numbers.

- [ ] **Step 1: Write the failing tests** (use the existing
      multi-dataset test setup in `test_scipy_engine.py`; reuse its
      fixtures):
  - `test_jacobian_blocks_give_the_same_fit_with_fewer_model_calls`: fit
    once without and once with `engine_kwargs`; assert `results.p` equal
    (rtol 1e-4), chi2 equal (rtol 1e-6), errors equal (rtol 1e-3), and a
    call counter on the model shows fewer calls with the hook.
  - `test_wrong_shapes_raise_fit_error` (columns != free parameters;
    sizes sum != len(y)); parameter values are restored afterwards
    (existing behaviour).
  - `test_bounded_problem_that_falls_back_to_trf_still_fits`: bounds
    that put the solution on a bound, hook given; assert
    `method_used == 'trf'` and the fit succeeds (the hook is simply not
    used there).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement the hook** as described; keep the `residual`
      closure as the single source of residuals so the Jacobian cache
      sees the optimiser's own evaluations.
- [ ] **Step 4: Run `tests/unit/fast/test_scipy_engine.py` and
      `test_grouped_jacobian.py`, expect PASS** (existing tests
      unchanged).
- [ ] **Step 5: Commit**
      `git commit -am "Test K: ScipyLeastSquares accepts jacobian_blocks"`.

### Task 4: Declared patterns for the QENS workloads, checked by probing

**Files:**

- Modify: `benchmarks/harness/workloads.py` (`Workload` dataclass gets
  `native_uses: np.ndarray | None = None`; `qens` and `qens_qtb` fill
  it)
- Test: `benchmarks/tests/test_workloads.py`

**Interfaces:**

- Produces: `Workload.native_uses`, boolean
  `(n_spectra, n_native_parameters)` in the order of
  `native_parameters`. `qens-N`: columns `[D, tau, frac]` true for every
  spectrum, `scale_i` true only in row `i`. `qens-qtb-N`: columns
  `[D0, tau0, a, frac, shift]` true for every spectrum, `scale_i` true
  only in row `i`.
- Produces: helper in the test module
  `probe_uses(workload, p, rel=1e-3) -> np.ndarray`: for each parameter
  perturb it by `rel * max(1, |p|)` and mark the spectra whose output
  changes (`np.any(new != old)`).

- [ ] **Step 1: Write the failing tests:**
  - `test_declared_pattern_covers_the_probed_pattern` for `qens-10`,
    `qens-40`, `qens-qtb-40` at the start values and at a second random
    point: `probed <= declared` elementwise (declaring more than needed
    is allowed, less is not).
  - `test_a_too_sparse_pattern_is_detected`: copy the declared matrix,
    clear one shared entry, assert the same check fails (the test
    asserts `not np.all(probed <= too_sparse)`).
  - `test_declared_matrix_shape_matches_workload`.
- [ ] **Step 2: Run, expect FAIL** (`native_uses` is `None`).
- [ ] **Step 3: Implement** the field and fill it in both builders
      (built from the same loops that build the natives, not
      hand-typed).
- [ ] **Step 4: Run `benchmarks/tests/test_workloads.py`, expect PASS.**
- [ ] **Step 5: Commit**
      `git commit -am "Test K: QENS workloads declare which parameters each spectrum reads"`.

### Task 5: Harness flag, A/B and results

**Files:**

- Modify: `benchmarks/harness/runner.py` (scipy multi-dataset branch:
  when `sparse_jacobian`, pass
  `engine_kwargs={'jacobian_blocks': (workload.native_uses, [len(y) for y in workload.y])}`
  to `fitter.fit`), `benchmarks/harness/compare.py`
  (`--sparse-jacobian`, head only, implies `--fast --scipy`),
  `benchmarks/run_all.py` (group `K`,
  `COMPARE_FLAGS['K'] = ['--sparse-jacobian']`, `core=False`)
- Test: `benchmarks/tests/test_runner.py`,
  `benchmarks/tests/test_compare.py`, `benchmarks/tests/test_run_all.py`
- Modify (results): `benchmarks/RESULTS.md`, `benchmarks/LEDGER.md`,
  `benchmarks/AMDAHL.md` (replace the estimate by the measurement)

**Interfaces:**

- Consumes: `Workload.native_uses` (Task 4), engine hook (Task 3).
- Produces: `run_workload(..., sparse_jacobian: bool = False)` and
  `run_in_tree(..., sparse_jacobian=False)`; result
  `env['sparse_jacobian']`.

- [ ] **Step 1: Write the failing tests:** runner passes `engine_kwargs`
      with matching shapes (fake fitter records them) and the result env
      records the flag; `compare` parses `--sparse-jacobian` and
      forwards it to the head run only; `build_steps` contains
      `compare-K-qens-10-t1`, `-40-`, `-qtb-40-` and none of them is in
      the default plan.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement the flag plumbing** following how `--scipy`
      and `--fast-parameter` are passed today (same env/argument path in
      `run_in_tree`).
- [ ] **Step 4: Run the three test files and `tests/unit/fast`, expect
      PASS.**
- [ ] **Step 5: Run the A/B** (machine idle, wall power):
      `for w in qens-10 qens-40 qens-qtb-40; do taskset -c 0 pixi run -e fast-spike-env python -m benchmarks.harness.compare $w --base ../easyscience-core-develop --sparse-jacobian --threads 1 --save benchmarks/results/test-k/$w.json; done`
      and, for the comparison against what exists, the `--scipy` and
      `--fast` heads from `benchmarks/results/full-rerun-2026-11-09/`
      (same workloads, already recorded; rerun only if the machine state
      differs). **Pass bar:** equality gate passed on all three; model
      calls per Jacobian = groups + 1 (checked in Task 2); at least 1.3x
      faster than the recorded `B-scipy` head on `qens-40` and
      `qens-qtb-40`, verdict not `indistinguishable`; `qens-10` not
      slower than `B-scipy` beyond noise. Report also the ratio against
      `develop` and against `B` (lmfit), since `B-scipy` was slower than
      `B` on QENS.
- [ ] **Step 6: Record** a results section in `RESULTS.md` (table as for
      the other tests, with the "quick local run" label), a ruling line
      in `LEDGER.md`, and replace the estimate in `AMDAHL.md` ("about 2x
      / 2.4x") by the measured numbers; add a row to `REPORT.md`.
- [ ] **Step 7: Commit**
      `git add -A benchmarks src tests && git commit -m "Test K: grouped Jacobian A/B on QENS"`.

## Limits stated in advance (not results)

- Native models only: the matrix is declared by the workload. Legacy
  models read `Parameter`s freely, so the pattern cannot be known from
  outside; probing once would give it, not covered here.
- `lm` branch only; the bounded `trf` fallback keeps scipy's own
  differences.
- Forward differences like the default; no analytic columns (dropped,
  see `AMDAHL.md`).
- The lmfit-based fast path (`B`) is not changed: lmfit's `leastsq`
  accepts `Dfun`, which would be a follow-up if the scipy engine wins.
- One machine, one CPU, 15 fits per side by the harness default.

## Self-review

- Spec coverage: grouping (Task 1), builder (2), engine hook (3),
  patterns and guard against a wrong pattern (4), measurement against
  `--scipy`, `--fast` and `develop` with a pass bar (5). Background and
  convolution parameters: Tasks 1, 2.
- Names checked across tasks: `column_groups`, `make_jacobian`,
  `jacobian_blocks`, `native_uses`, `sparse_jacobian`.
- Proportion: five tasks, signatures and assertions only; no function
  bodies.
