# Implementation ledger: WP0-WP7 of `DESIGN-fast.md`

Orchestration brief: `ORCHESTRATION-fast.md`. Uncommitted until Mark
says so. Integration branch `fast` (worktree
`../easyscience-core-fast`), created off local `develop`.

## Status table

| WP                      | status      | branch | tests (as printed) | equality gate | measured vs criterion | review | `pixi run check`       | open questions               |
| ----------------------- | ----------- | ------ | ------------------ | ------------- | --------------------- | ------ | ---------------------- | ---------------------------- |
| WP0 correctness         | not started | -      | -                  | -             | -                     | -      | NOT RUN (project rule) | Step 0                       |
| WP7 ParameterArray      | not started | -      | -                  | -             | -                     | -      | NOT RUN (project rule) | Step 0: which WPs consume it |
| WP1 X+C                 | not started | -      | -                  | -             | -                     | -      | NOT RUN (project rule) | WP1/WP2 file overlap         |
| WP2 native protocol     | not started | -      | -                  | -             | -                     | -      | NOT RUN (project rule) | WP1/WP2 file overlap         |
| WP3 pattern declaration | not started | -      | -                  | -             | -                     | -      | NOT RUN (project rule) | -                            |
| WP4 scipy + K           | not started | -      | -                  | -             | -                     | -      | NOT RUN (project rule) | -                            |
| WP5 names E             | not started | -      | -                  | -             | -                     | -      | NOT RUN (project rule) | -                            |
| WP6 measurement         | not started | -      | -                  | -             | -                     | -      | NOT RUN (project rule) | needs benchmarking machine   |

## Not established (brief section 9)

K with E/C/batched model; model share after K; exact-variance cost per
fit; Tests I and G2; `test_dream_g2` flakiness; `pixi run check`; which
WPs consume `ParameterArray`.

## Log (append-only)

### 2026-11-10

- `git status` in reference checkout (`faster-fitting`): printed nothing
  (clean). `git ls-files benchmarks` lists `ADR-fast.md`,
  `DESIGN-fast.md`, `ORCHESTRATION-fast.md`; HEAD `e5874d2`. Documents
  are committed.
- `git worktree add ../easyscience-core-fast -b fast develop`: printed
  "HEAD is now at 5660552 Speed-up parameter creation and arithmetics
  (#361)". `git worktree list` shows `fast` at
  `../easyscience-core-fast`, `develop` at `../easyscience-core-develop`
  (same sha 5660552).
- Unverified: whether local `develop` matches `origin/develop` (no fetch
  run); baseline test suite on `fast` (not run; test command not yet
  confirmed).
- Mark answered Step 0 himself: infer from code and documents; WP0 + WP7
  in Wave 0 unless contradicted; WP1/WP2 parallel question is moot (all
  WPs go into the code base).
- Step 0 evidence (imports in `src/easyscience/_fast/` of the reference
  checkout, read with grep, nothing run):
  - `ParameterArray` (`parameter_array.py`) is imported by
    `fast_lmfit.py:11` (WP2) and `legacy_adapter.py:26` (WP1);
    `scipy_engine.py` (WP4) uses it through `FastLMFit`.
    `grouped_jacobian.py` (WP3) does not import it. It subclasses
    `FastDescriptorArray` (`descriptor_array.py`, 569 lines, subclass of
    `DescriptorBase`).
  - Result: WP1, WP2, WP4 depend on WP7. Wave 0 = WP0 + WP7 confirmed.
    `DESIGN-fast.md` diagram shows only WP7 -> WP6; it is incomplete.
  - Further coupling not in the diagram: `legacy_adapter.py:22` imports
    `ScipyLeastSquares` (class `LegacyScipyLM`, line 277);
    `scipy_engine.py:23-27` imports `FastFitter`/`FastMultiFitter` (WP2)
    and `grouped_jacobian` (WP3). The lmfit-only WP1 does not need
    `LegacyScipyLM`.
  - File ownership is disjoint per WP (fast_parameter /
    descriptor_array+parameter_array / legacy_adapter+sympy_dependency /
    fast_fitter+fast_lmfit / grouped_jacobian / scipy_engine /
    fast_names); `_fast/__init__.py` is empty.
  - `origin/release-3.0` (merge base 1dbaadc) changes `variable/`
    (descriptor_array, descriptor_base, descriptor_number,
    descriptor_bool, descriptor_str, parameter,
    parameter_dependency_resolver, `__init__`) and `global_object/`
    (object_registry changed; map, undo_redo, hugger removed).
    `git diff --stat` printed 17 files changed. Local `origin/develop`
    ref = 5660552 (not fetched).
- Open, needs Mark: release-3.0 rule for WP0 and WP7; whether
  `LegacyScipyLM` stays out of WP1.

### 2026-11-10 (hand-off)

- Mark: release-3.0 is merged into develop; resolve any conflicts
  myself. Checked:
  `git merge-base --is-ancestor origin/release-3.0 develop` printed
  "ancestor: no" (history differs, came via master), but develop's
  `Parameter.__init__(self, value, *, unit, variance, ...)` has no
  `name`, and `global_object/` has no map/undo_redo/hugger.
  `faster-fitting` merge base with develop = 5660552 = develop tip; the
  prototype is 25 new files, 0 edits to existing src. Conclusion: no 3.0
  conflict for ports; only WP0 edits existing files. My earlier
  "release-3.0 rule" question is withdrawn.
- Mark handed the whole implementation over ("I won't do anything").
  Interpretation, mine: local commits on `fast/wp*` and local merges
  into `fast` are allowed; never push, never touch other branches,
  `pixi run check` stays NOT RUN (project rule). Section 5 decisions get
  decided by me from the prototype's choices, logged here with the
  reason, reversible.
- Mark (mid-session): arithmetic magic methods of
  Parameter/DescriptorNumber/DescriptorArray are being removed;
  `ParameterArray` is born pure. Prototype `ParameterArray` has no
  arithmetic dunders (grep of `def __` printed only `__init__`,
  `__copy__`, `__repr__`, `__array_ufunc__`, `__array_function__`). WP0
  operator fixes kept as small stopgap; WP7 adds a test that operators
  raise TypeError.
- Baseline, measured here on worktree `fast` (develop 5660552):
  `1053 passed, 1 skipped, 2 warnings in 8.85s`
  (`PYTHONPATH=src .pixi/envs/default/bin/python -m pytest tests/unit -q -x`).
- WP0 repro on develop code:
  `Parameter(1.0) / Parameter(-2.0, max=-1.0)` printed `nan nan -0.5`
  plus RuntimeWarning. `Parameter(1.0) * Parameter(2.0, min=0.0)`
  printed `-inf inf` with warnings as errors (no NaN in mul). 7
  unit-restore sites without try/finally: descriptor_number.py (2),
  parameter.py (4), descriptor_array.py (1).
- WP0 scope: F2/F3/F5/F6/F8 deferred (speed/behaviour items per
  AUDIT-REVIEW, nothing a regression test can pin); B2 recorded as known
  limitation (from AUDIT-REVIEW, not re-run). Plan:
  `benchmarks/IMPL-PLAN-wp0.md`.
- Deviation to report: DESIGN-fast.md Wave graph lacks WP7 ->
  WP1/WP2/WP4 edges and WP2/WP3 -> WP4 (scipy_engine imports FastFitter,
  grouped_jacobian).
- Deviation: brief names per-WP branches `fast/wp<N>-<slug>`; git
  refuses it because branch `fast` exists (printed: cannot lock ref ...
  'refs/heads/fast' exists). Using `fast-wp<N>-<slug>`, worktrees
  `../easyscience-core-wp<N>`.
- Mark: do not open any PRs; all work stays local throughout (no push,
  no PR, no remote operation).

### WP0 (branch fast-wp0-correctness, worktree ../easyscience-core-wp0) - implemented, review pending

- Commits: a437a45 NaN bounds; c6064f6 unit restore (try/finally at 7
  sites). Plan: IMPL-PLAN-wp0.md.
- TDD evidence (printed): NaN tests before fix `3 failed, 3 passed`;
  after `6 passed`. B1 tests before fix `7 failed`; after `7 passed`
  (first run had 1 failure caused by my test using `.values` instead of
  `.value`; fixed the test, not the code).
- Full unit suite after both:
  `1066 passed, 1 skipped, 2 warnings in 8.58s` = baseline 1053 + 13
  new. No existing test changed.
- Equality gate: none for WP0 (no speed claim). Measured criterion:
  none.
- Code review: feature-dev:code-reviewer dispatched, result pending (do
  not report until it arrives).
- `pixi run check`: NOT RUN (project rule); owner runs it.

### WP7 (branch fast-wp7-parameter-array, worktree ../easyscience-core-wp7) - implemented, review pending

- Commit on branch: "Add ParameterArray ..." (5 new files in `_fast/` +
  `tests/unit/fast/`; copied byte-for-byte from `faster-fitting` via
  `git show`). Plan: IMPL-PLAN-wp7.md.
- TDD evidence: before source copy `2 errors during collection`
  (ModuleNotFoundError); after `64 passed in 1.01s`. Full suite
  `1117 passed, 1 skipped, 2 warnings in 8.38s` = 1053 + 64.
- Local timing (measured here, best of 7 x 20000, lambda overhead
  included, NOT final): set_values(1000) 4.88 us (criterion <=10),
  values 0.595 us, mins 0.032 us, maxs 0.033 us (criterion <1).
  Regression check only; WP6 decides.
- Operator-free: `test_no_arithmetic`,
  `test_arithmetic_raises_type_error` pass.
- Not independently checked: A/A band for "no WP1-WP4 fit slower" (no
  consumer exists yet).
- `pixi run check`: NOT RUN (project rule).

### WP0 review result and merge

- Reviewer (feature-dev:code-reviewer, read-only, executed nothing): no
  Critical, no Important, 4 Minor. Its "fails without fix" claims came
  from reading; I checked them against my own pre-fix run
  (`3 failed, 3 passed`, passes = finite-numerator case, unbounded case,
  zero-divisor test): consistent.
- Acted on: Minor 1 (removed the two parametrised cases that pass
  without the fix), Minor 3 (docstring wrapped). Not acted on: Minor 2
  (zero-divisor test is off-topic but kept, in Review Focus), Minor 4
  (out of scope: `Parameter(1.0) / float('inf')` with infinite bounds
  still gives NaN in the Real and plain-DescriptorNumber branches;
  unrealistic input; recorded, not fixed).
- After review commit 2d76513: full suite
  `1064 passed, 1 skipped, 2 warnings in 7.17s` (1053 + 11 new).
- Merged into local `fast` with --no-ff (hand-off interpretation, local
  only). `pixi run check`: NOT RUN (project rule), owner to run in
  ../easyscience-core-fast.

### WP5 (branch fast-wp5-fast-names, worktree ../easyscience-core-wp5, off fast incl. WP0) - implemented, review pending

- Commit 93b1aab: `_fast/fast_names.py` +
  `tests/unit/fast/test_fast_names.py` copied unchanged from
  `faster-fitting` (stays in `_fast/`, as the DESIGN row says; no
  section 5 decision needed now).
- TDD: before source `1 error during collection`; after
  `4 passed in 1.07s`; full suite
  `1068 passed, 1 skipped, 2 warnings in 8.30s` (1064 on fast + 4).
- Equality: names identical to stock in the tested sequence
  (`test_names_equal_stock_for_creation_gc_explicit_names_rename_and_clear`,
  passes).
- Local measurement (measured here, min of 3, `Parameter(0.0)` us/create
  vs live objects; scratch script, not committed): stock 17.7 / 46.4 /
  272.4 / 797.5 at 2 / 100 / 1000 / 3000 live; fast 16.3 / 16.5 / 16.0 /
  16.4. Flat, criterion met. The "+9% / +13% on qens-10/-40 on top of
  WP2" part cannot be checked until WP2 exists. WP6 decides.
- Review pending. `pixi run check`: NOT RUN (project rule).
- Open (section 5): where the generator finally lives (`global_object/`
  vs `_fast/`) stays open on purpose; not decided here.

### WP7 review result, fixes, merge

- Reviewer (read-only, executed nothing): 0 Critical, 3 Important, 7
  Minor. I reproduced by running: I1
  `ParameterArray.from_dict(a.to_dict())` printed
  `ValueError ... already exists in the registry` (original
  DescriptorArray round-trips); I2 `p.value=[1e9]` accepted; I3
  `q.mins[0]=10` accepted; M4 NaN start value accepted; M6 `free=None`
  gave `[False]`.
- Fixed (tests first; 7 new tests failed before, all pass after): I1
  (`_default_unique_name = unique_name is None` in
  FastDescriptorArray.**init**), I2 (`ParameterArray.value` setter
  raises ValueError outside bounds/NaN), I3 (`mins`/`maxs`/`free` arrays
  set non-writeable; zero read cost), M5 (docstring). Commit 9403c76.
- Not fixed, recorded: M4 NaN/inf start values accepted (a fit engine
  fails loudly later), M6 `free=None`, M7 weak `names` validation, M8
  `to_dict(skip=...)` partly ignored (same as original), M9
  AttributeError type for convert_unit, M10 stale "DescriptorArray"
  docstrings and an unreachable TODO in the trimmed copy, and the
  reviewer's unverified `sum()` on 1-D (not run).
- After fixes: `tests/unit/fast` `72 passed`; timings re-measured here:
  set_values(1000) 4.87 us, values 0.587, mins 0.032, maxs 0.032
  (unchanged).

### WP5 review result, fix

- Reviewer (read-only): 0 Critical, 1 Important, 5 Minor. Important:
  names differ from stock when a prefix has only non-numeric names.
  Reproduced: stock `['EasyBase_1','EasyBase_2']`, fast
  `['EasyBase_0','EasyBase_1']`. Fixed (non-numeric tail recorded as 0
  in the heap); the new A/B test failed before and passes after.
  Rename-down, discard and double-install tests were added and passed
  already. Commit ee13a5e.
- Not fixed, recorded: thread safety of check-then-pop (stock has its
  own generate-then-add race), heap growth under repeated renames,
  private `_store` use, install/uninstall partial-state window. Names
  with a repeated prefix ('A_A_3') remain the documented shortcut.
- After fix: `tests/unit/fast` 7 passed for names; flatness re-measured
  here: fast 15.9 us at 2 live, 16.2 at 3000; stock 17.5 and 784.4.

### Merge into local fast

- `git merge --no-ff` of fast-wp7-parameter-array then
  fast-wp5-fast-names: no conflicts. `fast` now at 72892ee. Full suite
  on fast: `1143 passed, 1 skipped, 2 warnings in 7.31s` (1053 + 11 +
  72 + 7).
- `pixi run check`: NOT RUN (project rule) for WP0, WP7, WP5. Owner runs
  it in ../easyscience-core-fast.
- Wave 0 + WP5 done. Next: Wave 1 WP1, WP2 (both consume ParameterArray,
  now in fast).

### WP2 (branch fast-wp2-native-protocol, worktree ../easyscience-core-wp2) - verified, merged into local fast

- Port of `fast_lmfit.py`, `fast_fitter.py`, `test_fast_lmfit.py`
  (initially unchanged). TDD: before source
  `ModuleNotFoundError ... fast_fitter`; after `9 passed`.
- Equality gate + speed vs develop 5660552
  (`benchmarks.harness.compare --fast`, base
  ../easyscience-core-develop, head ../easyscience-core-wp2, repeats 5,
  rounds 3, external `taskset -c 2`; measured here, one laptop, NOT
  final): qens-10 base 0.1767s head 0.0476s `3.710x`; qens-40 base
  1.4465s head 0.4598s `3.146x`; qens-qtb-40 base 4.5536s head 1.2787s
  `3.561x`; all "head faster", exit 0 (compare raises ResultMismatch on
  chi2/p/n_evaluations differences; none raised). Criterion >= 3x on
  QENS: met on all three here. A/A band not re-measured this session
  (ADR band 0.94-1.08 is from the earlier machine state).
- The develop side printed the WP0 NaN-bounds RuntimeWarning
  (`parameter.py:1199-1200`) during these QENS runs: the WP0 defect is
  hit by real dependent arithmetic.
- Review (feature-dev:code-reviewer, read-only): 1 Critical, 1
  Important, 4 Minor. I reproduced both by running: C1 default
  `parameters=None` -> `success True, m -0.999, c 2.998` (truth m=3,
  c=-1; silently swapped, because get_free_parameters() is name-sorted);
  I1 retry after a failed fit -> the model saw `x[0] = 0.0`, expected
  `5.0` (Fitter.fit does not restore `_fit_function` when the fit
  raises; the legacy `inject_x` path has the same defect = upstream
  candidate).
- Fixes (tests first; 3 new tests failed before, pass after): C1
  `parameters` is now required, keyword-only, on FastFitter and
  FastMultiFitter (the harness already passed it by keyword); I1
  FastFitter keeps the native function in `_native_function`; M1 `p`
  handed to the model is read-only (a write raises -> FitError). Added
  `FastMultiFitter == MultiFitter` test (reviewer: it had no test; the
  gate already exercised it). Tests rewritten to declaration order +
  explicit `parameters=` (the old `native_for` derived indices from
  get_free_parameters(), which was circular).
- After fixes: `tests/unit/fast/test_fast_lmfit.py` 13 passed; full
  suite on the branch 1156 passed, 1 skipped; qens-10 re-gated: base
  0.1862s head 0.0495s `3.758x`, exit 0.
- Not fixed, recorded: M2 no check of the model output size (a model
  returning a scalar broadcasts silently; `zip` in FastMultiFitter
  truncates if the number of functions differs from datasets), M3 a
  native model reading a dependent parameter sees a stale value
  (documented only), M4 `Fitter.evaluate(pars)` is broken in the legacy
  Fitter (upstream), weak tests (`test_bounds_respected`,
  fixed-parameter test), untested: other lmfit methods, parameter at a
  bound, 2D x, progress_callback. Decision: DESIGN section 5 item "how a
  native model declares its parameter order" is answered here by the
  required `parameters=` argument (mine, from the evidence above;
  reversible).
- Merged into local `fast` (--no-ff). Full suite on `fast` after merge:
  see next entry. `pixi run check`: NOT RUN (project rule).

## WP3 grouped Jacobian: merged into `fast` (2026-11-10)

- Branch `fast-wp3-grouped-jacobian`, commits 9eb86f9 + 3fc92ca. Review
  (feature-dev:code-reviewer) Important 1-4 reproduced by script before
  fixing: single undeclared leak missed for n_spectra in {2,3,9,11}
  (equal-magnitude steps cancelled), NaN at a domain edge passed,
  `p.size != uses.shape[1]` and a residual longer than `sum(sizes)`
  passed silently.
- Fixes (tests first, 11 failed before, then `51 passed` in
  test_grouped_jacobian.py): random step magnitudes, bounds-aware probe
  steps, `ValueError` on non-finite residual/Jacobian, shape validation
  in `make_jacobian`/`check_pattern`.
- check_pattern on qens-10 / qens-40 / qens-qtb-40 (measured here): no
  error; 14 / 14 / 18 model calls.
- Full suite on the branch (default env): `1207 passed, 1 skipped`.

## WP1 compiled dependents + exact variance: merged into `fast` (2026-11-10)

- Branch `fast-wp1-compiled-dependents`, commits 31b9d73 + 0c9c146.
  Scipy legacy route left out (decision 1 in IMPL-PLAN-wp1.md).
- Gate before review fixes (measured here, interleaved, taskset):
  qens-10 2.952x "indistinguishable" (head spread 0.2650 s, suspect
  one-time SymPy import; not investigated), qens-40 2.630x head faster,
  qens-qtb-40 3.079x head faster, synthetic-100 1.020x
  indistinguishable. Equality gate raised no `ResultMismatch`. NOT
  re-run after the review fixes.
- Review findings reproduced here before fixing: C1 gate accepted
  `((((9**64)**64)**64)**64)**64`; C2 forced fallback still gave
  var(e)=49·var(m) instead of stock 37·var(m); C3 `m if c else -m` gave
  2.0 stock vs -2.0 compiled; I1 `AttributeError` for a
  `DescriptorNumber` input; I3 `compile_variance('abs(a)')` raised
  `PrintMethodNotImplementedError`.
- Fixes: constant-subexpression size bound (2**1000), conditional tests
  must be comparisons, boolean operators only inside such tests,
  RecursionError/MemoryError -> `UnsafeExpression`,
  `apply_exact_variances` only when the fast path ran and never raises
  (warning, stock variance kept), fallback and SymPy-missing lines at
  WARNING, compile/verify failures fall back, real-valued symbols so
  `abs` differentiates.
- Tests after fixes (measured here): default env
  `1321 passed, 58 skipped`; fast-spike-env `1378 passed, 1 skipped`;
  merged `fast` (fast-spike-env) `1429 passed, 1 skipped`.
- Not done, from review "Minor": frozen plan on the `evaluate()` path
  after bounds change, exact variances not persisting past the next
  setter, reserved SymPy names as keys, unbounded `_VARIANCE_FUNCTIONS`.
  Open for the final report.
- Not done: `LegacyFastMultiFitter` shared-dependent/dup cases beyond
  one equals-stock test.

## WP4 scipy engine + grouped Jacobian: merged into `fast` (2026-11-10)

- Branch `fast-wp4-scipy-engine`, commits (port) + 1623a2a (review
  fixes). Ported `scipy_engine.py` and its tests; the tests no longer
  import `benchmarks.harness.workloads` (self-contained QENS-like
  workload in the test file). `engine_kwargs['jacobian_blocks']` kept as
  the pattern API.
- Review (feature-dev:code-reviewer; it ran nothing, all findings were
  "unverified"). I ran each Important finding: CONFIRMED and fixed: (1)
  `LMFit_powell` and unknown kwargs silently ignored (now
  NotImplementedError / TypeError); (2) N == n_params gave errors None,
  lmfit gives values (now max(1, N-n)); (5) `loss='huber'` on a bounded
  problem raised from `lm` (now goes straight to `trf`). REFUTED: (3)
  "lmfit gives None at a bound": measured here lmfit errors m=3.147,
  scipy m=0.144 at m_max=2.0, both finite and different; left as
  documented "not validated against lmfit". Not changed: (4)
  `n_evaluations` describes the final run only and `max_nfev` does not
  bound the Jacobian's model calls (documented difference, equality gate
  does not compare it for scipy routes). Found by my own test, not the
  review: a model returning NaN gave `success=True, chi2=nan` (now
  raises FitError, parameters restored). Also `method_used` cleared at
  the start and set after the write-back.
- Equality gate (`--sparse-jacobian`, rtol per harness for scipy routes;
  exit 0, no ResultMismatch) and speed, measured here, same session,
  interleaved, `taskset -c 2`, repeats 5, rounds 3, NOT final: qens-10
  WP2 3.737x / WP4 4.362x (head 0.0508 s -> 0.0435 s: 1.17x over WP2,
  criterion 1.1x: met); qens-40 WP2 3.115x / WP4 6.205x (0.4930 s ->
  0.2483 s: 1.99x, criterion 2.0x: point estimate 0.5 % short, inside
  the A/A band 0.94-1.08); qens-qtb-40 WP2 3.674x / WP4 6.023x (1.3548 s
  -> 0.8305 s: 1.63x, criterion 1.7x: point estimate 4 % short, inside
  the A/A band). Earlier run before the review fixes: 4.521x / 6.322x /
  5.886x vs develop. Verdict by the brief: not a miss beyond the A/A
  band; the benchmarking machine (WP6) decides.
- Tests: default env `1396 passed, 58 skipped`; fast-spike-env
  `1453 passed, 1 skipped` (merged `fast`). License header script: "All
  Python files have valid SPDX headers."
  (`python tools/license_headers.py check ...`, run directly).
- Test coverage not added (reviewer's list): start exactly at a bound,
  wrong-length model output, `jacobian_blocks` with `max_evaluations`,
  `tolerance` + `minimizer_kwargs['ftol']` collision.

## Final state (2026-11-10)

- `fast` = c64c5de contains WP0, WP7, WP5, WP2, WP1, WP3, WP4 and the
  SPDX sweep. Nothing pushed, no PRs.
- WP6 is yours (benchmarking machine). `pixi run check`: NOT RUN
  (project rule).

## Remaining items + WP6 local run (2026-11-10)

- Done: `Fitter.fit` restores `fit_function` in a `finally` (branch
  `fast-wp0-fit-restore`, test
  `tests/unit/fitting/test_fitter_restore.py`, failed before:
  reproduced); hardening branch `fast-hardening`: `evaluate()` on the
  legacy fast engine rebuilds the plan and re-runs the setters (probe
  showed fast != stock after a bound change before the fix; the
  committed test was not run against the unfixed code), `tolerance` vs
  `minimizer_kwargs['ftol']` disagreement refused, bounded
  `_VARIANCE_FUNCTIONS` (256), `Integer/Float/Rational` refused as
  dependency keys, `fast = ['sympy']` extra in `pyproject.toml`, tests
  for start-on-bound (scipy chi2 38.563 vs lmfit 38.630 measured: scipy
  better), wrong-length model output, `jacobian_blocks` +
  `max_evaluations`, `jac` + `jacobian_blocks` collision, a dependent
  shared by two fit objects. `fast` = ec45712. Suites: default
  `1405 passed, 58 skipped`; fast-spike-env `1462 passed, 1 skipped`.
- Exact variance persistence: documented in `apply_exact_variances`, not
  changed.
- WP6 on THIS machine (not confirmed to be "the benchmarking machine"):
  AC=1, governor performance before and after; `taskset -c 2`, repeats 5
  x rounds 3 (15 fits per side), interleaved, base develop 5660552, head
  `fast` ec45712; raw lines in
  `benchmarks/WP6-local-run-2026-11-10.txt`. Equality gate: all 15 runs
  exit 0. A/A (develop vs develop): 0.978x / 0.990x / 0.993x (qens-10 /
  -40 / -qtb-40), all "indistinguishable". One A/A per workload, so the
  band 0.94-1.08 is not re-measured, only consistent.
  | WP                                                           | qens-10                                                    | qens-40 | qens-qtb-40 | criterion                                   |
  | ------------------------------------------------------------ | ---------------------------------------------------------- | ------- | ----------- | ------------------------------------------- |
  | WP1 vs develop                                               | 2.930x (verdict "indistinguishable": head spread 0.2131 s) | 2.587x  | 2.975x      | >= 2.5x on qens-10/-40: point estimates met |
  | WP2 vs develop                                               | 3.802x                                                     | 3.064x  | 3.587x      | >= 3x: met (qens-40 by 2 %)                 |
  | WP5 over WP2 (0.0489/0.0445; 0.4562/0.4097; 1.2683/1.2061 s) | 1.10x                                                      | 1.11x   | 1.05x       | +9 % / +13 %: 10 % / 11 %                   |
  | WP4 over WP2 (0.0489/0.0399; 0.4562/0.2452; 1.2683/0.7309 s) | 1.23x                                                      | 1.86x   | 1.74x       | 1.1x / 2.0x / 1.7x: met / 7 % short / met   |
  | WP4 vs develop 4.587x / 6.233x / 6.129x.                     |
- Open from this run: qens-40 WP4 over WP2 is 1.86x here and was 1.99x
  in an earlier run today; criterion 2.0x not reliably met on this
  machine. qens-10 WP1 still carries the large head spread (also 0.2650
  s earlier), cause not investigated.

## pixi run fix / check, combined speedup (2026-11-10, after the owner ran `pixi run fix` in the reference checkout)
- Reference checkout: the 71 modified files were split into 4 commits (ruff format/lint on .py; prettier on result JSON, content verified identical by json.load comparison of all 25 files; prettier on docs/pixi.toml/dashboard; the ledger and plans). Prototype tests after the fix: `1395 passed, 1 skipped`.
- `fast` (ce526da): `pixi run check` run by me, all 8 hooks Passed. Faults found first: py-lint (4 fixed by ruff), py-format (17 files), docstring-lint (pydoclint DOC1xx/2xx/5xx in 9 functions, fixed by writing numpydoc sections), nonpy-format (prettier-plugin-toml not found in the worktree; passed with node_modules from the reference checkout linked in temporarily, link removed). `pixi.lock` gets modified by running pixi in a worktree; reverted each time.
- Combined, measured here (same conditions as the WP6 run, one run each, vs develop 5660552): native model + WP4/K + WP5 names: 5.154x / 8.450x / 6.596x (qens-10 / -40 / -qtb-40). Legacy model + WP1 + WP5: 3.224x ("indistinguishable", spread 0.2308 s) / 2.873x / 3.099x.
