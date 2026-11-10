# Benchmark Harness and Test A (ParameterArray) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps
> use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the A/B benchmark harness (baseline = `develop`
worktree) and the `ParameterArray` class with its fast `DescriptorArray`
copy, then measure Test A against the spec's criteria.

**Architecture:** New code only: `benchmarks/harness/` (runner,
workloads, comparison, micro-benchmarks) and `src/easyscience/_fast/`
(fast copy of `descriptor_array.py` without arithmetic, plus
`ParameterArray`). No existing file is edited. The harness runs the same
workload files against two import trees (`develop` worktree, this
branch) in separate subprocesses and refuses to report a speed-up unless
fit results match.

**Tech Stack:** Python 3.14 (pixi default env), NumPy, scipp 26.x,
lmfit, pytest. `fast-spike-env` is not needed for this plan.

**Spec:** `/home/mark/Projects/easyscience-core/benchmarks/SPEC.md`
(sections 3, 4, 9, 10 apply here; sections 5 to 8 get later plans).

## Global Constraints

- Strangler fig: no edits to existing files under `src/` or
  `tests/unit/`; new code lives in `src/easyscience/_fast/` and
  `benchmarks/`. (Spec §1)
- `develop` is the speed baseline, in a git worktree. (Spec §1)
- Success = identical fit results to `develop` within a stated
  tolerance, then a measured speed-up. (Spec §1)
- `ParameterArray` has no arithmetic dunders; using it as an operand
  raises `TypeError`. (Spec §4)
- `values`, `mins`, `maxs`, `variances` are float64 views; test with
  `np.shares_memory`. (Spec §4)
- Bounds enforced by one vectorised `np.clip` on write. No observers, no
  dependents. (Spec §4)
- Criteria (proposed): setting 1000 values <= 10 us; reading `.values` /
  `.mins` / `.maxs` < 1 us. (Spec §4)
- Timing numbers come only from harness output; anything not run is
  labelled "unverified". (Spec §1)
- Claude implements; the developer reviews. **No commits without
  asking**: every "Checkpoint" step means stop and ask the developer.
  Make each change in one considered pass (project `CLAUDE.md`).
- Before writing scientific code, load the `scipp-easyscience-expert`
  skill (user rule).
- Harness tests live in `benchmarks/tests/` and run with
  `pixi run python -m pytest benchmarks/tests -v`, so they never join
  CI. `_fast` unit tests live in `tests/unit/fast/`.

## Review Focus

Failure modes the spec implies; each has a test in the owning task:

1. Empty array (length 0): constructing and calling `set_values` must
   not crash. (Task 6)
2. NaN or inf in `set_values` input: behaviour must be explicit (NaN
   passes through `np.clip` unchanged; documented, tested). (Task 6)
3. `min > max`, value outside bounds, or `min == max` at construction:
   `ValueError`, mirroring `Parameter.__init__`. (Task 6)
4. Writing through the raw `.values` view bypasses clamping; only
   `set_values` clamps. Documented and tested so nobody assumes
   otherwise. (Task 6)
5. `convert_unit` after construction would leave `mins`/`maxs` in the
   old unit: it must raise instead. (Task 6)

## File Structure

| File                                        | Responsibility                                            |
| ------------------------------------------- | --------------------------------------------------------- |
| `benchmarks/harness/workloads.py`           | Build the three workloads deterministically               |
| `benchmarks/harness/runner.py`              | Time one workload N times in one import tree; write JSON  |
| `benchmarks/harness/compare.py`             | Run runner in both trees, check equality, print speed-up  |
| `benchmarks/harness/micro.py`               | Per-operation micro-benchmarks, incl. `EasyBase.__init__` |
| `benchmarks/tests/`                         | Tests for the harness and the criteria/race checks        |
| `src/easyscience/_fast/__init__.py`         | Package marker, no exports yet                            |
| `src/easyscience/_fast/descriptor_array.py` | Copy of `variable/descriptor_array.py` minus arithmetic   |
| `src/easyscience/_fast/parameter_array.py`  | `ParameterArray`                                          |
| `tests/unit/fast/`                          | Unit tests for the two `_fast` modules                    |

---

### Task 1: Workloads

**Files:**

- Create: `benchmarks/harness/__init__.py`,
  `benchmarks/harness/workloads.py`
- Test: `benchmarks/tests/test_workloads.py`

**Interfaces:**

- Produces:
  `@dataclass Workload(name: str, obj, fit_function: Callable, x: np.ndarray, y: np.ndarray, weights: np.ndarray, n_free: int)`;
  `synthetic(n_free: int, n_points: int = 2000, seed: int = 0) -> Workload`;
  `dependent_heavy(n_free: int, n_dependents: int, n_points: int = 2000, seed: int = 0) -> Workload`;
  `multi_detector(n_datasets: int, n_points: int = 500, seed: int = 0) -> MultiWorkload`
  (same fields, lists of `x`/`y`/`weights`/`fit_function`);
  `WORKLOADS: dict[str, Callable]` keyed `'synthetic-10'`,
  `'synthetic-100'`, `'synthetic-1000'`, `'dependent-10x100'`,
  `'dependent-100x1000'`, `'multi-4'`, `'multi-64'`.

- [ ] **Step 1: Write failing tests** in `test_workloads.py`:
  - `test_synthetic_free_parameter_count`:
    `len(synthetic(10).obj.get_free_parameters()) == 10`, same for 100
    and 1000.
  - `test_dependent_heavy_counts`: `dependent_heavy(10, 100)` has 10
    free parameters and 100 parameters with `independent is False`.
  - `test_multi_detector_shapes`: `multi_detector(4)` has 4 datasets,
    each with `x.shape == y.shape == weights.shape`.
  - `test_deterministic`: two calls with the same seed give equal `y`.
  - `test_synthetic_recovers_truth_small`: fitting `synthetic(10)` with
    `Fitter(w.obj, w.fit_function).fit(w.x, w.y, weights=w.weights)`
    reports success.
- [ ] **Step 2: Run**
      `pixi run python -m pytest benchmarks/tests/test_workloads.py -v`.
      Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the three builders in `workloads.py`. The
      model is a sum of `n_free // 3` Gaussians (amplitude, centre,
      width per peak) on `np.linspace(0, 100, n_points)`, with Gaussian
      noise from `np.random.default_rng(seed)` and `weights = 1/sigma`.
      Use a `ModelBase` subclass that attaches `Parameter`s with
      `setattr(self, f'p{i}', Parameter(...))` (verify
      `get_all_variables` finds them via `dir(self)`; if not, fall back
      to properties built in a loop). Dependents use
      `Parameter.make_dependent_on('a*2', {'a': free_param})`. Free
      parameters need finite bounds so fits stay well-behaved. Load
      `scipp-easyscience-expert` first.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Checkpoint:** ask the developer whether to commit
      `benchmarks/harness/` and `benchmarks/tests/`.

### Task 2: Runner

**Files:**

- Create: `benchmarks/harness/runner.py`
- Test: `benchmarks/tests/test_runner.py`

**Interfaces:**

- Consumes: `WORKLOADS` from Task 1.
- Produces: `run_workload(name: str, repeats: int = 7) -> dict`
  returning keys `name`, `repeats`, `times_s: list[float]`, `median_s`,
  `spread_s` (max minus min), `result` (`p: list[float]`, `chi2: float`,
  `n_evaluations: int`), `env` (`python`, `numpy`, `scipp`,
  `easyscience_file`, `git_sha`). CLI:
  `python -m benchmarks.harness.runner NAME --repeats N --out FILE.json`.

- [ ] **Step 1: Write failing tests**: `test_run_workload_keys` (all
      keys above present for `'synthetic-10'` with `repeats=2`),
      `test_repeat_count` (`len(times_s) == 2`),
      `test_records_import_tree` (`env['easyscience_file']` ends with
      `src/easyscience/__init__.py`), `test_cli_writes_json` (invoke
      with `subprocess`, load the file).
- [ ] **Step 2: Run**
      `pixi run python -m pytest benchmarks/tests/test_runner.py -v`.
      Expected: FAIL.
- [ ] **Step 3: Implement** `run_workload`. Each repeat rebuilds the
      workload (fresh `Parameter`s, same seed) so repeats are
      independent; time only the `fit` call with `time.perf_counter`.
      Take `chi2` and `n_evaluations` from the first repeat's
      `FitResults` and assert every repeat matches it. `git_sha` from
      `git rev-parse HEAD` in the tree containing `easyscience_file`.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Checkpoint:** ask about committing.

### Task 3: Comparison and the baseline worktree

**Files:**

- Create: `benchmarks/harness/compare.py`
- Test: `benchmarks/tests/test_compare.py`

**Interfaces:**

- Consumes: runner JSON from Task 2.
- Produces: `class ResultMismatch(Exception)`;
  `compare_results(base: dict, head: dict, rtol: float = 1e-6) -> dict`
  returning `speedup` (base median / head median), both medians and
  spreads; raises `ResultMismatch` if `p` or `chi2` differ beyond `rtol`
  or `n_evaluations` differ.
  `run_in_tree(tree: Path, name: str, repeats: int) -> dict` runs the
  runner CLI in a subprocess with `PYTHONPATH=<tree>/src`. CLI:
  `python -m benchmarks.harness.compare NAME --base <develop worktree> --repeats N`.

- [ ] **Step 1: Write failing tests** with hand-built dicts:
      `test_equal_results_give_speedup` (medians 2.0 vs 1.0 gives
      `speedup == 2.0`), `test_chi2_mismatch_raises`,
      `test_p_mismatch_raises`, `test_n_evaluations_mismatch_raises`.
- [ ] **Step 2: Run**
      `pixi run python -m pytest benchmarks/tests/test_compare.py -v`.
      Expected: FAIL.
- [ ] **Step 3: Implement** `ResultMismatch`, `compare_results`,
      `run_in_tree`, and the CLI table output (one row per workload:
      base median, head median, spread, speedup).
- [ ] **Step 4: Run** the test command. Expected: PASS.
- [ ] **Step 5: Create the baseline worktree:**
      `git worktree add ../easyscience-core-develop develop`. Verify
      `git -C ../easyscience-core-develop rev-parse HEAD` prints
      `5660552a4809a33a0d355c3ae14d942068f6f572` (or the current
      `develop` tip; record which).
- [ ] **Step 6: Verify import isolation** (the editable install may beat
      `PYTHONPATH`): run
      `run_in_tree(Path('../easyscience-core-develop'), 'synthetic-10', 1)`
      and check `env['easyscience_file']` points into the worktree. If
      it points at this branch, change `run_in_tree` to call `python -c`
      with `sys.path.insert(0, <tree>/src)` before importing, and repeat
      until the check passes. This step must pass before any speed
      number is trusted.
- [ ] **Step 7: A/A noise floor:** run `compare` with `--base` set to
      this branch itself for `synthetic-100`. Expected: `speedup` within
      the spreads of 1.0. Record the measured noise in
      `benchmarks/RESULTS.md`.
- [ ] **Step 8: Checkpoint:** ask about committing; the worktree lives
      outside the repo.

### Task 4: Micro-benchmarks and the EasyBase decision

**Files:**

- Create: `benchmarks/harness/micro.py`
- Test: `benchmarks/tests/test_micro.py`

**Interfaces:**

- Produces: `run_micro(n: int = 2000) -> dict[str, float]` returning
  microseconds per operation under keys `float_add`, `scalar_value_set`,
  `parameter_value_set`, `parameter_add`, `parameter_mul`,
  `set_1000_params`, `read_1000_values`, `read_1000_mins`,
  `easybase_init`, `descriptor_array_init_1000`. CLI prints a table.

- [ ] **Step 1: Write failing test** `test_run_micro_keys`: result
      contains every key above and all values are positive floats.
- [ ] **Step 2: Run**
      `pixi run python -m pytest benchmarks/tests/test_micro.py -v`.
      Expected: FAIL.
- [ ] **Step 3: Implement** `run_micro` porting the survey's `bench.py`
      (scratchpad
      `/tmp/claude-1000/-home-mark-Projects-easyscience-core/e2d1dd59-9a00-432f-a06e-85477f36eef5/scratchpad/bench.py`)
      and adding `easybase_init` (time `EasyBase()` construction) and
      `descriptor_array_init_1000` (time
      `DescriptorArray(np.zeros(1000))`).
- [ ] **Step 4: Run** the test command. Expected: PASS.
- [ ] **Step 5: Decision gate:** run
      `pixi run python -m benchmarks.harness.micro` and record the
      output in `benchmarks/RESULTS.md`. Decision rule: copy
      `descriptor_base.py` into `_fast/` only if `easybase_init` is at
      least 25% of `descriptor_array_init_1000`; otherwise import the
      original. Write the decision and the two numbers into `RESULTS.md`
      and replace the "not yet verified" `EasyBase.__init__` line in
      `SPEC.md` §12.
- [ ] **Step 6: Capture the develop baseline:** run `compare` for every
      key in `WORKLOADS` against the worktree, save JSON under
      `benchmarks/results/develop-<sha>.json`. Tasks 6 to 8 do not need
      this, but later plans compare against it.
- [ ] **Step 7: Checkpoint:** ask about committing.

### Task 5: Fast copy of `descriptor_array.py`

**Files:**

- Create: `src/easyscience/_fast/__init__.py` (empty),
  `src/easyscience/_fast/descriptor_array.py`
- Test: `tests/unit/fast/__init__.py`,
  `tests/unit/fast/test_fast_descriptor_array.py`

**Interfaces:**

- Consumes: `easyscience.variable.descriptor_base.DescriptorBase` (or
  `_fast/descriptor_base.py` only if Task 4's gate said copy).
- Produces: `class FastDescriptorArray(DescriptorBase)` with the
  original's constructor
  `(value, *, unit='', variance=None, unique_name=None, description=None, url=None, display_name=None, dimensions=None)`,
  `from_scipp`, `full_value`, `value`, `variance`, `error`,
  `dimensions`, `unit`, `convert_unit`, `to_dict`, `__repr__`,
  `__copy__`, `sum`; no arithmetic dunders, no `__getitem__`, no
  `_apply_operation` or `_rapply_operation`, no `trace`.

- [ ] **Step 1: Write failing tests**:
  - `test_constructor_parity` (parametrized over valid inputs, list and
    ndarray, with and without variance and unit):
    `FastDescriptorArray(...)` and `DescriptorArray(...)` give equal
    `value`, `variance`, `unit`.
  - `test_constructor_errors_match` (parametrized over bad inputs:
    non-list value, negative variance, wrong-shape variance, bad unit
    type, wrong `dimensions` length): both classes raise the same
    exception type.
  - `test_arithmetic_raises_type_error`: for each of `a + 1`, `1 + a`,
    `a - 1`, `a * a`, `a / 2`, `a ** 2`, `-a`, `abs(a)`:
    `pytest.raises(TypeError)`.
  - `test_value_setter_keeps_buffer`: after
    `before = a.value; a.value = np.arange(n, dtype=float)`,
    `np.shares_memory(before, a.value)` is true and values are updated.
  - `test_value_setter_shape_error`: wrong shape raises `ValueError`, as
    in the original.
- [ ] **Step 2: Run**
      `pixi run python -m pytest tests/unit/fast/test_fast_descriptor_array.py -v`.
      Expected: FAIL (module missing).
- [ ] **Step 3: Implement** by copying `variable/descriptor_array.py`
      and deleting every item listed under "no" above. Change the
      `value` setter so a float64 input is written without `astype`
      (`self._array.values[...] = value`); other dtypes are converted
      first. Keep the original's validation messages. Add a header
      comment naming the source file and commit `5660552`. Reuse
      `DescriptorNumber` only for `sum` and `from_scipp`'s scalar case,
      as the original does.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Run** `pixi run unit-tests`. Expected: all existing
      tests still pass (nothing existing was edited).
- [ ] **Step 6: Checkpoint:** ask about committing.

### Task 6: `ParameterArray`

**Files:**

- Create: `src/easyscience/_fast/parameter_array.py`
- Test: `tests/unit/fast/test_parameter_array.py`

**Interfaces:**

- Consumes: `FastDescriptorArray` from Task 5.
- Produces: `class ParameterArray(FastDescriptorArray)` with constructor
  `(value: list | np.ndarray, *, min: list | np.ndarray | float = -np.inf, max: list | np.ndarray | float = np.inf, free: list | np.ndarray | bool = True, names: Sequence[str] | None = None, unit: str = '', variance=None, unique_name=None, description=None, url=None, display_name=None)`;
  read-only properties `values`, `mins`, `maxs`, `variances`
  (`np.ndarray` float64 or `None` for `variances` when unset), `free`
  (bool array), `names` (`tuple[str, ...]`);
  `set_values(new: np.ndarray) -> None`; `to_dict` including `min`,
  `max`, `free`, `names`.

- [ ] **Step 1: Write failing tests** (all in
      `test_parameter_array.py`):
  - Views (spec §4): `test_values_is_view`
    (`np.shares_memory(a.values, a.full_value.values)`);
    `test_mins_maxs_are_float64_contiguous` (`dtype == np.float64`,
    `flags.c_contiguous`, and the same object is returned on repeated
    access).
  - `test_set_values_clamps`: with `min=0, max=10`,
    `set_values(np.array([-5, 5, 50]))` gives `[0, 5, 10]` and writes
    into the existing buffer (`np.shares_memory` with the previous
    `values`).
  - `test_set_values_shape_error`: wrong shape raises `ValueError`.
  - `test_no_arithmetic`: `a + 1`, `a * a`, `-a` raise `TypeError`.
  - Review Focus 3: `test_bounds_validation` parametrized to mirror
    `Parameter.__init__`: value below `min` raises `ValueError`; above
    `max` raises `ValueError`; `min == max` (via
    `math.isclose(..., rel_tol=1e-9)`) raises `ValueError`; `min > max`
    raises `ValueError`.
  - Review Focus 1: `test_empty_array`: `ParameterArray([])` constructs;
    `set_values(np.array([]))` does not raise.
  - Review Focus 2: `test_set_values_nan_passes_through` and
    `test_set_values_inf_clamps` (`inf` with `max=10` gives `10`; `nan`
    stays `nan`).
  - Review Focus 4: `test_raw_view_write_is_not_clamped`:
    `a.values[0] = 1e9` leaves `1e9` (documents that only `set_values`
    clamps).
  - Review Focus 5: `test_convert_unit_after_construction_raises`:
    `convert_unit('mm')` on a `'m'` array raises `AttributeError`;
    construction with `unit='100m'` still works (the base class
    normalises it during init).
  - `test_to_dict_keeps_bounds`: `to_dict()` contains `min`, `max`,
    `free`, `names`; `ParameterArray.from_dict(a.to_dict())` has equal
    `mins`, `maxs`, `free`, `names`. If the generic serializer needs
    adjustment, make `to_dict`/constructor agree, not the test.
  - `test_names_default`: `names is None` produces `('p0', 'p1', ...)`;
    a wrong-length `names` raises `ValueError`.
  - `test_non_1d_rejected`: a 2-D `value` raises `ValueError`.
- [ ] **Step 2: Run**
      `pixi run python -m pytest tests/unit/fast/test_parameter_array.py -v`.
      Expected: FAIL.
- [ ] **Step 3: Implement** `ParameterArray`. Store `_mins`, `_maxs` as
      float64 arrays and `_free` as a bool array broadcast to
      `value.shape`; scalar bounds broadcast. `set_values` uses
      `np.clip(new, self._mins, self._maxs, out=self._array.values)`.
      Override `convert_unit` to delegate to the base during `__init__`
      (flag set after bounds exist) and raise `AttributeError`
      afterwards. Validate bounds with the same checks and messages
      shape as `Parameter.__init__` (read `parameter.py:100-160` first).
      1-D only.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Run** `pixi run unit-tests`. Expected: pass. Report the
      output as printed.
- [ ] **Step 6: Checkpoint:** name `pixi run check` for the developer to
      run (project rule), then ask about committing.

### Task 7: Test A criteria and race checks

**Files:**

- Create: `benchmarks/harness/test_a.py`
- Test: `benchmarks/tests/test_a_criteria.py`,
  `benchmarks/tests/test_races.py`

**Interfaces:**

- Consumes: `ParameterArray`, `run_micro` keys `set_1000_params`,
  `read_1000_values`.
- Produces:
  `measure_test_a(n: int = 1000, repeats: int = 2000) -> dict[str, float]`
  returning microseconds under `set_values_us`, `read_values_us`,
  `read_mins_us`, `read_maxs_us`.

- [ ] **Step 1: Write the tests.** `test_a_criteria.py`:
      `set_values_us <= 10` and each read `< 1` (spec §4); mark with
      `@pytest.mark.benchmark` and register the marker in
      `benchmarks/tests/conftest.py` so it is deselected unless
      `-m benchmark` is passed (timing assertions must not flake on a
      loaded machine). `test_races.py`: (a) `test_ownership_per_thread`:
      8 threads, each with its own `ParameterArray`, 2000 `set_values`
      calls with per-thread seeds; each final array equals the serial
      result. (b) `test_legacy_unit_mutation_probe`: one thread loops
      `a + b` (`a` in `m`, `b` in `mm`) while another reads `b.unit`
      20000 times; record the count of reads that saw a unit other than
      `'mm'`. This test asserts nothing about the count; it prints it
      and writes it to `benchmarks/RESULTS.md` as a hazard measurement
      on whichever tree is importable. Label it "can show a race exists,
      not that none does" (spec §10).
- [ ] **Step 2: Run**
      `pixi run python -m pytest benchmarks/tests/test_a_criteria.py benchmarks/tests/test_races.py -m "not benchmark" -v`.
      Expected: FAIL (`measure_test_a` missing; races import fails).
- [ ] **Step 3: Implement** `measure_test_a` in `test_a.py` (median of
      `repeats` calls via `time.perf_counter_ns`).
- [ ] **Step 4: Run** the same command. Expected: PASS for the race
      tests. Then run
      `pixi run python -m pytest benchmarks/tests/test_a_criteria.py -m benchmark -v`.
      Report each number and whether it met the criterion, as printed.
      If a criterion is missed, report it; do not loosen it silently.
- [ ] **Step 5: Run the legacy hazard probe on `develop`** by running
      `test_legacy_unit_mutation_probe` with `PYTHONPATH` pointing at
      the worktree; record both trees' counts in `RESULTS.md`.
- [ ] **Step 6: Checkpoint:** ask about committing.

### Task 8: Test A A/B report

**Files:**

- Modify: `benchmarks/RESULTS.md`
- Create: none

- [ ] **Step 1: Run** `pixi run python -m benchmarks.harness.micro` on
      the branch and compare to the `develop` baseline from Task 4 for
      `set_1000_params`, `read_1000_values`, `read_1000_mins`.
- [ ] **Step 2: Write `benchmarks/RESULTS.md` section "Test A"** with:
      the three numbers from each tree, the criteria and whether each
      was met, the A/A noise floor from Task 3, the EasyBase decision,
      and the hazard counts from Task 7. State plainly what was not
      measured (whole-fit time: Test A adds no fast path).
- [ ] **Step 3: Update `SPEC.md` §12** to remove items this plan
      verified and list any new unknowns.
- [ ] **Step 4: Checkpoint:** ask the developer to review `RESULTS.md`;
      then the plan for Test B (lmfit fast path) can be written.

---

## Self-review notes

- **Spec coverage:** §3 workloads, equality assertions and the
  `EasyBase` measurement are Tasks 1 to 4; §4 is Tasks 5 to 8; §9
  golden-value behaviour is used from Task 1 on (workloads) and gets its
  own equivalence tests in the Test C/X plans; §10 race rules for A are
  Task 7. §5 to 8 are intentionally deferred.
- **Not verified when written:** that `PYTHONPATH` beats the editable
  install (Task 3 step 6 checks it); that `setattr`-attached parameters
  are found by `get_all_variables` (Task 1 step 3 checks it); that the
  generic serializer round-trips the new constructor kwargs (Task 6 test
  decides).
