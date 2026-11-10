# WP0 correctness: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL:
> superpowers:executing-plans (inline; WP0 is small). Steps use checkbox
> syntax.

**Goal:** Close two real defects in `variable/` on `develop`: NaN bounds
from `inf / inf` in `Parameter.__truediv__`, and units left converted
when an operator fails (audit B1).

**Architecture:** Two independent, local fixes in existing files, each
test-first. No new module, no new public API, no `_fast` code. B2
(unpicklable variables) is recorded, not fixed.

**Tech Stack:** Python, scipp, numpy, pytest. Interpreter:
`/home/mark/Projects/easyscience-core/.pixi/envs/default/bin/python`
with `PYTHONPATH=src` (imports the worktree source; checked:
`easyscience.__file__` points into `easyscience-core-fast/src`).

**Spec:** `benchmarks/DESIGN-fast.md` WP0 row;
`benchmarks/AUDIT-REVIEW.md`.

## Global Constraints

- Work in worktree `/home/mark/Projects/easyscience-core-fast`, branch
  `fast/wp0-correctness` off `fast`.
- "`develop` unit suite unchanged": baseline measured here is
  `1053 passed, 1 skipped, 2 warnings`. After WP0 only the new tests are
  added.
- `pixi run check` is NOT RUN (project rule); name it for the owner.
- Failure path never silent: the original exception is re-raised after
  the unit is restored.

## Scope decision (deviation from the DESIGN row, recorded)

DESIGN lists "audit F2/F3/F5/F6/F8" under WP0. `AUDIT-REVIEW.md`
classifies them as speed or behaviour items for separate upstream PRs
(F2 copy cost, F5 unit-string cost, F6 trusted constructor, F8 lazy
bounds = "maintainers' decision"), and F3 is an extra copy. None is a
failing behaviour, so there is nothing a regression test can pin, and
F6/F8 change validation behaviour. They are **not** implemented in WP0.
B1 was "not reproduced" by us; it is covered by an injected-failure
test, the same way the audit found it.

## Direction from Mark (2026-11-10, mid-session)

The arithmetic magic methods of `Parameter`, `DescriptorNumber` and
`DescriptorArray` are being removed (not part of WP0-7; timing unknown,
no document in the repo plans it). Consequences, decided on that basis:

- Both WP0 fixes live in those operators. They are kept small and local
  as a stopgap, because the DESIGN acceptance row asks for them and
  `develop` users keep the operators until the removal lands. Nothing
  new is built on the operators; a later removal deletes the fixes and
  their tests together.
- `ParameterArray` (WP7) is born without operators. The prototype
  already is (`SPEC.md:45`): WP7 keeps it, and a test pins that
  `ParameterArray + 1` raises `TypeError`.
- No WP may add a new operator, or code that depends on one, to the fast
  path.

## Review Focus

- Divisor with both bounds infinite and numerator with finite bounds
  (`Parameter(1.0, min=0, max=2) / Parameter(-2.0, max=-1.0)`): bounds
  must be finite-or-inf, never NaN.
- Divisor `[1, inf)` with numerator `(-inf, inf)`: no NaN, no
  RuntimeWarning.
- Plain `Parameter(1.0) / Parameter(2.0)` unchanged: bounds
  `(-inf, inf)`, no warning (run with `-W error::RuntimeWarning`).
- Division by a zero-valued parameter still raises `ZeroDivisionError`.
- A failure after the conversion leaves both operands in their original
  unit at each of the 7 sites, and the raised error is the original one.

---

### Task 1: NaN bounds in `Parameter.__truediv__`

**Files:**

- Modify: `src/easyscience/variable/parameter.py` (`__truediv__`, the
  final `else:` four-corner branch, about line 1186)
- Test: `tests/unit/variable/test_parameter.py` (append; confirm the
  file name with `ls tests/unit/variable`)

**Interfaces:** Produces: no signature change. Behaviour: a corner
`a / b` with `a` and `b` both infinite is replaced by
`sign(a) * sign(b) * inf` instead of NaN.

- [ ] **Step 1: Failing tests** (named
      `test_truediv_infinite_bounds_not_nan`, parametrised):
  - `Parameter(1.0) / Parameter(-2.0, max=-1.0)` -> `min == -inf`,
    `max == inf`
  - `Parameter(1.0, min=0.0, max=2.0) / Parameter(-2.0, max=-1.0)` ->
    neither bound NaN
  - `Parameter(1.0) / Parameter(2.0, min=1.0)` -> neither bound NaN
  - `Parameter(1.0) / Parameter(2.0)` -> `(-inf, inf)`
  - each wrapped in
    `warnings.catch_warnings(); warnings.simplefilter('error')`.
  - `test_truediv_by_zero_value_raises`:
    `Parameter(1.0) / Parameter(0.0)` raises `ZeroDivisionError`.
- [ ] **Step 2: Run**
      `PYTHONPATH=src <python> -m pytest tests/unit/variable/test_parameter.py -k truediv -q`.
      Expected: the first three fail (NaN and/or RuntimeWarning).
- [ ] **Step 3: Implement.** In the four-corner branch compute the
      corners under `np.errstate(invalid='ignore')` and replace each NaN
      corner by `np.sign(a) * np.sign(b) * np.inf` (a, b = the corner's
      numerator and denominator). Widening a bound is safe; narrowing is
      not.
- [ ] **Step 4: Run** the same command, then the whole
      `tests/unit/variable`. Expected: all pass.
- [ ] **Step 5: Commit** (see Commit policy below).

### Task 2: unit restore with `try/finally` (audit B1)

**Files:**

- Modify: `src/easyscience/variable/descriptor_number.py` (`__add__`
  ~468-476, `__sub__` ~499-507)
- Modify: `src/easyscience/variable/parameter.py` (`__add__` ~978-996,
  `__radd__` ~1024-1034, `__sub__` ~1054-1068, `__rsub__` ~1092-1102)
- Modify: `src/easyscience/variable/descriptor_array.py`
  (`_apply_reverse_operation` ~613-627)
- Test: `tests/unit/variable/test_unit_restore.py` (new)

**Interfaces:** Produces: no signature change. Pattern at each site:
after the successful conversion, compute inside `try:` and put the
restore call in `finally:`.

- [ ] **Step 1: Failing tests.** Parametrised over the 7 sites
      (`DescriptorNumber.__add__/__sub__`,
      `Parameter.__add__/__radd__/__sub__/__rsub__`,
      `DescriptorArray.__rsub__` or the reverse op that reaches line
      627): operands in different but convertible units (`m` and `mm`);
      monkeypatch one call made after the conversion (for example
      `DescriptorNumber.full_value` raising `RuntimeError('injected')`
      for the converted operand); assert
      `pytest.raises(RuntimeError, match='injected')`, then assert both
      operands still report their original `unit` and `value`.
- [ ] **Step 2: Run**
      `... -m pytest tests/unit/variable/test_unit_restore.py -q`.
      Expected: FAIL (operand left in the other unit). If a site cannot
      be made to fail, say so in the ledger and keep the finally anyway.
- [ ] **Step 3: Implement** `try/finally` at the 7 sites. The conversion
      itself stays outside the `try`, with its existing `UnitError`
      message.
- [ ] **Step 4: Run** the new file, then the full unit suite. Expected:
      baseline 1053 passed + new tests, 1 skipped.
- [ ] **Step 5: Commit.**

### Task 3: record, no code

- [ ] Ledger: B2 recorded as a known limitation (`pickle.dumps` fails
      for `Parameter` and `DescriptorArray`, from `AUDIT-REVIEW.md`; not
      re-run here); F2/F3/F5/F6/F8 deferred with the reason above.
- [ ] Final verification (`superpowers:verification-before-completion`):
      full suite command and output, plus `git diff --stat`. Name
      `pixi run check` for the owner.

## Commit policy

The brief says never commit without asking; the user handed the whole
implementation over and said they will do nothing. Interpretation,
recorded in the ledger: local commits on `fast/wp*` branches and local
merges into `fast` are part of the hand-off. No push, no remote
operation, no other branch touched, no `pixi run check`.
