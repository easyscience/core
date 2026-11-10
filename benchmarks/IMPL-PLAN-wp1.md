# WP1 compiled dependents + exact variance (legacy models, X + C): Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL:
> superpowers:executing-plans (inline; the code is a port).

**Goal:** Port the legacy-model fast path: dependent expressions
compiled once (AST gate, no SymPy), direct value writes when provably
safe, exact first-order variance after the fit, stock engine with a
logged line for anything ineligible.

**Architecture:** `sympy_dependency.py` (gate + compilers, SymPy
imported lazily inside functions) and `legacy_adapter.py`
(`LegacyFastLMFit(LMFit)`, `LegacyFastFitter`, `LegacyFastMultiFitter`,
`apply_exact_variances`). New files under `_fast/`; nothing under
`variable/` changes. Uses `ParameterArray` (WP7, in `fast`).

**Spec:** `DESIGN-fast.md` WP1 row; `REPORT.md` section 2 (eligibility);
`ADR-fast.md` X + C.

## Global Constraints

- Branch `fast-wp1-compiled-dependents` off `fast`, worktree
  `../easyscience-core-wp1`. Local only.
- Acceptance: equality gate (chi2, parameters, errors) against
  `develop`; >= 2.5x on `qens-10`/`qens-40`; `synthetic-100` ~1.0x is
  expected, no gain claimed; ineligible models run the stock engine and
  log one line (a test exercises it).
- Interpreter for tests that need SymPy:
  `.pixi/envs/fast-spike-env/bin/python` (SymPy 1.14.0 there; the
  default env has none). Tests that need SymPy skip via
  `pytest.importorskip` (as the prototype does for
  `test_sympy_dependency.py`).

## Decisions taken (hand-off; logged in the ledger, reversible)

1. **Leave out the scipy legacy route** (`LegacyScipyLM`,
   `_LegacyScipyMixin`, `LegacyScipyFitter`, `LegacyScipyMultiFitter`,
   prototype lines 277-354, and the `ScipyLeastSquares` import). Reason:
   not in the WP1 row; the ADR gives legacy models only X + C on lmfit
   ("K needs a declared pattern"); including it would make WP1 depend on
   WP4, WP2 and WP3. Matching tests (prototype `test_legacy_adapter.py`
   lines 170-204) are left out too.
2. **SymPy stays lazy, no packaging change.** Values need no SymPy (AST
   path). Only the exact variance imports it, and it already logs "SymPy
   is not installed: dependents keep the stock (Scipp) variance." (=
   `develop` behaviour). Adding an extra to `pyproject.toml` is a
   dependency change for the owner; flagged, not done.

## Review Focus

- A dependent with a conditional/unsafe expression, mixed units, an
  observed parameter or a custom function falls back to the stock engine
  and logs the reason (no silent wrong value).
- `register_function` rejects names that shadow built-ins; the gate
  refuses attribute access, subscripts, lambdas, big exponents.
- After the fit, dependents hold the same value and a consistent
  variance as with `develop`; a diamond dependency gets the exact
  variance, not the double-counted stock one.
- A failing model restores the parameter values and raises `FitError`.
- No observer fires during the loop.

### Task 1: port

**Files:** Create `src/easyscience/_fast/sympy_dependency.py`,
`src/easyscience/_fast/legacy_adapter.py` (trimmed),
`tests/unit/fast/test_sympy_dependency.py`,
`tests/unit/fast/test_legacy_adapter.py` (trimmed).

- [ ] Copy both test files from `faster-fitting`, delete the scipy block
      (lines 170-204) and its import; run: expect collection errors for
      the missing modules.
- [ ] Copy `sympy_dependency.py`; copy `legacy_adapter.py` lines 1-276
      without the `ScipyLeastSquares` import.
- [ ] Run `tests/unit/fast` in the default env (SymPy tests skip) and in
      `fast-spike-env` (all run); run the full suite; record counts as
      printed.
- [ ] Equality gate + speed: `benchmarks.harness.compare` on `qens-10`,
      `qens-40` with `--legacy-fast`, base
      `../easyscience-core-develop`, pinned with an external `taskset`;
      `synthetic-100` as the no-gain check.
- [ ] Commit; review with `feature-dev:code-reviewer` (focus: the Review
      Focus list); name `pixi run check`.
