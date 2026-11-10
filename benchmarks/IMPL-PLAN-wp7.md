# WP7 `ParameterArray`: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL:
> superpowers:executing-plans (inline).

**Goal:** Port the prototype `ParameterArray` (parameter store of the
`_fast` path) into branch `fast`, operator-free.

**Architecture:** `ParameterArray(FastDescriptorArray)`;
`FastDescriptorArray(DescriptorBase)` is a trimmed copy of
`variable/descriptor_array.py` with the arithmetic dunders removed. Both
are new files under `src/easyscience/_fast/`; nothing under `variable/`
or `global_object/` changes. The prototype was built on develop 5660552
= the base of `fast`, so the port is a file copy plus the tests, with no
adaptation.

**Spec:** `DESIGN-fast.md` WP7 row; `SPEC.md` section 4; `ADR-fast.md`
"Foundation".

## Global Constraints

- Worktree `../easyscience-core-wp7`, branch `fast-wp7-parameter-array`
  off `fast`. Local only: no push, no PR.
- Direction from Mark: no arithmetic operators on `ParameterArray`;
  nothing may add one. The existing tests `test_no_arithmetic` and
  `test_arithmetic_raises_type_error` pin it.
- Acceptance (DESIGN): `set_values` of 1000 elements <= 10 us (5.5 us
  measured in Test A); `mins`/`maxs` reads < 1 us; `values` read < 1 us
  (0.96 us, thin margin). Re-measured locally as a regression check
  only; the benchmarking machine decides (WP6).
- Known limits to keep documented in the class docstring (already
  there): `full_value` in-place edits bypass the bounds; the object is
  not picklable (B2), so no process pools.

## Review Focus

- `set_values` with a wrong shape raises `ValueError`; NaN passes
  through; fixed elements keep their value.
- Bounds equal or reversed raise; `None`/NaN bounds raise.
- Unit change after construction raises `AttributeError` (bounds carry
  no unit).
- `to_dict` does not alias the live arrays.
- Construction does not scan the object registry (cost stays flat).

### Task 1: port tests, then source

**Files:** Create `src/easyscience/_fast/__init__.py` (empty),
`descriptor_array.py`, `parameter_array.py`;
`tests/unit/fast/__init__.py` (empty), `test_fast_descriptor_array.py`,
`test_parameter_array.py`. Source: same paths on branch
`faster-fitting`.

- [ ] Step 1: copy the two test files and the empty `__init__.py` files;
      run `pytest tests/unit/fast -q`; expected: collection error
      (`ModuleNotFoundError: easyscience._fast`).
- [ ] Step 2: copy the two source files
      (`git checkout faster-fitting -- <paths>`).
- [ ] Step 3: run `pytest tests/unit/fast -q` -> expected all pass; run
      the whole `tests/unit` -> baseline count plus the new tests,
      nothing else changed.
- [ ] Step 4: micro-measure (not committed): `set_values` on 1000
      elements, `.values`, `.mins`, `.maxs` with `timeit`; record as
      printed.
- [ ] Step 5: commit locally; review with `feature-dev:code-reviewer`;
      name `pixi run check`.
