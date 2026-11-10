# Test J: opt-in fast `Parameter` arithmetic that also closes audit finding B1 (plan, 2026-11-09)

## Question

Does a corrected `Parameter` operator path (restores the operand's unit
when an operation fails; unit text cached; trusted result constructor)
give the same results, remove a real bug, and speed up what users run
today (stock engine, models that do `Parameter` arithmetic or have
dependent parameters)? Test E ruled out a separate `FastParameter` class
because the remaining creation cost needed a near-copy of `Parameter`;
this tests the smaller alternative: a process-wide opt-in patch in
`_fast/` (`fast_parameter.py`, `install_fast_parameter`, same pattern as
`install_fast_names`), nothing in `variable/` changed.

## Changes (each checked against stock)

1. **B1**: every binary operator is wrapped so a failure restores both
   operands' units (stock converts the other operand in place and
   converts back with no `try/finally`; reproduced with an injected
   failure, no natural failure was found).
2. **Unit text cache**: `unit` is `str(scipp unit)` per read (about 3 us
   in the audit); cached by `sc.Unit`.
3. **Trusted constructor** for `Parameter.from_scipp` (the end of every
   operator): skips the type checks that scipp results cannot fail,
   keeps the value/bound checks and their messages, the name, the
   registry entry and the normalisation of units with numbers.

## Success criteria (before any number is read)

- Equality: 255-case corpus (every operator x operand pair incl. errors,
  units, bounds, variance, names, attribute sets) identical to stock;
  the whole existing unit suite passes with the patch force-installed;
  fits in the A/B pass the equality gate.
- B1: a test fails on stock and passes with the patch (done, injected
  failure).
- Speed: micro-benchmark `fast_parameter_micro`: at least 1.3x on
  `add_same_unit` and `mul_number`; fit A/B (`compare --fast-parameter`,
  stock engine): at least 1.1x beyond the A/A noise on `qens-10`,
  `qens-40`, `dependent-10x100`, `dependent-100x1000`, and no workload
  slower beyond the noise band.
- Decision rule: speed-up in the micro-benchmark but none in fits ->
  keep only the B1 restoration as a recommended upstream `try/finally`;
  no speed-up and no fit gain -> drop the constructor and cache.

## Status (2026-11-09)

Built and unit-tested: `tests/unit/fast/test_fast_parameter.py` (8),
`tests/unit` with the patch installed: 1365 passed, 1 skipped. Harness:
`--fast-parameter` in `compare`/`runner`, `fast_parameter_micro`,
`run_all` group J (micro + A/B on all workloads at 1 and 12 threads).
Not measured. Known limits: thread safety unchanged (the conversion
window of B1 remains, only its failure path is closed);
`DescriptorArray` operators (the same pattern in `_rapply_operation`)
are not patched.
