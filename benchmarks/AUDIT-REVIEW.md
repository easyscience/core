# Review of the independent performance audit (`easyscience_performance_audit.md`, 2026-11-09)

Compared with Tests A-I of this programme. "Checked" means re-measured or re-run on this branch (develop code paths,
`fast-spike-env`, 2026-11-09); "audit only" means taken from the audit without re-measuring.

| Audit item | Overlap with our tests | Valid? | Action |
|---|---|---|---|
| F1 scan in `generate_unique_name` (31 us at 100 live, 1605 us at 5000) | Test E, and the earlier registry finding: 4472 -> 22 us at 16000 live | Yes, same finding (our growth curve is the same shape) | None. Note: ours keeps "highest live + 1" numbering (names identical to develop), the audit's `itertools.count` never reuses numbers and breaks 5 tests |
| F1 "not garbage collection", `yield` generator not thread-safe | Test E answered the same question | Audit only for thread-safety; consistent with our race probes | None |
| F2 `__copy__` through the serializer (86 us) | Not tested | Checked: `copy.copy(Parameter)` = 91 us | Cheap local fix (per-class cache of arg spec and version). Outside fit speed; candidate for a micro-benchmark and a granular upstream PR |
| F3 operand copied in `DescriptorArray._apply_operation` | Not tested (`ParameterArray` removed the operators) | Audit only | Upstream candidate, not for `_fast` |
| F4 unconditional unit conversion in `DescriptorArray.__init__` | `ParameterArray` init is already measured (Test A) | Audit only | None for us |
| F5 unit string rebuilt per read | Not tested | Checked: `Parameter.unit` = 2.8 us | Real but small; fits do not read units in the loop |
| F6 trusted constructor for operator results | Test E ruling: no `FastParameter`; ~7 of the remaining 17 us would need a near-copy | Plausible; consistent with our "do not copy `Parameter`" ruling | None in `_fast`; upstream candidate |
| F7 AST caching for dependents | Test C: string 37.6 us, pre-parsed tree 9.3 us, compiled 0.18 us; Test X/B 3-4x on QENS | Yes. Audit's 43 -> 22 us matches ours. Compiling goes further (40-150x) | Already covered; the compiled path is the stronger answer |
| F7 diamond recomputation | Not tested for updates. Test C variance work is the same graph problem | Checked: `d = b + c` with `b = 2a`, `c = a + 1` is updated **2 times** for one change of `a` | New. Dependency-ordered updates are a valid fix. In our adapter dependents are recomputed once per evaluation in plan order, so the fast path does not have this problem |
| F8 lazy bounds | Not tested | Audit only; changes when errors are raised | Behaviour change: maintainers' decision |
| F9 memory (737 B per `Parameter`) | `ParameterArray` replaces N objects by one | Audit only | None |
| F10 in-place array writes | Test A (`set_values` writes `values[...] =`) | Same idea, already done | None |
| B1 reflected op leaves a unit changed | Not tested | **Not reproduced**: `DescriptorArray.__rsub__(Parameter(unit='s'))` raised `UnitError` and the array stayed in `mm`. The audit used an injected failure after the conversion | Plausible, narrow. Ask the audit author for the failing case before filing |
| B2 variable classes cannot be pickled | Test I (process pool, Dask) | **Checked: `pickle.dumps` fails for `Parameter` and `DescriptorArray` (TypeError)** | Relevant: it blocks process pools and Dask for objects. Our pool driver uses threads and plain floats, so Test I is unaffected |
| Section 5 validate once, evaluate many | Tests B, X, D: exactly this design, measured | Yes, same conclusion | Covered |
| Section 6 dask / threads / multiprocessing | Test I (threads over fits and Jacobian; Dask only if a pool passes) | Consistent. Audit measured scipp array ops, we measure whole fits | Dask stays last in Test I; B2 is a further reason |
| Section 6 Cython | Test D (Cython forms measured) | Consistent | None |
| Section 6 generators | Test E | Same as audit: only for naming | None |

## Summary
- Overlap: F1, F7 (AST), F10, section 5 and section 6 are already covered by Tests A, C, D, E, X and I, with the same direction of result.
- New and checked: the diamond recomputation (2 updates), the 91 us copy, the 2.8 us unit read, and the pickling failure.
- Not reproduced: B1.
- Out of scope for the A/B (changes to `variable/` or `global_object/`): F2, F3, F5, F6, F8, B2. They are separate upstream PRs. The memory note about release-3.0 says to avoid files the 3.0 rewrite touches.
- The audit treats `Parameter` arithmetic in the model as the bottleneck; our fast paths avoid it. The audit's own caveat applies: it did not profile a real fit.
