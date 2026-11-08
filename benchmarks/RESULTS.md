# Results log

All numbers are copied from harness output. Machine: the developer's laptop (Linux 7.2.8, pixi default env,
Python 3.14, scipp 26.9.0). Anything not listed was not run.

## Harness validation

- Baseline worktree: `../easyscience-core-develop` at `5660552a4809a33a0d355c3ae14d942068f6f572` (same commit as
  this branch's start, so A/A and A/B differ only by the `_fast` code added later).
- Import isolation: `run_in_tree(../easyscience-core-develop, 'synthetic-10', 1)` reported
  `easyscience_file = /home/mark/Projects/easyscience-core-develop/src/easyscience/__init__.py`. `PYTHONPATH` beats
  the editable install.
- A/A noise floor (`synthetic-100`, base = head = this branch, 5 repeats):
  `base 0.2170s (spread 0.0066) | head 0.2205s (spread 0.0153) | speedup 0.984x`.
  The first single pair is superseded by three interleaved A/A pairs (`compare.py`, `synthetic-100`, base = head =
  this branch, 1 round x 5 repeats each): speed-ups 0.940x, 1.062x, 1.083x, all verdict `indistinguishable`.
  So on this machine a ratio inside about 0.94-1.08 is noise at this repeat count; only believe a ratio outside
  that band whose verdict is not `indistinguishable`.

## Micro-benchmarks (µs per call, `python -m benchmarks.harness.micro`, 1000 `Parameter`s alive)

| operation | branch | develop worktree |
|---|---|---|
| float_add | 0.016 | 0.018 |
| scalar_value_set | 0.233 | 0.252 |
| parameter_value_set | 1.344 | 1.401 |
| parameter_add | 305.152 | 292.253 |
| parameter_mul | 298.058 | 290.096 |
| set_1000_params | 1175.859 | 1235.893 |
| read_1000_values | 275.103 | 283.559 |
| read_1000_mins | 275.514 | 280.095 |
| easybase_init | 94.478 | 90.501 |
| descriptor_array_init_1000 | 260.813 | 266.172 |

The branch equals `develop` at this point (no `_fast` code used yet), so the two columns are an A/A pair; they agree within
a few percent, consistent with the noise floor above.

## Finding: object creation cost grows with the number of live objects

Reproduce with `python -m benchmarks.harness.registry_scaling`. A later run (a+b: 45 us at +0 live objects, 425 us at
+1000, 1546 us at +4000, 4289 us at +16000) shows the same growth; the table below is the first run.

`GlobalObject.generate_unique_name` (`global_object.py:46`) scans every name in the registry for each new object that
has no explicit `unique_name`. The registry holds weak references, so only *live* objects count. Measured in a fresh
process (µs per call, median of 5 runs of 300):

| live objects (approx.) | `a + b` | `EasyBase()` | `Parameter(0.0)` |
|---|---|---|---|
| 2 | 45.3 | 2.8 | 24.9 |
| 1002 | 424.4 | 139.1 | 421.6 |
| 4002 | 1082.8 | 500.9 | 1547.5 |
| 16002 | 4309.3 | 1393.5 | 4391.9 |

Consequences for the programme:
- The survey's earlier figure for `a + b` (about 55 µs) was measured with almost no other objects alive. In a model with
  1000 parameters the same operation costs about 300-420 µs.
- Every temporary `Parameter` made by arithmetic or by a dependent's `_update` pays this scan, so the dependent cascade
  (Test C and X) is more expensive than the survey's 80 µs per dependent at realistic model sizes. The dependent-heavy
  workload below measures it directly.
- `ParameterArray` registers one object for the whole array, so it avoids the cost per element. Constructing one still
  pays one scan unless it supplies its own `unique_name` (see the ruling below).

## Decision gate: copy `descriptor_base.py`?

Rule from the plan: copy only if `easybase_init` >= 25% of `descriptor_array_init_1000`.
Measured: 94.478 / 260.813 = 36% -> the rule says the cost is a bottleneck.

Ruling: do **not** copy `descriptor_base.py`. The cost is the O(N) name scan, which `EasyBase.__init__` skips when a
`unique_name` is passed. `FastDescriptorArray` therefore passes a cheap counter-based `unique_name` itself (3 lines)
instead of duplicating 150 lines of `DescriptorBase` and `EasyBase` plumbing. A test pins that
`generate_unique_name` is never called. Cost if wrong: arrays built without an explicit name get a
non-default-looking `unique_name`; `__copy__` already skips `unique_name`, so serialisation is unaffected.

## `develop` baseline (raw data: `benchmarks/results/develop-5660552.json`)

Recaptured on 2026-11-08 after the `gc.collect()` fix, with nothing else running (`capture_baseline`, lmfit default
minimizer, start values 0.3 away from truth). The first capture (before the fix and overlapped by test runs) is
superseded; it gave e.g. synthetic-10 0.009 s and dependent-10x100 0.170 s.

| workload | repeats | median (s) | spread (s) | n_evaluations | chi2 |
|---|---|---|---|---|---|
| synthetic-10 | 5 | 0.006 | 0.001 | 34 | 1993.13 |
| synthetic-100 | 5 | 0.169 | 0.050 | 304 | 1911.32 |
| synthetic-1000 | 3 | 58.216 | 30.105 | 3004 | 1043.5 |
| dependent-10x100 | 5 | 0.139 | 0.005 | 34 | 1993.13 |
| dependent-100x1000 | 3 | 5.596 | 0.114 | 304 | 1911.32 |
| multi-4 | 5 | 0.010 | 0.003 | 43 | 1993.59 |
| multi-64 | 3 | 3.285 | 0.307 | 583 | 31641.6 |

`synthetic-1000` is unstable: spread 30 s on a 58 s median, so quote it only with a larger repeat count.

Readings (no A/B yet): `dependent-100x1000` takes 5.9 s against 0.22 s for `synthetic-100`, which solves the same
optimisation problem (same `n_evaluations`, 304); the extra time is probably the dependent cascade, but the spreads
are large (0.083 s on 0.170 s; 4.4 s on 5.9 s), so this reading is unconfirmed. `synthetic-1000` costs about 17 ms per
fit evaluation (51.4 s / 3004), which includes lmfit's own overhead; how much is parameter handling and how much is the
model was not profiled (unverified).

## Test A: `ParameterArray` against the spec's criteria

`python -m benchmarks.harness.test_a` (1000 elements, median of 5 runs of 2000 calls):

| operation | measured | criterion (spec §4) | result |
|---|---|---|---|
| `set_values` (1000 elements, clamped) | 5.491 us | <= 10 us | met |
| read `values` | 0.961 us | < 1 us | met, by a thin margin |
| read `mins` | 0.044 us | < 1 us | met |
| read `maxs` | 0.045 us | < 1 us | met |

Against the `develop` micro-benchmarks (same machine, section above): setting 1000 `Parameter` values took
1235.893 us (about 225 times the `set_values` time); reading 1000 values into an array took 283.559 us and reading
1000 mins 280.095 us. These are not the same operation (the legacy numbers build a new array from 1000 objects, the
new ones return a view), but they are what a fit loop pays per evaluation on each path. `read values` is the only
criterion with little margin: `.values` goes through Scipp each call, so the engine in Test B should read it once
before the loop.

`pixi run unit-tests`: 1103 passed, 1 skipped (includes 50 new `_fast` tests). `pytest benchmarks/tests`: 23 passed,
4 timing tests deselected (they pass under `-m benchmark`).

## Race hazard measurements (`python -m benchmarks.harness.races`)

One thread runs `a + b` (m + mm) 3000 times while another reads `b.unit` 20000 times, with the interpreter switch
interval shortened to 1 us to force interleavings. `Parameter.__add__` converts `b` to metres in place and back.

| tree | reads | reads that saw a unit other than `mm` |
|---|---|---|
| this branch | 20000 | 10971 |
| develop worktree | 20000 | 9211 |

The hazard exists on `develop` (the code is identical on this branch at the moment). With the default switch interval
it would be much rarer; this probe shows the race exists, not how often it happens in practice, and says nothing about
other code paths. `ParameterArray` itself: eight threads each owning one array reproduced their serial results
(`test_ownership_per_thread`); sharing one array between threads is not supported and not tested.

## Not measured

Whole-fit time on the fast path (Test A adds no fast path; that is Test B). Windows and macOS. Gaussian-sum workloads
(see the ledger ruling). DFO and bumps.

## Review fix pass (whole-branch review, 2026-11-08)

Fixed with a failing test first: `min`/`max` of `None` or NaN accepted (every `set_values` then wrote NaN); a unit with
a numeric prefix (`'100m'`) scaled the values but not the bounds; `to_dict` aliased the live arrays; the runner left
earlier repeats' objects alive (registry grew 101 -> 202 -> 303 per `synthetic-100` fit), which inflates later repeats
because creation cost is O(live objects) - now `gc.collect()` before each build and `registry_at_start` recorded.
`compare.py` now alternates base/head subprocesses and prints a verdict. The baseline JSON predates the gc fix;
recapture before any A/B. Checked and not a defect: `p` for multi workloads covers all datasets (13 values for multi-4).
Deferred minors are in LEDGER.md.

## Test B: lmfit native fast path (`FastFitter`) against `develop` `Fitter`

Setup: `python -m benchmarks.harness.compare <workload> --base ../easyscience-core-develop --fast`; base runs the
legacy Parameter-reading model, head runs the native model `f(x, p)` through `FastFitter`; interleaved subprocesses.
The equality gate (`p`, `chi2`, `n_evaluations`, rtol 1e-6) passed for all three runs. Unit tests additionally show
equal `n_evaluations`, `chi2` (rel 1e-10) and fitted errors against the legacy `Fitter` on a small problem.

| workload | rounds x repeats | base median (s) | head median (s) | speed-up | verdict |
|---|---|---|---|---|---|
| synthetic-10 | 3 x 5 | 0.0059 | 0.0064 | 0.929x | indistinguishable |
| synthetic-100 | 3 x 5 | 0.1998 | 0.1742 | 1.147x | indistinguishable (spread 0.2 s) |
| synthetic-1000 | 1 x 3 | 52.56 | 48.16 | 1.091x | ranges do not overlap, but only 3 repeats per tree and the ratio is inside the largest A/A ratio seen (1.083x) |

**Reading.** On this machine the fast path gives, at best, a small speed-up (about 1.1x at 1000 parameters, not
distinguishable from noise at 10 and 100). Removing the per-parameter writes does not remove the cost of a fit, because
lmfit itself dominates: a cProfile of one native `synthetic-100` fit (0.41 s under the profiler) attributes 0.17 s to
lmfit's `__residual` (called 307 times, about 0.5 ms each, of which the native model is a minor part) and 0.135 s to
lmfit's uncertainty calculation (`_calculate_uncertainties_correlations`, of which `uncertainties.correlated_values`
is 0.115 s). This is one profile of one workload, so treat the split as indicative. The Test A micro-benchmarks
(setting 1000 values 225x faster) therefore do not translate to whole-fit time with lmfit as the driver.

**Consequences for the programme.** The remaining cost is inside lmfit (residual wrapper, Parameter bookkeeping, error
estimate via the `uncertainties` package). Likely next measurements, none done: (a) the same native model through
`scipy.optimize.least_squares` directly, to see the floor without lmfit; (b) lmfit with `calc_covar=False`, to see what
the error estimate costs; (c) the dependent workload, where the legacy cascade (5.6 s against 0.14 s without
dependents) is a larger target than the plain write path, but needs X or C.

**Limits.** lmfit only; single dataset; native models only (the model must take the flat vector in
`get_free_parameters()` order, which is name-sorted, not declaration order); `MultiFitter`, dependents, bumps and DFO
not covered. Thread test: four `FastFitter`s fitting four separate objects concurrently equal their serial results
(`test_two_fast_fitters_on_separate_objects_equal_serial`); fitting one object from two threads is neither supported nor tested.
After convergence the inherited write-back still sets each `Parameter` separately (one observer cascade per parameter),
not one cascade for all.
