# Results log

All numbers are copied from harness output. Machine: the developer's
laptop (Linux 7.2.8, pixi default env, Python 3.14, scipp 26.9.0).
Anything not listed was not run.

## Harness validation

- Baseline worktree: `../easyscience-core-develop` at
  `5660552a4809a33a0d355c3ae14d942068f6f572` (same commit as this
  branch's start, so A/A and A/B differ only by the `_fast` code added
  later).
- Import isolation:
  `run_in_tree(../easyscience-core-develop, 'synthetic-10', 1)` reported
  `easyscience_file = /home/mark/Projects/easyscience-core-develop/src/easyscience/__init__.py`.
  `PYTHONPATH` beats the editable install.
- A/A noise floor (`synthetic-100`, base = head = this branch, 5
  repeats):
  `base 0.2170s (spread 0.0066) | head 0.2205s (spread 0.0153) | speedup 0.984x`.
  The first single pair is superseded by three interleaved A/A pairs
  (`compare.py`, `synthetic-100`, base = head = this branch, 1 round x 5
  repeats each): speed-ups 0.940x, 1.062x, 1.083x, all verdict
  `indistinguishable`. So on this machine a ratio inside about 0.94-1.08
  is noise at this repeat count; only believe a ratio outside that band
  whose verdict is not `indistinguishable`.

## Micro-benchmarks (µs per call, `python -m benchmarks.harness.micro`, 1000 `Parameter`s alive)

| operation                  | branch   | develop worktree |
| -------------------------- | -------- | ---------------- |
| float_add                  | 0.016    | 0.018            |
| scalar_value_set           | 0.233    | 0.252            |
| parameter_value_set        | 1.344    | 1.401            |
| parameter_add              | 305.152  | 292.253          |
| parameter_mul              | 298.058  | 290.096          |
| set_1000_params            | 1175.859 | 1235.893         |
| read_1000_values           | 275.103  | 283.559          |
| read_1000_mins             | 275.514  | 280.095          |
| easybase_init              | 94.478   | 90.501           |
| descriptor_array_init_1000 | 260.813  | 266.172          |

The branch equals `develop` at this point (no `_fast` code used yet), so
the two columns are an A/A pair; they agree within a few percent,
consistent with the noise floor above.

## Finding: object creation cost grows with the number of live objects

Reproduce with `python -m benchmarks.harness.registry_scaling`. A later
run (a+b: 45 us at +0 live objects, 425 us at +1000, 1546 us at +4000,
4289 us at +16000) shows the same growth; the table below is the first
run.

`GlobalObject.generate_unique_name` (`global_object.py:46`) scans every
name in the registry for each new object that has no explicit
`unique_name`. The registry holds weak references, so only _live_
objects count. Measured in a fresh process (µs per call, median of 5
runs of 300):

| live objects (approx.) | `a + b` | `EasyBase()` | `Parameter(0.0)` |
| ---------------------- | ------- | ------------ | ---------------- |
| 2                      | 45.3    | 2.8          | 24.9             |
| 1002                   | 424.4   | 139.1        | 421.6            |
| 4002                   | 1082.8  | 500.9        | 1547.5           |
| 16002                  | 4309.3  | 1393.5       | 4391.9           |

Consequences for the programme:

- The survey's earlier figure for `a + b` (about 55 µs) was measured
  with almost no other objects alive. In a model with 1000 parameters
  the same operation costs about 300-420 µs.
- Every temporary `Parameter` made by arithmetic or by a dependent's
  `_update` pays this scan, so the dependent cascade (Test C and X) is
  more expensive than the survey's 80 µs per dependent at realistic
  model sizes. The dependent-heavy workload below measures it directly.
- `ParameterArray` registers one object for the whole array, so it
  avoids the cost per element. Constructing one still pays one scan
  unless it supplies its own `unique_name` (see the ruling below).

## Decision gate: copy `descriptor_base.py`?

Rule from the plan: copy only if `easybase_init` >= 25% of
`descriptor_array_init_1000`. Measured: 94.478 / 260.813 = 36% -> the
rule says the cost is a bottleneck.

Ruling: do **not** copy `descriptor_base.py`. The cost is the O(N) name
scan, which `EasyBase.__init__` skips when a `unique_name` is passed.
`FastDescriptorArray` therefore passes a cheap counter-based
`unique_name` itself (3 lines) instead of duplicating 150 lines of
`DescriptorBase` and `EasyBase` plumbing. A test pins that
`generate_unique_name` is never called. Cost if wrong: arrays built
without an explicit name get a non-default-looking `unique_name`;
`__copy__` already skips `unique_name`, so serialisation is unaffected.

## `develop` baseline (raw data: `benchmarks/results/develop-5660552.json`)

Recaptured on 2026-11-08 after the `gc.collect()` fix, with nothing else
running (`capture_baseline`, lmfit default minimizer, start values 0.3
away from truth). The first capture (before the fix and overlapped by
test runs) is superseded; it gave e.g. synthetic-10 0.009 s and
dependent-10x100 0.170 s.

| workload           | repeats | median (s) | spread (s) | n_evaluations | chi2    |
| ------------------ | ------- | ---------- | ---------- | ------------- | ------- |
| synthetic-10       | 5       | 0.006      | 0.001      | 34            | 1993.13 |
| synthetic-100      | 5       | 0.169      | 0.050      | 304           | 1911.32 |
| synthetic-1000     | 3       | 58.216     | 30.105     | 3004          | 1043.5  |
| dependent-10x100   | 5       | 0.139      | 0.005      | 34            | 1993.13 |
| dependent-100x1000 | 3       | 5.596      | 0.114      | 304           | 1911.32 |
| multi-4            | 5       | 0.010      | 0.003      | 43            | 1993.59 |
| multi-64           | 3       | 3.285      | 0.307      | 583           | 31641.6 |

`synthetic-1000` is unstable: spread 30 s on a 58 s median, so quote it
only with a larger repeat count.

Readings (no A/B yet): `dependent-100x1000` takes 5.9 s against 0.22 s
for `synthetic-100`, which solves the same optimisation problem (same
`n_evaluations`, 304); the extra time is probably the dependent cascade,
but the spreads are large (0.083 s on 0.170 s; 4.4 s on 5.9 s), so this
reading is unconfirmed. `synthetic-1000` costs about 17 ms per fit
evaluation (51.4 s / 3004), which includes lmfit's own overhead; how
much is parameter handling and how much is the model was not profiled
(unverified).

## Test A: `ParameterArray` against the spec's criteria

`python -m benchmarks.harness.test_a` (1000 elements, median of 5 runs
of 2000 calls):

| operation                             | measured | criterion (spec §4) | result                |
| ------------------------------------- | -------- | ------------------- | --------------------- |
| `set_values` (1000 elements, clamped) | 5.491 us | <= 10 us            | met                   |
| read `values`                         | 0.961 us | < 1 us              | met, by a thin margin |
| read `mins`                           | 0.044 us | < 1 us              | met                   |
| read `maxs`                           | 0.045 us | < 1 us              | met                   |

Against the `develop` micro-benchmarks (same machine, section above):
setting 1000 `Parameter` values took 1235.893 us (about 225 times the
`set_values` time); reading 1000 values into an array took 283.559 us
and reading 1000 mins 280.095 us. These are not the same operation (the
legacy numbers build a new array from 1000 objects, the new ones return
a view), but they are what a fit loop pays per evaluation on each path.
`read values` is the only criterion with little margin: `.values` goes
through Scipp each call, so the engine in Test B should read it once
before the loop.

`pixi run unit-tests`: 1103 passed, 1 skipped (includes 50 new `_fast`
tests). `pytest benchmarks/tests`: 23 passed, 4 timing tests deselected
(they pass under `-m benchmark`).

## Race hazard measurements (`python -m benchmarks.harness.races`)

One thread runs `a + b` (m + mm) 3000 times while another reads `b.unit`
20000 times, with the interpreter switch interval shortened to 1 us to
force interleavings. `Parameter.__add__` converts `b` to metres in place
and back.

| tree             | reads | reads that saw a unit other than `mm` |
| ---------------- | ----- | ------------------------------------- |
| this branch      | 20000 | 10971                                 |
| develop worktree | 20000 | 9211                                  |

The hazard exists on `develop` (the code is identical on this branch at
the moment). With the default switch interval it would be much rarer;
this probe shows the race exists, not how often it happens in practice,
and says nothing about other code paths. `ParameterArray` itself: eight
threads each owning one array reproduced their serial results
(`test_ownership_per_thread`); sharing one array between threads is not
supported and not tested.

## Not measured

Whole-fit time on the fast path (Test A adds no fast path; that is Test
B). Windows and macOS. Gaussian-sum workloads (see the ledger ruling).
DFO and bumps.

## Review fix pass (whole-branch review, 2026-11-08)

Fixed with a failing test first: `min`/`max` of `None` or NaN accepted
(every `set_values` then wrote NaN); a unit with a numeric prefix
(`'100m'`) scaled the values but not the bounds; `to_dict` aliased the
live arrays; the runner left earlier repeats' objects alive (registry
grew 101 -> 202 -> 303 per `synthetic-100` fit), which inflates later
repeats because creation cost is O(live objects) - now `gc.collect()`
before each build and `registry_at_start` recorded. `compare.py` now
alternates base/head subprocesses and prints a verdict. The baseline
JSON predates the gc fix; recapture before any A/B. Checked and not a
defect: `p` for multi workloads covers all datasets (13 values for
multi-4). Deferred minors are in LEDGER.md.

## Test B: lmfit native fast path (`FastFitter`) against `develop` `Fitter`

Setup:
`python -m benchmarks.harness.compare <workload> --base ../easyscience-core-develop --fast`;
base runs the legacy Parameter-reading model, head runs the native model
`f(x, p)` through `FastFitter`; interleaved subprocesses. The equality
gate (`p`, `chi2`, `n_evaluations`, rtol 1e-6) passed for all three
runs. Unit tests additionally show equal `n_evaluations`, `chi2` (rel
1e-10) and fitted errors against the legacy `Fitter` on a small problem.

| workload       | rounds x repeats | base median (s) | head median (s) | speed-up | verdict                                                                                                        |
| -------------- | ---------------- | --------------- | --------------- | -------- | -------------------------------------------------------------------------------------------------------------- |
| synthetic-10   | 3 x 5            | 0.0059          | 0.0064          | 0.929x   | indistinguishable                                                                                              |
| synthetic-100  | 3 x 5            | 0.1998          | 0.1742          | 1.147x   | indistinguishable (spread 0.2 s)                                                                               |
| synthetic-1000 | 1 x 3            | 52.56           | 48.16           | 1.091x   | ranges do not overlap, but only 3 repeats per tree and the ratio is inside the largest A/A ratio seen (1.083x) |

**Reading.** On this machine the fast path gives, at best, a small
speed-up (about 1.1x at 1000 parameters, not distinguishable from noise
at 10 and 100). Removing the per-parameter writes does not remove the
cost of a fit, because lmfit itself dominates: a cProfile of one native
`synthetic-100` fit (0.41 s under the profiler) attributes 0.17 s to
lmfit's `__residual` (called 307 times, about 0.5 ms each, of which the
native model is a minor part) and 0.135 s to lmfit's uncertainty
calculation (`_calculate_uncertainties_correlations`, of which
`uncertainties.correlated_values` is 0.115 s). This is one profile of
one workload, so treat the split as indicative. The Test A
micro-benchmarks (setting 1000 values 225x faster) therefore do not
translate to whole-fit time with lmfit as the driver.

**Consequences for the programme.** The remaining cost is inside lmfit
(residual wrapper, Parameter bookkeeping, error estimate via the
`uncertainties` package). Likely next measurements, none done: (a) the
same native model through `scipy.optimize.least_squares` directly, to
see the floor without lmfit; (b) lmfit with `calc_covar=False`, to see
what the error estimate costs; (c) the dependent workload, where the
legacy cascade (5.6 s against 0.14 s without dependents) is a larger
target than the plain write path, but needs X or C.

**Limits.** lmfit only; single dataset; native models only (the model
must take the flat vector in `get_free_parameters()` order, which is
name-sorted, not declaration order); `MultiFitter`, dependents, bumps
and DFO not covered. Thread test: four `FastFitter`s fitting four
separate objects concurrently equal their serial results
(`test_two_fast_fitters_on_separate_objects_equal_serial`); fitting one
object from two threads is neither supported nor tested. After
convergence the inherited write-back still sets each `Parameter`
separately (one observer cascade per parameter), not one cascade for
all.

## Test B, continued: notebook workloads and multi-dataset (`FastMultiFitter`)

Workloads adapted from the DMSC school notebooks
(`5-analysis/1-easyscience_fitting`, `3b-analysis-qens`): `quadratic` (3
free parameters, 25 points), `gaussian` (3, nonlinear, 40 points),
`qens-N` (N Q-values fitted simultaneously; shared D, tau, delta
fraction + one scale per Q; the Lorentzian width per Q is an
asteval-dependent Parameter `hbar*D*Q**2/(1 + D*Q**2*tau)` on the legacy
path, computed vectorised inside the native model on the fast path).
`compare.py --fast`, 3 rounds x 5 repeats, interleaved; equality gate
(`p` by parameter, `chi2`, `n_evaluations`) passed for all.

| workload  | base median (s) | head median (s) | speed-up | verdict           |
| --------- | --------------- | --------------- | -------- | ----------------- |
| quadratic | 0.0023          | 0.0027          | 0.84x    | indistinguishable |
| gaussian  | 0.0031          | 0.0039          | 0.80x    | indistinguishable |
| multi-4   | 0.0090          | 0.0081          | 1.12x    | indistinguishable |
| multi-64  | 2.863           | 2.673           | 1.07x    | indistinguishable |
| qens-10   | 0.1846          | 0.0490          | 3.76x    | head faster       |
| qens-40   | 1.4443          | 0.4600          | 3.14x    | head faster       |

**Reading.** Only the dependent-heavy QENS cases speed up (3-4x, ranges
do not overlap, far outside the A/A band of 0.94-1.08). That gain comes
from computing the dependent widths inside the native model (one numpy
expression) instead of cascading through asteval on every write; the
engine change alone (multi-4, multi-64, small problems) is inside the
noise, and the sub-4 ms fits (quadratic, gaussian) are dominated by
fixed costs of building the engine. A native model that computes
dependents itself is an API change for the user, not a transparent
speed-up; Test C (SymPy) is the transparent route.

## How much of a fit is lmfit? (`python -m benchmarks.harness.lmfit_overhead <workload>`)

Same native model and start values, single dataset. Medians over 5 fits
(3 for 1000). Evaluations: lmfit counts every function call including
finite-difference Jacobian calls; scipy's `nfev` counts iterations only,
so the columns are not comparable; `chi2` agrees in all rows.

| driver                                                     | synthetic-100 (s) | synthetic-1000 (s) | chi2 (100 / 1000) |
| ---------------------------------------------------------- | ----------------- | ------------------ | ----------------- |
| FastFitter, lmfit default                                  | 0.1562            | 35.46              | 1911.32 / 1043.5  |
| FastFitter, `calc_covar=False`                             | 0.1621            | 34.69              | same              |
| lmfit with its uncertainty step stubbed (measurement only) | 0.1470            | not run            | 1911.32           |
| `scipy.optimize.least_squares(method='lm')`                | 0.0367            | 4.33               | same              |
| `scipy.optimize.least_squares(method='trf', bounds)`       | 0.0963            | 4.77               | same              |

Findings:

1. `calc_covar=False` is a no-op for `leastsq` in the installed lmfit:
   the covariance still exists (`engine_result.covar is not None`,
   `errorbars True`). It only gates the numdifftools Hessian path.
2. lmfit's uncertainty step
   (`Minimizer._calculate_uncertainties_correlations`, `uncertainties`
   package) costs about 6% of a 100-parameter fit (0.156 -> 0.147 s).
   Not the main cost.
3. Calling scipy directly with the same MINPACK routine is 4.3x faster
   at 100 parameters and 8.2x at 1000 for the same `chi2`. So most of
   the fit time (roughly 75-85%) is lmfit's per-evaluation machinery
   (Parameter bookkeeping, the residual wrapper), not parameter writes
   and not the model. This is the largest lever measured so far.
4. Caveats: the scipy rows give no parameter errors; lmfit's stderr
   would have to be reproduced from the Jacobian (scaled `inv(J^T J)`)
   and checked against lmfit before the two can be called equivalent.
   The 1000-parameter lmfit fit took 35 s here but 48 s in the earlier
   A/B; the machine state differs between runs, so compare within a
   table only.

## Test X: legacy adapter (`LegacyFastFitter`), models that read `Parameter.value`

`compare.py --legacy-fast`, 3 rounds x 5 repeats (1 x 3 for
synthetic-1000), interleaved. Equality gate (values by parameter,
`chi2`, `n_evaluations`) passed for all. **Caveat:** I ran the unit
tests while this job was running (about 10 s of CPU in total), so treat
the timings as slightly disturbed; all rows but one are
indistinguishable anyway.

| workload         | fast path used            | base (s) | head (s) | speed-up | verdict                                             |
| ---------------- | ------------------------- | -------- | -------- | -------- | --------------------------------------------------- |
| synthetic-100    | yes                       | 0.1615   | 0.1553   | 1.04x    | indistinguishable                                   |
| quadratic        | yes                       | 0.0022   | 0.0028   | 0.81x    | indistinguishable                                   |
| multi-64         | yes                       | 2.7467   | 2.7706   | 0.99x    | indistinguishable                                   |
| dependent-10x100 | no (fallback, dependents) | 0.1311   | 0.1287   | 1.02x    | indistinguishable                                   |
| qens-10          | no (fallback, dependents) | 0.1763   | 0.1774   | 0.99x    | indistinguishable                                   |
| synthetic-1000   | yes                       | 41.26    | 37.87    | 1.09x    | head faster (3 repeats, inside the A/A ratio range) |

**Reading.** The adapter is correct (same results, correct fallback
decisions) but gives no measurable speed-up: the setter bypass saves
about 1 us per write, a small part of an lmfit evaluation (about 0.5 ms
at 100 parameters). Fallback rows are A/A by construction (the stock
engine runs) and confirm the noise level: 0.99x-1.02x. The bypass is
safe (only used when nothing observes the parameter, values pre-clamped)
but, as measured, not shown to be faster; keep it only if the developer
values the 1.09x at 1000 parameters. The larger win for dependents is
Test B's native vectorisation (3-4x on qens) or Test C.

## Scipy-direct engine (`ScipyFitter`, `ScipyMultiFitter`): see the table appended after its A/B run.

## Scipy-direct engine (`ScipyFitter`, `ScipyMultiFitter`) against `develop`

`compare.py --scipy`, 3 rounds x 5 repeats (1 x 3 for synthetic-1000),
interleaved, native models. **Gate is looser than for the other modes**
(fitted values rtol 1e-4, evaluation counts not compared, because a
different optimizer counts differently); all rows passed it. Errors
(`stderr`) agree with the lmfit fast path to rtol 1e-3 on the unit-test
problem (`test_equals_fast_lmfit_values_chi2_and_errors`); not compared
on the workloads. This table supersedes a first run (synthetic-100
0.64x, multi-64 0.78x) taken before two fixes found by profiling:
`least_squares` returns the Jacobian Fortran-ordered and `J.T @ J` on it
took 39 ms instead of 0.3 ms (the error step cost more than the fit),
and bounded problems now try `lm` first (`trf` only if the solution
leaves the bounds).

| workload             | base (s) | head (s) | speed-up | verdict                                |
| -------------------- | -------- | -------- | -------- | -------------------------------------- |
| synthetic-100        | 0.1613   | 0.0628   | 2.57x    | head faster                            |
| synthetic-1000       | 38.38    | 3.642    | 10.54x   | head faster (3 repeats, tight spreads) |
| quadratic            | 0.0022   | 0.0015   | 1.48x    | indistinguishable                      |
| gaussian             | 0.0031   | 0.0023   | 1.35x    | indistinguishable                      |
| multi-4              | 0.0091   | 0.0042   | 2.15x    | head faster                            |
| multi-64             | 2.778    | 2.238    | 1.24x    | head faster (spread 1.0 s on base)     |
| qens-10 (dependents) | 0.1775   | 0.0521   | 3.41x    | head faster                            |
| qens-40 (dependents) | 1.442    | 0.5154   | 2.80x    | head faster                            |

**Reading.** Driving scipy directly is the largest measured speed-up so
far, growing with the parameter count (2.6x at 100, 10.5x at 1000).
`multi-64` gains least; not investigated (candidate: the concatenation
in `FastMultiFitter`'s wrapper, or its 1 s spread). Limits: native
models only; bounded multi-minimum problems may end in a different local
minimum than lmfit (the gate checks the workloads, not the general
case); no progress callback; errors at a bound unvalidated. Compare with
`RESULTS.md` "How much of a fit is lmfit?": the standalone numbers
predicted 4x and 8x for the plain call.

## Independent per-Q fits: `scipp.curve_fit`, `unsafe_numpy_f` and `workers` (`benchmarks/harness/scipp_curve_fit.py`)

Question from the developer: do `unsafe_numpy_f=True` and `workers>1`
help? Neither had been tested before. Setup: N independent fits (one per
Q), 3 free parameters each (scale, delta fraction, Lorentzian width),
160 points each, identical math written with Scipp operations and with
NumPy, unbounded parameters (all drivers run MINPACK `lm`); every
driver's fitted values agree with the first driver to rtol 1e-3 (the
script raises otherwise). Median of 3 runs. The two loop rows include
creating the `Parameter`s, a `ModelBase` subclass and a fitter per Q,
which is what a user of the loop would pay.

| driver                                                | 40 fits (s) | 400 fits (s) |
| ----------------------------------------------------- | ----------- | ------------ |
| stock `Fitter` (lmfit), loop                          | 0.1271      | 1.2885       |
| `ScipyFitter`, loop                                   | 0.1197      | 1.2568       |
| `scipp.curve_fit`, default (Scipp-operation model)    | 0.2654      | 2.6001       |
| `scipp.curve_fit`, `unsafe_numpy_f=True`              | 0.0571      | 0.7350       |
| `scipp.curve_fit`, `unsafe_numpy_f=True`, `workers=4` | 1.2977      | 1.5412       |

**Reading.**

- `unsafe_numpy_f=True` is 4.6x faster than the default at 40 fits and
  3.5x at 400, and 2.2x / 1.75x faster than the stock `Fitter` loop. For
  many small independent fits this is the cheapest lever found, as
  Scipp's documentation says. It drops Scipp's unit checking inside `f`
  (NumPy arrays in and out), so it is a trade of safety for speed.
- `workers=4` is slower here: about 1.2 s fixed cost (process start-up)
  at 40 fits and still 2.1x slower than `workers=1` at 400 fits of about
  2 ms each. Parallel workers only pay off when each curve costs much
  more than the start-up cost; the crossover was not located (not
  measured for larger or slower fits). `workers` does not parallelise a
  single fit and `scipy.optimize.least_squares` has no such option.
- `ScipyFitter` in a loop is only 6% faster than the stock loop: for
  tiny fits the cost is per-fit object construction (Parameters, model
  class, fitter), not the optimizer. The `unsafe_numpy_f` path avoids
  all of that by working on arrays.
- Scope: independent fits only. `scipp.curve_fit` cannot share
  parameters between curves, so it does not replace `MultiFitter`.

## `ParameterArray` re-test with Scipp functions (developer note)

`sc.elemwise_func`, `variances`, `stddevs`, `collapse`, `add`, `divide`,
`multiply`, `subtract` (not "substract"), `pow`, `negative`,
`transpose`, `isclose` all exist in the installed Scipp 26.9.0. New
tests (`test_parameter_array.py`, last six) show, on
`ParameterArray.full_value`: units and variances propagate (add
0.1+0.2=0.3, `pow(x, 2)` variance `(2x)^2 var`, multiply gives `m^2`);
the same-operand rule holds (`x - x` has variance 0, `x * x` has
variance `4 x^2 var`), as for scalar `Parameter`s; these functions
return new variables and leave the array unchanged. **Hazard recorded in
a test and the class docstring:** `full_value` is the live Scipp
variable, so `fv += ...` changes the array past its bounds, like writing
through `values`. Not tested: `elemwise_func`, `collapse`, `transpose`
(1-D array), bounds propagation through these functions (bounds are not
tracked by Scipp; interval arithmetic on `mins`/`maxs` would be separate
code).

## Test C: compiled dependency expressions (SymPy / gated AST) against asteval

Gate and compilers: `src/easyscience/_fast/sympy_dependency.py`, 183
tests incl. injection corpus, hostile symbol names, custom functions,
conditionals. Integration: `LegacyFastFitter` (`legacy_adapter._plan`).

**Cost of one dependent recomputation**
(`benchmarks/harness/dependency_micro.py` and a float-only asteval
probe; expression `hbar*D*Q**2/(1+D*Q**2*tau)`, median of 5):

| route                                                                         | per call                        |
| ----------------------------------------------------------------------------- | ------------------------------- |
| stock: write a free `Parameter` with one asteval dependent (setter + cascade) | 416 us (609 us in a second run) |
| asteval on plain floats, string (parsed every call)                           | 37.6 us                         |
| asteval on plain floats, pre-parsed tree                                      | 9.3 us                          |
| gated AST compile, floats                                                     | 0.17-0.24 us                    |
| SymPy `lambdify`, floats                                                      | 0.18 us                         |

Reading: keeping `Parameter`s out of the loop removes ~90% of the cost;
asteval itself on floats is not slow (9-38 us) but is still 40-150x
slower than a compiled function. SymPy gives no speed-up over compiling
the gated tree for values.

**A/B against develop** (`--legacy-fast`, 3 rounds x 5 repeats, equality
gate: p, chi2, n_evaluations), before the generalisation below; rerun
after it in `abc2.log` (see next table if present):

| workload           | base (s) | head (s) | speed-up | verdict     |
| ------------------ | -------- | -------- | -------- | ----------- |
| dependent-10x100   | 0.1327   | 0.0374   | 3.55x    | head faster |
| dependent-100x1000 | 5.0017   | 1.2790   | 3.91x    | head faster |
| qens-10            | 0.1805   | 0.0557   | 3.24x    | head faster |
| qens-40            | 1.4842   | 0.5373   | 2.76x    | head faster |

Supersedes the Test X rows for these workloads, which were fallbacks to
the stock engine at that time.

**Derivatives / variance** (`compile_variance`): see `PLAN-test-c.md`
item 7: exact first-order variance 2.59e-6 against stock 2.38e-5 for the
QENS width expression (stock ignores that `D` and `Q**2` appear twice);
300 ms compile once, 1.8 us per call. A unit test shows the same effect
on `a*b + a` (exact 4.0, stock 2.5).

**A/B rerun after the plan generalisation** (chains, conditionals,
shared units, plan-time verification; same settings, same gate, all four
passed it). Timings are within run-to-run variation of the first table;
the plan-time check adds no visible cost.

| workload           | base (s) | head (s) | speed-up | before | verdict     |
| ------------------ | -------- | -------- | -------- | ------ | ----------- |
| dependent-10x100   | 0.1505   | 0.0427   | 3.53x    | 3.55x  | head faster |
| dependent-100x1000 | 4.9917   | 1.3129   | 3.80x    | 3.91x  | head faster |
| qens-10            | 0.1790   | 0.0538   | 3.33x    | 3.24x  | head faster |
| qens-40            | 1.4369   | 0.5410   | 2.66x    | 2.76x  | head faster |

## Legacy models through scipy (`LegacyScipyFitter`)

Legacy `f(x)` models (reading `Parameter`s) fitted by
`scipy.optimize.least_squares`, with direct scalar writes and compiled
dependents. `--legacy-scipy`, 3 rounds x 5 repeats, looser scipy gate
(values and chi2 rtol 1e-4, evaluations not compared); all rows passed
it. Suite after the change: 342 passed, 4 skipped.

| workload         | base (s) | head (s) | speed-up | legacy-fast (earlier) | scipy native (earlier) | verdict           |
| ---------------- | -------- | -------- | -------- | --------------------- | ---------------------- | ----------------- |
| synthetic-100    | 0.1642   | 0.0958   | 1.71x    | 1.04x                 | 2.57x                  | head faster       |
| dependent-10x100 | 0.1296   | 0.0354   | 3.66x    | 3.53x                 | -                      | head faster       |
| qens-10          | 0.1822   | 0.0633   | 2.88x    | 3.33x                 | 3.41x                  | head faster       |
| qens-40          | 1.4373   | 0.6151   | 2.34x    | 2.66x                 | 2.80x                  | head faster       |
| multi-4          | 0.0107   | 0.0059   | 1.80x    | -                     | 2.15x                  | head faster       |
| quadratic        | 0.0023   | 0.0016   | 1.40x    | -                     | 1.48x                  | indistinguishable |

**Reading.** Legacy models gain from the scipy driver (synthetic-100:
1.04x -> 1.71x) but stay below the native scipy numbers (2.57x), because
the legacy model still reads `Parameter.value` through scipp scalars on
every evaluation. On the dependent-heavy QENS workloads the combination
is slightly slower than legacy-fast alone (2.88x vs 3.33x at qens-10,
2.34x vs 2.66x at qens-40); with one run per row this is a difference of
10-14%, larger than the A/A band, but the cause was not investigated
(candidates: the extra `tolist` copy per evaluation, or
finite-difference Jacobian evaluations costing more than lmfit's at this
size). Not a clear gain over `LegacyFastFitter` there; use it where the
parameter count is large and dependents are few.

## Test E: constant-time unique names (details in `PLAN-test-e.md`)

`Parameter(0.0)` at 16000 live objects: 4472 -> 22 us; `a + b`: 4454 ->
36 us; flat beyond 1000 live objects; names identical to `develop` in
the tested sequences. Fit timings: only qens-10 separates (1.29x), the
others are indistinguishable within a noisy run. No `FastParameter`
class is justified by the profile; the fix is one function in
`global_object/`.

## Test D: compiled model functions (summary; tables in `PLAN-test-d.md`; the earlier same-day summary is superseded)

Rerun on wall power, `performance` profile, process pinned to N CPUs,
thread use measured (`cpu_per_wall`). One run per cell.

- Step-0 gate (Amdahl cap): QENS 1.5x-2.2x passes; small models 1.0x and
  `synthetic-100` 1.1x-1.2x do not.
- One thread: compiled code about 1.0x NumPy (>= 2x in one cell only, K
  = 1, N = 10^5); fast-math not faster than exact; Scipp slower than
  NumPy on one thread. Criterion 1 not met. (The earlier "one-thread"
  Scipp numbers were multithreaded.)
- Threads: 4.7x-6.3x scaling on 6-12 threads at large cells (6 cores),
  4x-13x over one-thread NumPy; Scipp's own pool scales poorly.
- Whole fits: exact threaded 2.4x-3.6x, equal results; fast-math forms
  fail the equality gate at 99 parameters; serial compiled about 1.0x.
- Not run: two fit cells (stopped by the developer); the lmfit leg is
  partial. Recommendation: opt-in threaded exact kernels for large
  models only; no single-thread kernels, no fast-math.

## Tests F and G: iminuit and BUMPS (summary; tables in `PLAN-test-fg.md`)

One CPU pinned, AC power, three repeats. All engines equal to stock
lmfit (chi2 1e-4, values 1e-3).

- iminuit never beats the scipy engine (0.08x-1.0x of it); analytic
  gradients do not help (0.28x at 100 parameters, 0.12x at 1000): the
  cost is MIGRAD's quasi-Newton iterations, not model evaluations.
- BUMPS fits with the native-vector function: identical results and
  evaluation counts, speed-up within noise (1.1x-1.24x at 100-1000
  parameters). BUMPS `lm` is 3x-5x slower than the scipy engine because
  of its Python QR step.
- DREAM: 1.35x on a 10-parameter model, none on 3-parameter models;
  engine-level only (public `Sampler` unchanged).

- Test H (2026-11-08): sampling backends vs DREAM; no backend meets the
  half-time criterion on any workload (dynesty ~12x slower at 10
  parameters, pymc DEMetropolisZ ~1.8x slower). See
  benchmarks/PLAN-test-h.md.

## QENS core re-run, 2026-11-09 (quick local proof of concept, one machine, not a benchmark)

Scope as ruled by the developer: QENS workloads only, one CPU (external
`taskset -c 0`), wall power, `performance` profile and governor. Base is
`develop` (5660552); head is this branch (5aca046 for the comparison
code). Raw data: `benchmarks/results/full-rerun-2026-11-09/`. Every row
passed the equality gate (same `chi2`, same parameters within tolerance)
or the step would have failed. 15 timed fits per side, interleaved.
Treat the ratios as indications for the ADR discussion, not as published
timings.

Speed-up = base median / head median. "Verdict" is the harness's range
test (`head faster` = the two timing ranges do not overlap).

| head variant                               | workload    | base (s) | head (s) | speed-up | evaluations base / head | verdict                                                 |
| ------------------------------------------ | ----------- | -------- | -------- | -------- | ----------------------- | ------------------------------------------------------- |
| B: native model, fast fitter (lmfit)       | qens-10     | 0.176    | 0.047    | 3.78     | 57 / 57                 | head faster                                             |
| B                                          | qens-40     | 1.481    | 0.468    | 3.17     | 221 / 221               | head faster                                             |
| B                                          | qens-qtb-40 | 4.667    | 1.287    | 3.63     | 740 / 740               | head faster                                             |
| B-scipy: native model, scipy least squares | qens-10     | 0.175    | 0.050    | 3.50     | 57 / 6                  | head faster                                             |
| B-scipy                                    | qens-40     | 1.436    | 0.537    | 2.68     | 221 / 6                 | head faster                                             |
| B-scipy                                    | qens-qtb-40 | 4.605    | 2.505    | 1.84     | 740 / 18                | head faster                                             |
| X: legacy models, fast adapter (lmfit)     | qens-10     | 0.177    | 0.062    | 2.86     | 57 / 57                 | indistinguishable (one slow head repeat, spread 0.23 s) |
| X                                          | qens-40     | 1.445    | 0.562    | 2.57     | 221 / 221               | head faster                                             |
| X                                          | qens-qtb-40 | 4.682    | 1.561    | 3.00     | 740 / 740               | head faster                                             |
| X-scipy: legacy models, scipy              | qens-10     | 0.178    | 0.066    | 2.69     | 57 / 6                  | indistinguishable (spread 0.21 s)                       |
| X-scipy                                    | qens-40     | 1.429    | 0.642    | 2.23     | 221 / 6                 | head faster                                             |
| X-scipy                                    | qens-qtb-40 | 4.871    | 3.201    | 1.52     | 740 / 18                | head faster                                             |
| J: stock fit with fast `Parameter` patch   | qens-10     | 0.176    | 0.151    | 1.17     | 57 / 57                 | head faster                                             |
| J                                          | qens-40     | 1.444    | 1.341    | 1.08     | 221 / 221               | head faster                                             |
| J                                          | qens-qtb-40 | 4.603    | 4.265    | 1.08     | 740 / 740               | indistinguishable                                       |

The evaluation counts of the scipy rows are not comparable with lmfit's
(scipy counts iterations only, lmfit counts every call including
finite-difference Jacobian calls).

Readings:

1. **Dropping the per-evaluation machinery gives 3-4x on all three QENS
   workloads** (B, lmfit kept: 3.78x, 3.17x, 3.63x), for the same `chi2`
   and the same number of evaluations. The new Q x T x B workload
   (`qens-qtb-40`, 45 free parameters, diamond-shaped dependents)
   behaves like the others.
2. **Legacy models gain 2.6-3.0x without changing the model code** (X),
   which is the case an existing user hits.
3. **Replacing lmfit by scipy did not help on QENS here**: B-scipy is
   slower than B on all three (0.050 vs 0.047, 0.537 vs 0.468, 2.505 vs
   1.287 s), most on `qens-qtb-40`. Why was not investigated (the cause
   is unknown; ruling: investigate after the re-run). The earlier
   synthetic result (scipy 4-8x faster than lmfit) does not carry over
   to these workloads.
4. **Test J (fast `Parameter`) is small on fits**: 1.17x, 1.08x, 1.08x.
   Micro-benchmark (`j-parameter-micro.jsonl`): `add_same_unit` 1.45x,
   `mul_number` 1.39x, `mul_mixed_units` 1.39x, `divide` 1.40x,
   `add_converting` 1.26x, `unit_read` 4.5x, `copy` 1.02x, `create`
   1.02x. Against the bar in `PLAN-test-j.md`: the micro part passes (>=
   1.3x on `add_same_unit` and `mul_number`). The fit part (>= 1.1x on
   qens-10 and qens-40, beyond noise) is met on qens-10 (1.17x) and
   missed on qens-40 (1.08x); the two dependent-* workloads named in the
   bar were not run (out of scope). So J is only partly evaluated; its
   other value is closing audit finding B1 (units restored on a failed
   operator), which is independent of speed.
5. **Test C (lmfit overhead) on QENS** (`c-lmfit-overhead-qens-*.log`,
   medians of 5, equal `chi2` in all drivers):

| driver                             | qens-10 (s) | qens-40 (s) |
| ---------------------------------- | ----------- | ----------- |
| lmfit, covariance on               | 0.056       | 0.545       |
| lmfit, `calc_covar=False`          | 0.054       | 0.639       |
| lmfit, uncertainty step stubbed    | 0.065       | 0.748       |
| scipy `least_squares` lm           | 0.029       | 0.419       |
| scipy `least_squares` trf, bounded | 0.037       | 0.839       |

On `qens-10` scipy `lm` is 1.9x faster than lmfit; on `qens-40` only
1.3x, and bounded `trf` is slower than lmfit. The lmfit rows on
`qens-40` are not ordered as expected (stubbing a step should not cost
time), which points at run-to-run noise of +/- 0.1-0.2 s; no claim is
made from differences inside that. These numbers do not include the
post-fit exact variance of the adapter (not isolated in this run;
unverified).

Not run in this pass (deferred by the developer): G2 (DREAM on QENS), D,
E, H, I, FG and all generic workloads. Their earlier results above stay
as recorded. Test A micro steps ran (`a-*.log`) and finished without
failure; their numbers were not re-read for this section.

Fixed along the way: the first attempt used in-process pinning, which
left 22 of 23 threads of the `--threads 1` comparisons on all 12 CPUs
(checked in `/proc`); those results were discarded and the steps re-run
under an external `taskset`. The Test C harness crashed on
multi-spectrum workloads and now handles them.

## B + E and the batched model (2026-11-09, quick local check, one CPU, 15 fits per side; equality gate passed)

Native model with fast names (`--fast --fast-names`) against `develop`:
`qens-10` 0.185 -> 0.045 s (4.12x), `qens-40` 1.498 -> 0.417 s (3.59x),
`qens-qtb-40` 4.923 -> 1.322 s (3.72x), all "head faster". B alone gave
3.78x / 3.17x / 3.63x, so fast names add about 9% / 13% / 2% (one run
each; the `qens-qtb-40` difference is inside the noise). A profile of
one `qens-40` fit had suggested up to 30% of the fast-path time went to
name generation; profiling inflates call-heavy code, and the measured
gain is much smaller.

Batched model (`benchmarks/harness/batched_model.py`): one 2-D call for
all spectra against the per-spectrum loop, equal to rtol 1e-12:
`qens-10` 0.290 -> 0.178 ms per call (1.63x), `qens-40` 1.216 -> 0.691
ms (1.76x). The model call is about 40% Python/NumPy dispatch overhead
on these small spectra (160 points).

## Test K: grouped finite-difference Jacobian on QENS (2026-11-09, quick local run, one CPU, equality gate passed; plan: `PLAN-test-k.md`)

`compare.py --sparse-jacobian`: native model through the scipy engine,
the Jacobian built by perturbing all parameters that no spectrum shares
in one model call (4 calls per Jacobian on `qens-10` and `qens-40`
instead of 14 and 44; the `trf` fallback uses it too, with bounds-aware
steps). The declared parameter-to-spectrum pattern is checked at every
fit start, at two points (a wrong pattern raises instead of giving a
wrong fit; about 14 extra model calls, included in the times below). Raw
files: `results/test-k/`. chi2 equal to `develop` to 6 digits on all
three.

| workload                  | develop (s) | K (s) | K vs develop | recorded B (lmfit) (s) | recorded B-scipy (s) | K vs B-scipy | K vs B |
| ------------------------- | ----------- | ----- | ------------ | ---------------------- | -------------------- | ------------ | ------ |
| qens-10                   | 0.178       | 0.041 | 4.35x        | 0.047                  | 0.050                | 1.22x        | 1.14x  |
| qens-40                   | 1.420       | 0.229 | 6.21x        | 0.468                  | 0.537                | 2.34x        | 2.04x  |
| qens-qtb-40 (stress case) | 4.562       | 0.749 | 6.09x        | 1.287                  | 2.505                | 3.35x        | 1.72x  |

Pass bar (written before any number): >= 1.3x over the recorded
`B-scipy` on `qens-40` and `qens-qtb-40`, not slower on `qens-10`: met
on all three (2.34x, 3.35x; `qens-10` 1.22x, not slower). Model-call
count per Jacobian = groups + 1 is asserted in
`tests/unit/fast/test_grouped_jacobian.py`. The `B` and `B-scipy`
columns are earlier recorded runs, not interleaved with this one.
Earlier variants of this run: without any pattern check 5.32x / 7.14x /
2.80x; with a one-point check 4.68x / 7.09x / 2.74x (`qens-qtb-40` then
fell back to `trf` without the grouped Jacobian). The two-point check
costs about 12% on `qens-40` (7.09x -> 6.21x) and 7% on `qens-10`.

Reading:

1. On `qens-10` and `qens-40` the engine stays on `lm` (6 iterations);
   the fit is 4.4x and 6.2x faster than `develop` and 1.1x and 2.0x
   faster than the lmfit fast path.
2. `qens-qtb-40` (45 parameters, 40 spectra on a Q x T x B grid; not a
   realistic analysis case according to the developer, dimensionality
   reduction would come first): the `lm` result leaves the bounds, the
   fit runs on `trf` (checked with `method_used`), and with the grouped
   Jacobian there it is 6.1x faster than `develop` and 1.7x faster than
   the lmfit fast path, up from 2.7x before the `trf` branch used it.
3. Declared patterns are checked against probing in
   `benchmarks/tests/test_workloads.py` and for every fit by
   `check_pattern` (a randomised per-spectrum prediction test at the
   start and at one random in-bounds point, then a dense check that
   names the columns). A dependence that vanishes at both points is not
   detected. A per-spectrum parameter such as a background adds one
   group, not one per spectrum.
4. `n_evaluations` (scipy's `nfev`) excludes the Jacobian's model calls,
   so evaluation counts are not comparable between K and other runs.
