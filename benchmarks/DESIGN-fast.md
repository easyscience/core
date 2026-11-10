# Design: the `_fast` fitting path (work packages for the new branch)

- Authors: Mark Sørensen, Claude
- Date: 2026-11-09
- Status: draft; follows the decisions in `ADR-fast.md`. Internal
  developers only.
- Source of every number: `RESULTS.md`, `REPORT.md`, `AMDAHL.md`.
  Prototype code to port from: `src/easyscience/_fast/`, tests in
  `tests/unit/fast/`.

## 1. Goal and non-goals

**Goal.** Fits for `dynamics-lib` (QENS, many spectra, shared
parameters, dependent widths) run 2.6-6x faster than `develop`, with the
same chi2, parameters and variances, and no silent change of result.

**Non-goals.** DREAM/sampling, compiled or threaded kernels, independent
per-Q fits, iminuit/BUMPS `lm`, batched model call and fast `Parameter`
arithmetic (J): all undecided or rejected in the ADR. Re-open them only
with a new measurement.

## 2. Architecture

```mermaid
flowchart TD
    W0[WP0 correctness fixes] --> W1[WP1 compiled dependents + exact variance<br/>legacy models, X + C]
    W0 --> W2[WP2 native-model protocol f x,p<br/>FastFitter / FastMultiFitter, lmfit]
    W2 --> W3[WP3 pattern declaration + check_pattern]
    W3 --> W4[WP4 scipy engine + grouped Jacobian K]
    W0 --> W5[WP5 fast unique names E]
    W0 --> W7[WP7 ParameterArray as parameter store]
    W7 --> W6
    W2 --> W6[WP6 measurement on the target machine]
    W4 --> W6
    W1 --> W6
```

Two routes into the same equality gate:

| model kind                              | route                                                    | engine                                         | measured (qens-10 / -40 / -qtb-40) |
| --------------------------------------- | -------------------------------------------------------- | ---------------------------------------------- | ---------------------------------- |
| existing code reading `Parameter.value` | WP1: adapter writes values directly, dependents compiled | lmfit                                          | 2.86x / 2.57x / 3.00x              |
| new component with native `f(x, p)`     | WP2 + WP3 + WP4                                          | scipy `lm`, grouped Jacobian; `trf` for bounds | 4.35x / 6.21x / 6.09x              |
| native model, no pattern declared       | WP2                                                      | lmfit                                          | 3.78x / 3.17x / 3.63x              |

![Measured speed-up per configuration](figures/adr_speedups.png)

## 3. Work packages

Each package is done when its tests pass **and** its measured criterion
is met on the benchmarking machine (section 4).

| WP                                                                                | scope                                                                                                                                                                                                                                                                                                                                                         | prototype to port                                        | acceptance                                                                                                                                                                                                                                                                                                                                                              |
| --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **0 correctness**                                                                 | upstream PRs, no speed claim: B1 `try/finally` for the unit restore in the operators; NaN bounds from `inf / inf` in `Parameter.__truediv__` (`Parameter(1.0) / Parameter(-2.0, max=-1.0)` must give `(-inf, inf)`); audit F2/F3/F5/F6/F8; B2 (Scipp variables unpicklable) recorded as a known limitation, fixed only if process-based parallelism is wanted | `_fast/fast_parameter.py` (B1 part), `AUDIT-REVIEW.md`   | a regression test per finding; `develop` unit suite unchanged                                                                                                                                                                                                                                                                                                           |
| **1 compiled dependents (X + C)**                                                 | legacy models: dependent expressions compiled (SymPy / gated AST), direct value writes when unobserved, exact first-order variance after the fit (`apply_exact_variances`)                                                                                                                                                                                    | `_fast/` legacy adapter, `compile_variance`              | equality gate (chi2, parameters, errors); >= 2.5x on `qens-10`/`-40`; no gain claimed without dependents (`synthetic-100` ~1.0x); **ineligible models** (eligibility: independent free parameters, unobserved, one unit, no conditionals; see `REPORT.md` section 2) run the stock engine and log one line                                                              |
| **2 native-model protocol**                                                       | component exposes vectorised `f(x, p)` on a flat parameter vector and computes its own dependents; `FastFitter` (single) and `FastMultiFitter` (many datasets) with lmfit                                                                                                                                                                                     | `FastFitter`, `FastMultiFitter`                          | equality gate vs `develop`; >= 3x on QENS workloads; ~1.0x on dependent-free workloads is expected and not a failure                                                                                                                                                                                                                                                    |
| **3 pattern declaration**                                                         | component declares a bool matrix (spectra x parameters) of which parameters each spectrum reads; `check_pattern` verifies at fit start (randomised per-spectrum test at the start and at one random in-bounds point; dense check names the columns)                                                                                                           | `grouped_jacobian.check_pattern`, `Workload.native_uses` | a wrong declaration raises `FitError` naming the columns; no false alarm on the three QENS workloads; known limit: a dependence that vanishes at both check points is missed (document it in the protocol)                                                                                                                                                              |
| **4 scipy engine + K**                                                            | `ScipyLeastSquares`; `column_groups` (columns no spectrum shares perturbed together, calls per Jacobian = groups + 1); bounds-aware steps for `trf`; step `sqrt(eps)*sign(p)*max(1,                                                                                                                                                                           | p                                                        | )`; errors from the covariance as in the plain scipy engine                                                                                                                                                                                                                                                                                                             | `scipy_engine.py`, `grouped_jacobian.py` | equality gate at rtol 1e-4 (evaluation counts are **not** comparable: `nfev` excludes Jacobian calls); >= 1.1x / 2.0x / 1.7x over WP2 on `qens-10` / `-40` / `-qtb-40`; a per-spectrum background adds one group, not zero (test) |
| **5 fast names (E)**                                                              | one function replaces the O(live objects) name scan; stays in `_fast/` until the open question below is answered, then moves to `global_object/`                                                                                                                                                                                                              | `install_fast_names`                                     | `Parameter(0.0)` creation flat in live objects; +9% / +13% on top of WP2 on `qens-10`/`-40`; names identical in tested sequences                                                                                                                                                                                                                                        |
| **7 `ParameterArray`** (foundation: required by the architecture, not a speed-up) | one array object holds N values with bounds, units and variances; fit engines read `values`/`mins`/`maxs` once before the loop and write with `set_values` (clamped); `full_value` is the live Scipp variable, so in-place edits bypass the bounds (documented hazard)                                                                                        | `_fast/` `ParameterArray` (`test_parameter_array.py`)    | Test A criteria: `set_values` of 1000 elements <= 10 us (5.5 us measured), `mins`/`maxs` reads < 1 us, `values` read < 1 us (0.96 us, thin margin); no WP1-WP4 fit may get slower beyond the A/A band; not picklable (B2), so it cannot cross a process boundary (threads are fine); per the 3.0 rewrite note, check which files it touches before changing `variable/` |
| **6 measurement**                                                                 | rerun the decision rule of the ADR on the benchmarking machine, pinned CPUs, wall power, interleaved base/head                                                                                                                                                                                                                                                | `benchmarks/run_all.py`                                  | verdict table per WP; a WP inside that machine's A/A band is dropped                                                                                                                                                                                                                                                                                                    |

## 4. Acceptance protocol (applies to every WP)

1. **Equality first.** Same chi2, free parameters and uncertainties as
   `develop`: the harness default tolerance for lmfit routes (take the
   value from `compare.py`), rtol 1e-4 for scipy routes, evaluation
   counts compared only for lmfit routes.
2. **Then speed.** Interleaved base/head subprocesses, 15 fits per side,
   medians, one CPU pinned with an external `taskset` (not in-process),
   A/A band measured on the same machine in the same session.
3. **Verdict by range overlap** (`benchmarks/harness/verdict.py`):
   "faster" needs non-overlapping timing ranges and a speed-up above the
   A/A band.
4. **Never silent.** Each WP names its failure path: raise (WP3, WP4),
   fall back with a log line (WP1), refuse (a model without a pattern
   runs WP2, not K). A test exercises each path.

## 5. Interfaces to fix before coding

| decision                                           | options                                                             | note                                                                        |
| -------------------------------------------------- | ------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| how a native model declares the pattern            | constructor argument, method on the component, or a class attribute | must be cheap to read and testable without a fit                            |
| SymPy                                              | optional extra, loaded lazily; stock engine when absent             | WP1 only; log which engine ran                                              |
| name generator location                            | `global_object/` vs a local patch                                   | open: does anything outside tests rely on "highest live number + 1" naming? |
| where `FastFitter`/`ScipyLeastSquares` are exposed | engine choice on `Fitter`/`MultiFitter` vs separate classes         | keep the legacy `Fitter` API unchanged                                      |
| J (fast `Parameter`)                               | ship only the WP0 `try/finally`, or the whole patch                 | undecided: bar met on `qens-10` only                                        |

## 6. Test plan

- Unit: port `tests/unit/fast/` per WP (grouped Jacobian: groups, calls
  = groups + 1, equality with `approx_derivative` rtol 1e-6, bounds
  backward step, cache returns a copy, wrong pattern refused, `trf`
  fallback with a bound).
- Equality: `benchmarks/harness/compare.py` gate on `qens-10`,
  `qens-40`, `qens-qtb-40` (`qens-qtb-40` is a stress case, not a
  realistic analysis).
- Missing coverage to add: a QENS workload with a background and a
  convolution term in the native route; resolution convolution; several
  components.
- Run by the owner: `pixi run check` (not run by Claude, project rule).

## 7. Risks

| risk                                            | effect                                                                      | mitigation                                                       |
| ----------------------------------------------- | --------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| wrong declared pattern                          | silently wrong fit (observed once: chi2 1641.7 vs 1544.3, errors off 104%)  | WP3 check on every fit; two check points                         |
| scipy ends in another local minimum with bounds | different result                                                            | looser gate documented; `trf` fallback tested                    |
| SymPy unavailable or expression ineligible      | no WP1 gain                                                                 | logged fallback to stock engine                                  |
| numbers do not transfer to the target machine   | adopted WP gives no gain                                                    | WP6 before merge                                                 |
| `Parameter` not picklable (B2)                  | no process pools or Dask; threads unaffected; no adopted WP needs processes | recorded in WP0; fix only if process-based parallelism is wanted |

## 8. Not established

K combined with E, C or the batched model; the remaining model share
after K (not profiled); exact-variance cost after each fit; Tests I and
G2 (never timed); `test_dream_g2` flakiness (645 vs 650 draws on 2 of
about 8 runs on the modified tree, cause unproven); `pixi run check`.
