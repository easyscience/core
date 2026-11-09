# Speeding up easyscience-core fits: synthesis of the A/B programme (draft input for the ADR)

Status 2026-11-09. Every number is copied from `RESULTS.md`, `AMDAHL.md`, `PLAN-test-*.md` or the raw files in `results/`; nothing
here is new measurement. All timings are quick local proofs of concept on one laptop (6 cores, 12 threads), not benchmarks. Target use:
`dynamics-lib` (QENS: many spectra, shared parameters, dependent widths, Q x T x B grids). "x" means base median / head median
against `develop` 5660552. Every speed-up listed passed an equality gate against `develop` (same chi2 and parameters; looser for
scipy, rtol 1e-4, evaluation counts not compared).

## 1. Layers, and which tests touch which layer

A fit of N parameters pays four kinds of cost per model evaluation. The tests attack different ones, and several attack the **same** one,
so their gains do not multiply.

| layer | what costs time in `develop` | tests |
|---|---|---|
| L1 object cost | each new `Parameter` scans the whole registry for a free name (O(live objects)); Scipp scalars for every value | A (arrays), E (names), J (arithmetic) |
| L2 per-evaluation bookkeeping | write 1 value per parameter (setter, observers), asteval for each dependent, unit handling | B (native model), X (adapter), C (compiled dependents) |
| L3 optimiser driver | lmfit's residual wrapper and covariance step | scipy engine, iminuit, BUMPS (F/G) |
| L4 the model itself | the lineshape arithmetic | D (compiled/threaded kernels), I (threads, not measured), Amdahl analysis |
| L5 sampling | DREAM | G/H, G2 (built, not run) |

## 2. Each speed-up in isolation

"Isolation" = a test that changes only that thing, against `develop`. Where only a nested result exists it is marked.

| speed-up | what it changes | isolated result | where it matters | cost / catch |
|---|---|---|---|---|
| **E fast names** | one function replaces the O(live) name scan | `Parameter(0.0)` at 16000 live objects 4472 -> 22 us; `a+b` 4454 -> 36 us; flat beyond 1000 live. Fits: only `qens-10` separates (1.29x); others indistinguishable | big models / many live objects; construction, not the fit loop | one function; names identical in tested sequences; the "strip every `prefix_`" quirk not covered |
| **A `ParameterArray`** | one array object for 1000 values | set 1000 values 5.5 us vs 1236 us (about 225x); read `mins` 0.04 us vs 280 us | data structure; **no effect on an lmfit fit** (lmfit dominates; Test B reading) | `values` read still goes through Scipp (0.96 us); sharing one array across threads unsupported |
| **J fast `Parameter` arithmetic** | trusted constructor, unit-text cache, unit restore on failure | micro: `add_same_unit` 1.45x, `mul_number` 1.39x, `divide` 1.40x, `unit_read` 4.5x, `copy`/`create` 1.0x. Fits (stock engine): 1.17x / 1.08x / 1.08x on qens-10 / -40 / -qtb-40 (last indistinguishable) | code that still builds `Parameter` expressions per evaluation | also closes audit finding B1; process-wide patch; fit bar met on qens-10 only; dependent-* not run |
| **B native model** (`FastFitter`, lmfit kept) | model is `f(x, p)` on a flat vector; dependents are computed inside it | non-dependent workloads: 0.93x-1.15x (indistinguishable; 1.09x at 1000 parameters). QENS: 3.78x / 3.17x / 3.63x | only where dependents exist: the gain is the **dependents folded into one numpy expression**, not the engine | API change for the model author (write `f(x, p)` and the dependent expressions yourself); lmfit only |
| **X legacy adapter** (setter bypass, no compiled dependents) | writes values without the setter when unobserved | about 1.0x everywhere (0.81x-1.09x; fallback rows are A/A) | nothing on its own | safe but not shown faster |
| **C compiled dependents** (SymPy / gated AST) | replaces the asteval cascade for legacy models | one dependent recompute: 416 us -> 0.2 us (2000x). Fits **together with X**: `dependent-10x100` 3.5x, `dependent-100x1000` 3.8x, `qens-10` 3.3x, `qens-40` 2.7x (earlier run); latest QENS run with exact variance wired in: 2.86x / 2.57x / 3.00x. No gain without dependents (`synthetic-100` 1.04x) | **legacy models with dependents: transparent, no code change** | eligibility rules (independent free parameters, unobserved, one unit, no conditionals) else stock engine runs with a log line; exact first-order variance is now computed after the fit (cost not isolated) |
| **scipy engine** (native model, `least_squares`) | replaces lmfit | non-dependent: 2.57x at 100, 10.5x at 1000 parameters. QENS: 3.41x / 2.80x (earlier); latest 3.50x / 2.68x / 1.84x | many parameters, no dependents | looser gate; may end in another local minimum with bounds; no progress callback; **slower than B on QENS (see 4)** |
| **legacy models through scipy** | X-style adapter + scipy | 1.71x on `synthetic-100`; QENS 2.88x / 2.34x (earlier), 2.69x / 2.23x / 1.52x (latest) | large, dependent-free | below legacy-fast alone on QENS (10-14%), cause not investigated |
| **D threaded exact kernels** | model arithmetic in compiled code | serial compiled ~1.0x NumPy; threads 4.7-6.3x at large cells; whole fits 2.4-3.6x at large sizes | large models only | QENS cells are 0.3-1.2 ms: Amdahl ceiling 1.4-2.6x (section 3) |
| **independent per-Q fits** `scipp.curve_fit(unsafe_numpy_f=True)` | skips Scipp unit checks | 4.6x vs the default curve_fit (40 fits), 2.2x vs the stock loop; `workers=4` slower (1.2 s start-up) | many *independent* fits only (cannot share parameters) | drops unit checking |
| **iminuit / BUMPS lm** | other optimisers | iminuit 0.08-1.0x of scipy; BUMPS lm 3-5x slower than scipy | none | rejected |
| **DREAM fast engine** | native model in BUMPS | 1.34x at equal draws on a 10-parameter model; PyMC 1.8x and Dynesty ~12x slower than DREAM | sampling | G2 (multi-spectrum QENS) built, never run; not wired into the public `Sampler` |

Notes that change how the table reads:
- **B's QENS gain is not an engine gain.** On every workload without dependents B is ~1.0x; the 3-4x on QENS disappears if the model
  still evaluates the dependents the old way. C produces most of the same gain without asking the model author to change anything.
- **The scipy gain is lmfit's cost.** On synthetic workloads the standalone comparison (Test C of the lmfit overhead) showed scipy `lm` 4.3x / 8.2x
  faster than the lmfit fast path at 100 / 1000 parameters. On QENS the same measurement shows 1.9x (qens-10) and 1.3x (qens-40).
- **Reproducibility:** B on `qens-10` gave 3.76x (2026-11-08) and 3.78x (2026-11-09); on `qens-40` 3.14x and 3.17x. The A/A band on the old
  harness was 0.94-1.08.

## 3. What combination should give the best result

**Gains do not multiply.** B, X+C and the scipy engine all remove the same thing, the per-evaluation bookkeeping, which is 81-91% of the
`develop` time on QENS (Amdahl analysis, `AMDAHL.md`). Once that is gone, E and J add little: measured B + E is 4.12x / 3.59x / 3.72x against B alone 3.78x / 3.17x / 3.63x (+9% / +13% / +2%).

| ceiling | qens-10 | qens-40 | qens-qtb-40 |
|---|---|---|---|
| model share of develop time | 9% | 17% | 19% |
| ceiling if all non-model work were removed | 10.6x | 5.7x | 5.3x |
| achieved by B (lmfit kept) | 3.78x | 3.17x | 3.63x |
| model share of the fast-path time | 35% | 55% | 68% |
| Amdahl ceiling for threading the model (12 threads, perfect scaling of the Jacobian) | 1.4x | 2.0x | 2.6x |

Estimated best stack for QENS (an estimate, **not measured as a combination**; the nested runs were `B`, `B+scipy`, `X+C`, `X+C+scipy`, `J` separately):
1. **Compiled dependents + adapter (X+C) for legacy models, native `f(x, p)` for new components**, both lmfit-based: 2.6-3.8x, ~3.6x with a native model.
   This is the part that is solid and repeated.
2. **Remaining headroom is in the model call count, not in more bookkeeping removal**: the Jacobian makes `P` model calls per iteration
   (13-45 here) and the model is 35-68% of what is left. A sparse Jacobian (a scale parameter touches one spectrum) or analytic derivatives
   would cut calls by up to a factor `P`; threads can give at most 1.4-2.6x. Not measured, and the largest unexplored lever.
3. **Scipy driver**: its isolated gain is large for many dependent-free parameters (10.5x at 1000), but on QENS the end-to-end `ScipyFitter` is
   slower than lmfit-native (B-scipy 3.50 / 2.68 / 1.84x vs B 3.78 / 3.17 / 3.63x), although the bare `least_squares` call is faster than lmfit
   (1.9x / 1.3x). So the cost sits in what `ScipyFitter` adds around the call (error step, write-back, possible `trf` re-run: 18 iterations
   on qtb-40 vs 6-8) and is probably removable. This is a hypothesis, not a finding.
4. **E and J** are cheap and independent. Measured, E on top of B adds +9% / +13% / +2% (it removes the name scan paid by the ~1280 temporary
   `Parameter`s the write-back still creates; a profile put that at 30% of the fast path, but profiling inflates it). J acts where `Parameter`
   expressions are still built per evaluation. The post-fit write-back (one asteval cascade per parameter) is the part of the fast path that neither
   removes; compiling it, as C does inside the loop, is an untested next step.
5. **The model call itself** is about 40% Python/NumPy dispatch on spectra of 160 points: one 2-D call for all spectra was 1.6-1.8x faster than the
   per-spectrum loop on `qens-10` / `qens-40` (equal to 1e-12; qtb and models with background or convolution terms not tried).

## 4. Proposed course of action (for the ADR discussion)

Ordered by value for `dynamics-lib` per unit of risk. Items 1-3 need no new research.

0. **Correctness first, no speed claim** (upstream PRs): B1 `try/finally` for the unit restore in the operators; NaN bounds from
   `inf / inf` in `Parameter.__truediv__` (new finding: `Parameter(1.0) / Parameter(-2.0, max=-1.0)` gives `(nan, nan)` bounds instead of `(-inf, inf)`);
   audit findings F2/F3/F5/F6/F8 and B2 (Scipp variables are not picklable, so `Parameter` cannot be pickled; relevant for any parallel work).
1. **Compiled dependent expressions with exact variance (C, wired into the fit path).** Transparent, 2.6-3.8x on dependent-heavy fits, no API
   change. Needs a decision on SymPy as an optional dependency (it is only in the spike environment now) and a rule for the fallbacks.
2. **Fast unique-name generator (E).** One function, 200x cheaper object creation at large sizes, +2-13% on top of B, same names in tested sequences. (For the A/B it
   stays in `_fast/` by the developer's ruling; for a real change it belongs in `global_object/`. Open: does anything outside tests rely on
   "highest live number + 1" naming?)
3. **A native-model protocol for new `dynamics-lib` components (B).** Components expose a vectorised `f(x, p)` and compute their own dependents; the
   same machinery then needs no asteval. This is the 3.6-3.8x path and the natural target for new code.
4. **Investigate the scipy engine on QENS** (profile `ScipyFitter` around `least_squares`), then offer it as an optional engine for large
   dependent-free fits (10x at 1000 parameters). Do not make it the default until the QENS result is understood.
5. **Reduce the number of model calls**: grouped finite-difference Jacobian (Test K, measured): 4.7x / 7.1x over develop on qens-10 / -40, 2.7x on qens-qtb-40 (a stress case; falls back to `trf`, where it is not yet used), with a per-fit check that refuses a wrong pattern. Native models only; the parameter-to-spectrum pattern is declared by the model.
6. **`ParameterArray` / `DescriptorArray` as the parameter store** for `dynamics-lib` (Test A: 225x cheaper writes), after the audit's picklability finding.
7. **Threads only for large models** (D: opt-in threaded exact kernels), and not before 5; the Amdahl ceiling on QENS is 1.4-2.6x.
8. **Test J**: decide between shipping the patch (1.3-1.45x per operation, 1.08-1.17x on fits) and shipping only the `try/finally` correctness fix (item 0).

Rejected or parked: iminuit, BUMPS `lm`, fast-math and single-thread compiled kernels, `workers>1` for small fits, a `FastParameter` class (Test E),
wiring the fast DREAM engine into the public `Sampler` (only 1.34x at equal draws; G2 never run; DREAM is a standard library and is revisited once Core is fixed).

## 5. What this report does not establish

- No combined stack was measured: the combination in section 3 is argued from Amdahl shares and from the separate runs.
- Test I (threads and independent fits) and G2 (DREAM on QENS) were built but never timed; D, E, H were not rerun in the latest QENS pass.
- The cost of the exact variance step after each fit is not isolated (X on `qens-10` is 2.86x now vs 3.33x earlier; within the noise of one run).
- Everything is one machine at one CPU on wall power. The developer's ruling is that real benchmarking happens elsewhere.
- Dynamics-lib workloads other than the three QENS forms were not tried (no resolution convolution, no multi-component models).
- `pixi run check` was not run (project rule).
