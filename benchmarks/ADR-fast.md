# ADR: which speed-ups for fitting in easyscience-core move into a `_fast` implementation

- Authors: Mark Sørensen, Claude
- Date: 2026-11-09
- Status: **proposed** (internal developers only)
- Evidence: `RESULTS.md` (raw numbers), `REPORT.md` (synthesis),
  `AMDAHL.md` (where the time goes), `LEDGER.md` (rulings),
  `PLAN-test-*.md`. Design for the new branch: `DESIGN-fast.md`.

This ADR holds the decision and its reasons. It repeats no tables; each
claim names the file that holds the numbers.

## Context

easyscience-core is the base of `dynamics-lib`: QENS fits with many
spectra, shared parameters, dependent widths, and Q x T x B grids.
Branch `faster-fitting` is an A/B study, not a development branch. It
compares `develop` (5660552) with a `_fast` strangler-fig
implementation, one speed-up per test, in interleaved subprocesses with
an equality gate (same chi2, parameters, evaluation count). Scope was
narrowed to QENS (`LEDGER.md`); DREAM, compiled kernels (D), threads
(I), names at scale beyond QENS (E) and sampling (G2, H) were deferred.

Most of a QENS fit is not the model: bookkeeping around each model
evaluation is 81-91% of `develop` time (`AMDAHL.md`).

## Decision rule

`ParameterArray` (Test A) is **not** judged by this rule: it is the
required level of abstraction of the architecture, a consequence of the
design and not a speed-up (see "Foundation" below). For every speed-up
the choice is made by the measurements. A speed-up is **adopted** when
all four hold:

1. It passes the equality gate against `develop`.
2. Its speed-up on at least one QENS workload lies above the harness A/A
   noise band (0.94-1.08) and the harness verdict is "faster".
3. It cannot fail silently: a wrong assumption raises, or falls back
   with a logged line.
4. It is not made redundant by an adopted speed-up that removes the same
   cost (gains do not multiply).

Otherwise it is **rejected**, or **undecided** when the evidence for
rule 2 or 4 does not exist yet. The 1.08 threshold is the measured noise
of this harness on this machine; re-derive it on the benchmarking
machine (see Consequences).

## Foundation

**`ParameterArray` is the parameter store of the new branch.** It is
required by the architecture (one array object for the values, bounds,
units and variances of many parameters), so it is not weighed against
speed-ups. Test A (`RESULTS.md`) is its acceptance test: it passes
(setting 1000 values 5.5 us against 1236 us on `develop`). B2
(`Parameter` and `DescriptorArray` are not picklable) rules out process
pools and Dask only; threads are unaffected and no work package needs
processes.

## Decision

![Measured speed-up per configuration](figures/adr_speedups.png)

| speed-up                                                                      | rule 1      | rule 2 (measured)                                       | rule 3                                                      | rule 4                                                        | outcome                                                                           |
| ----------------------------------------------------------------------------- | ----------- | ------------------------------------------------------- | ----------------------------------------------------------- | ------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| **K** native model + scipy `lm` + grouped Jacobian                            | pass        | 4.35x / 6.21x / 6.09x                                   | pattern check on every fit, wrong pattern raises            | best configuration; includes B's gain                         | **adopt** (native models)                                                         |
| **B** native model `f(x, p)` (lmfit kept)                                     | pass        | 3.78x / 3.17x / 3.63x                                   | n/a                                                         | K builds on it; B is the fallback when no pattern is declared | **adopt** (as K's base)                                                           |
| **X + C** legacy adapter + compiled dependents, exact variance                | pass        | 2.86x / 2.57x / 3.00x                                   | ineligible models fall back to stock engine with a log line | the only path for legacy models (K needs a declared pattern)  | **adopt** (legacy models)                                                         |
| **E** fast unique names                                                       | pass        | +9% / +13% / +2% on top of B (qens-qtb-40 within noise) | names identical in tested sequences                         | independent of B/K                                            | **adopt**, small                                                                  |
| **correctness fixes** (B1 unit restore, NaN bounds, audit F2/F3/F5/F6/F8, B2) | n/a         | no speed claim                                          | n/a                                                         | n/a                                                           | **adopt** (no metric needed)                                                      |
| **J** fast `Parameter` arithmetic                                             | pass        | 1.17x / 1.08x / 1.08x (above the band on qens-10 only)  | process-wide patch                                          | B/K remove most of the arithmetic it speeds up                | **undecided**: ship only B1's `try/finally` unless a dependent-* run shows a gain |
| **scipy engine without grouped Jacobian**                                     | looser gate | 3.50x / 2.68x / 1.84x                                   | no progress callback                                        | slower than B on QENS                                         | **rejected** as a stand-alone offer                                               |
| **batched 2-D model call**                                                    | 1e-12       | 1.63x / 1.76x per model call (not a fit)                | n/a                                                         | not combined with K                                           | **undecided** (needs a fit-level run with K)                                      |
| **D** threaded compiled kernels                                               | pass        | 2.4-3.6x only at large sizes                            | n/a                                                         | pre-K Amdahl ceiling 1.4-2.6x, not valid for K                | **undecided** (not measured with K)                                               |
| **independent per-Q fits** (`unsafe_numpy_f`)                                 | pass        | 2.2x vs stock loop                                      | drops unit checks                                           | cannot share parameters                                       | **out of scope** for shared-parameter QENS                                        |
| **iminuit, BUMPS `lm`**                                                       | pass        | 0.08-1.0x / 3-5x slower                                 | n/a                                                         | n/a                                                           | **rejected**                                                                      |
| **DREAM fast engine**                                                         | pass        | 1.34x at equal draws (10-parameter model)               | n/a                                                         | G2 never run                                                  | **deferred** (ruling: DREAM revisited once core is fixed)                         |

Reading the table:

- **Two routes, one per model kind.** New components expose a native
  `f(x, p)` (B, then K). Existing `Parameter`-reading models take X + C.
  K needs the parameter-to-spectrum pattern, which cannot be known from
  outside a legacy model, so legacy models cannot use K (`REPORT.md`
  section 3).
- **What bought the time was fewer model calls per iteration**, not a
  faster engine. Plain scipy with finite differences over all `P`
  parameters was slower than lmfit on `qens-qtb-40`; grouping the
  Jacobian (4-6 calls instead of 14-46) made scipy 1.7x faster than
  lmfit-native (`AMDAHL.md`, "After Test K").

## Consequences

- The new branch builds, in order: correctness fixes; X + C; the
  native-model protocol (B); pattern declaration and the scipy engine
  with the grouped Jacobian (K); E; `ParameterArray` (WP7). See
  `DESIGN-fast.md`.
- Every adopted speed-up keeps its equality test and its measured
  baseline as the acceptance criterion in the new branch.
- All numbers here are one laptop, one CPU, 15 fits per side. Per the
  developer's ruling, real benchmarking happens elsewhere: **the
  decision rule must be rerun there** before anything is merged. A
  speed-up that falls inside that machine's A/A band is dropped,
  whatever this ADR says.
- Costs accepted: SymPy becomes an optional dependency (X + C);
  component authors declare a pattern (K);
  `FastFitter`/`FastMultiFitter` and the scipy engine are new public
  surface.
- Open and not measured (`REPORT.md` section 5): K combined with E, C,
  or the batched model; Tests I and G2 never timed; the exact-variance
  cost after each fit; K baselines `B` and `B-scipy` are earlier runs,
  not interleaved with the K run; workloads with resolution convolution
  or several components; `pixi run check` not run (project rule), for
  the owner to run.

## Alternatives considered

- **Merge the A/B branch as is.** Rejected: it is an experiment, with
  harness, spikes and rejected variants.
- **Threads or compiled kernels first.** Rejected for now: the model is
  9-19% of `develop` time, and after K the remaining model share has not
  been profiled (`AMDAHL.md`).
- **Patch `develop` in place (lmfit only).** B on lmfit is adopted as a
  base and fallback, but lmfit's wrapper and covariance step remain;
  scipy `lm` with grouped differences is 1.1-2.0x faster than B.
