# The `fast` branch: what it adds and what it gains

Measured on the author's laptop, **not confirmed as the benchmarking machine**: AC power, `performance` governor, one CPU pinned with `taskset`, 15 fits per side, interleaved subprocesses, base `develop` 5660552, `fast` ec45712. Every comparison first checks that chi2 and parameters agree with `develop` (all runs passed). One run per cell: nothing here is final.

## What the branch contains

| feature | what it does | who benefits |
|---|---|---|
| Fit a model written as `f(x, p)` (`FastFitter`, `FastMultiFitter`) | the model computes its own dependent quantities from a flat parameter vector; no per-evaluation `Parameter` bookkeeping | new components |
| Block of parameters (`ParameterArray`) | N values with bounds, free mask and variances as float64 arrays; no arithmetic operators | the native fitters |
| Compiled dependents for existing models (`LegacyFastFitter`) | dependent expressions compiled once behind a safe whitelist instead of asteval at every step; stock engine for anything it cannot prove safe | existing models, no code change |
| Exact variance of dependents | derivative down to the independent parameters, so a shared ancestor counts once (differs from stock on diamond dependencies) | existing models |
| scipy engine (`ScipyFitter`) with grouped Jacobian | `least_squares` instead of lmfit; parameters that no spectrum shares are perturbed together; declared pattern verified at fit start | multi-spectrum fits |
| Constant-time unique names | name generation no longer scans every live object | everything that creates many parameters |
| Correctness fixes in the stock code | NaN from `inf/inf` in `Parameter` division, units restored when an operator fails, `Fitter.fit` restores its function when a fit fails | everyone |

## Whole-branch result (everything switched on, against `develop`)

| path | qens-10 | qens-40 | qens-qtb-40 |
|---|---|---|---|
| model written as `f(x, p)` (+ scipy engine + grouped Jacobian + fast names) | 5.15x | 8.45x | 6.60x |
| existing model, unchanged (compiled dependents + fast names) | 3.22x (harness: indistinguishable, spread 0.23 s) | 2.87x | 3.10x |
| control: develop against develop | 0.978x | 0.990x | 0.993x |

Tests on the whole branch: `pixi run check` all 8 hooks pass; unit suite `1462 passed, 1 skipped` (with SymPy installed), `1405 passed, 58 skipped` (without).

## How much each feature adds (same conditions; for orientation, not for acceptance)

| config | workload | base median (s) | base spread | head median (s) | head spread | speedup | harness verdict |
|---|---|---|---|---|---|---|---|
| control: develop vs develop | qens-10 | 0.1765 | 0.0180 | 0.1805 | 0.0240 | 0.978x | indistinguishable |
| legacy models, compiled dependents only | qens-10 | 0.1777 | 0.0132 | 0.0607 | 0.2131 | 2.930x | indistinguishable |
| native model fitting only | qens-10 | 0.1858 | 0.0567 | 0.0489 | 0.0074 | 3.802x | head faster |
| native model fitting + fast names | qens-10 | 0.1801 | 0.0141 | 0.0445 | 0.0087 | 4.046x | head faster |
| native model + scipy engine + grouped Jacobian | qens-10 | 0.1829 | 0.0376 | 0.0399 | 0.0120 | 4.587x | head faster |
| control: develop vs develop | qens-40 | 1.4418 | 0.0748 | 1.4560 | 0.1202 | 0.990x | indistinguishable |
| legacy models, compiled dependents only | qens-40 | 1.4298 | 0.0866 | 0.5526 | 0.2448 | 2.587x | head faster |
| native model fitting only | qens-40 | 1.3979 | 0.0742 | 0.4562 | 0.0351 | 3.064x | head faster |
| native model fitting + fast names | qens-40 | 1.4595 | 0.1236 | 0.4097 | 0.0164 | 3.562x | head faster |
| native model + scipy engine + grouped Jacobian | qens-40 | 1.5287 | 0.1241 | 0.2452 | 0.0315 | 6.233x | head faster |
| control: develop vs develop | qens-qtb-40 | 4.9034 | 0.1509 | 4.9356 | 0.1803 | 0.993x | indistinguishable |
| legacy models, compiled dependents only | qens-qtb-40 | 4.9878 | 0.3021 | 1.6766 | 0.4618 | 2.975x | head faster |
| native model fitting only | qens-qtb-40 | 4.5488 | 0.4781 | 1.2683 | 0.0232 | 3.587x | head faster |
| native model fitting + fast names | qens-qtb-40 | 4.4966 | 0.5823 | 1.2061 | 0.0160 | 3.728x | head faster |
| native model + scipy engine + grouped Jacobian | qens-qtb-40 | 4.4798 | 0.0845 | 0.7309 | 0.0298 | 6.129x | head faster |


## Where asteval time goes (qens-10, cProfile, so times are inflated)

| | stock | `fast`, existing model |
|---|---|---|
| asteval calls per fit | 300 | 40 |
| time inside asteval | 0.352 s (87 % of the fit) | 0.045 s (31 % of a 0.144 s fit) |
| one dependent recompute | 384 us | 0.12 us |

The 40 remaining calls are the write-back after convergence, not the optimiser loop.

## Open

- qens-40 with the scipy engine is 1.86x over the native lmfit path in this run (1.99x in an earlier one); the aim was 2.0x.
- The large spread on qens-10 for existing models is unexplained.
- Not yet measured on the machine that decides.
