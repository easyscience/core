# The `fast` branch: what it adds and how much faster it is

These numbers come from the author's laptop, which has not been
confirmed as the machine used for final benchmarks. The laptop was on AC
power with the `performance` governor, one CPU was pinned with
`taskset`, and each side ran 15 fits in interleaved subprocesses. The
baseline is `develop` (5660552) and the branch is `fast` (ec45712).
Before any timing counts, the harness checks that chi2 and the fitted
parameters match `develop`, and every run passed that check. Each cell
is a single run, so treat the numbers as a first measurement.

## What the branch contains

| feature                                                                | what it does                                                                                                                                                        | who benefits                          |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- |
| Fitting a model written as `f(x, p)` (`FastFitter`, `FastMultiFitter`) | The model computes its own dependent quantities from a flat parameter vector, so no `Parameter` bookkeeping happens on each evaluation.                             | New components                        |
| Block of parameters (`ParameterArray`)                                 | Holds N values with bounds, a free mask and variances as float64 arrays, and has no arithmetic operators.                                                           | The native fitters                    |
| Compiled dependents for existing models (`LegacyFastFitter`)           | Compiles each dependent expression once, behind a safe whitelist, instead of running asteval at every step. Anything it cannot prove safe goes to the stock engine. | Existing models, with no code change  |
| Exact variance of dependents                                           | Differentiates down to the independent parameters, so a shared ancestor counts once. This differs from stock on diamond dependencies.                               | Existing models                       |
| scipy engine with grouped Jacobian (`ScipyFitter`)                     | Uses `least_squares` instead of lmfit and perturbs together the parameters that no spectrum shares. The declared pattern is checked when the fit starts.            | Multi-spectrum fits                   |
| Constant-time unique names                                             | Name generation no longer scans every live object.                                                                                                                  | Anything that creates many parameters |
| Fixes in the stock code                                                | Fixes NaN from `inf/inf` in `Parameter` division, restores units when an operator fails, and makes `Fitter.fit` restore its function when a fit fails.              | Everyone                              |

## Result for the whole branch

With every feature switched on, against `develop`:

| path                                                                               | qens-10                                                          | qens-40 | qens-qtb-40 |
| ---------------------------------------------------------------------------------- | ---------------------------------------------------------------- | ------- | ----------- |
| Model written as `f(x, p)`, with the scipy engine, grouped Jacobian and fast names | 5.15x                                                            | 8.45x   | 6.60x       |
| Existing model, unchanged (compiled dependents and fast names)                     | 3.22x (the harness cannot separate it from noise: spread 0.23 s) | 2.87x   | 3.10x       |
| Control, `develop` against `develop`                                               | 0.978x                                                           | 0.990x  | 0.993x      |

The control sits within about 2 % of 1.0x, so differences of that size
are noise.

`pixi run check` passes all 8 hooks. The unit suite gives
`1462 passed, 1 skipped` with SymPy installed and
`1405 passed, 58 skipped` without it.

## What each feature adds on its own

Same conditions as above. These rows only show where the gain comes
from; the whole-branch table is the result.

| config                                         | workload    | base median (s) | base spread | head median (s) | head spread | speedup | harness verdict   |
| ---------------------------------------------- | ----------- | --------------- | ----------- | --------------- | ----------- | ------- | ----------------- |
| control: develop vs develop                    | qens-10     | 0.1765          | 0.0180      | 0.1805          | 0.0240      | 0.978x  | indistinguishable |
| legacy models, compiled dependents only        | qens-10     | 0.1777          | 0.0132      | 0.0607          | 0.2131      | 2.930x  | indistinguishable |
| native model fitting only                      | qens-10     | 0.1858          | 0.0567      | 0.0489          | 0.0074      | 3.802x  | head faster       |
| native model fitting + fast names              | qens-10     | 0.1801          | 0.0141      | 0.0445          | 0.0087      | 4.046x  | head faster       |
| native model + scipy engine + grouped Jacobian | qens-10     | 0.1829          | 0.0376      | 0.0399          | 0.0120      | 4.587x  | head faster       |
| control: develop vs develop                    | qens-40     | 1.4418          | 0.0748      | 1.4560          | 0.1202      | 0.990x  | indistinguishable |
| legacy models, compiled dependents only        | qens-40     | 1.4298          | 0.0866      | 0.5526          | 0.2448      | 2.587x  | head faster       |
| native model fitting only                      | qens-40     | 1.3979          | 0.0742      | 0.4562          | 0.0351      | 3.064x  | head faster       |
| native model fitting + fast names              | qens-40     | 1.4595          | 0.1236      | 0.4097          | 0.0164      | 3.562x  | head faster       |
| native model + scipy engine + grouped Jacobian | qens-40     | 1.5287          | 0.1241      | 0.2452          | 0.0315      | 6.233x  | head faster       |
| control: develop vs develop                    | qens-qtb-40 | 4.9034          | 0.1509      | 4.9356          | 0.1803      | 0.993x  | indistinguishable |
| legacy models, compiled dependents only        | qens-qtb-40 | 4.9878          | 0.3021      | 1.6766          | 0.4618      | 2.975x  | head faster       |
| native model fitting only                      | qens-qtb-40 | 4.5488          | 0.4781      | 1.2683          | 0.0232      | 3.587x  | head faster       |
| native model fitting + fast names              | qens-qtb-40 | 4.4966          | 0.5823      | 1.2061          | 0.0160      | 3.728x  | head faster       |
| native model + scipy engine + grouped Jacobian | qens-qtb-40 | 4.4798          | 0.0845      | 0.7309          | 0.0298      | 6.129x  | head faster       |

## Where asteval time goes on qens-10 (measured with cProfile, so the times are inflated)

|                         | stock                     | `fast`, existing model          |
| ----------------------- | ------------------------- | ------------------------------- |
| asteval calls per fit   | 300                       | 40                              |
| time inside asteval     | 0.352 s (87 % of the fit) | 0.045 s (31 % of a 0.144 s fit) |
| one dependent recompute | 384 us                    | 0.12 us                         |

The 40 remaining calls all happen when the fitted values are written
back after convergence. None come from the optimiser loop.

## Still open

- With the scipy engine, qens-40 is 1.86x faster than the native lmfit
  path in this run and was 1.99x in an earlier one. The target was 2.0x.
- Fits of existing models on qens-10 vary a lot between runs (spread
  0.21 to 0.27 s), and I have not found out why.
- These numbers need to be repeated on the machine you use for final
  benchmarks.
