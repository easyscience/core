# Test B (lmfit fast path) implementation plan

Spec: `benchmarks/SPEC.md` section 5. Scope of this plan: **native mode,
lmfit, single dataset** (`Fitter`). Not in scope: bumps/DFO (raise
`NotImplementedError`), `MultiFitter` and dependents (need X / C),
legacy models (X).

## Design

- `_fast/fast_lmfit.py`: `FastLMFit(LMFit)` overrides only
  `_generate_fit_function`. Once per fit it snapshots the free
  `Parameter`s into a `ParameterArray` (values, bounds, names); the
  wrapped function has the usual lmfit signature, reads its keyword
  arguments into a flat vector, calls `array.set_values` (one `np.clip`)
  and evaluates the user's native model `f(x, p)` with `p` a view of the
  array. No `Parameter` is written during the loop (no observers, no
  scipp scalar writes). After convergence the inherited
  `_set_parameter_fit_result` writes values and errors back once per
  parameter.
- `_fast/fast_fitter.py`: `FastFitter(Fitter)` builds `FastLMFit`,
  injects the real `x` for native functions `f(x, p)`. Other minimizers
  raise `NotImplementedError` (no silent fallback: the native signature
  is incompatible).
- Harness: `Workload.native_fit_function` (set for `synthetic-*`),
  `run_workload(..., fast=True)` uses `FastFitter` with it;
  `compare.py --fast` runs head fast, base legacy; the equality gate
  (`p`, `chi2`, `n_evaluations`) is unchanged.

## Tests (written first)

`tests/unit/fast/test_fast_lmfit.py`: equals legacy `Fitter` on a small
problem (p, chi2, n_evaluations, errors); Parameters untouched during
the loop; bounds respected; fixed parameters excluded and untouched;
model exception restores values and raises `FitError`; non-lmfit
minimizer rejected; `evaluate()` works. `benchmarks/tests`: native
workload equals legacy model values; `run_workload(fast=True)` result
equals legacy result.

## Race rule (spec 10)

The engine owns its `ParameterArray`; two `FastFitter`s fitting two
separate objects in threads must equal serial runs (test in
`benchmarks/tests/test_races.py`). Same object fitted concurrently is
not supported and not claimed.
