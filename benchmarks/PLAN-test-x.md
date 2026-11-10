# Test X (legacy adapter) implementation plan, draft

Spec: `benchmarks/SPEC.md` section 6. Status: prepared while the Test B
notebook-workload A/B runs finish; not started.

## Goal

Let a model that still reads `Parameter.value` (the existing `Fitter`
contract: `f(x)`) use the cheaper write path when it is provably safe,
and fall back to the unmodified legacy engine when it is not. No change
to the model.

## Facts established by reading the code (verify before relying on them)

- `Parameter.value` setter (`variable/parameter.py:524`): type check,
  clamp to `_min/_max`, `self._scalar.value = value`, then
  `_notify_observers()`. Dependents hold the Parameter in `_observers`;
  `Parameter._update` (line 172) re-evaluates the asteval expression,
  builds a temporary `Parameter`, copies value/unit/variance/min/max and
  notifies onward.
- `EngineBase._generate_fit_function` writes only when
  `value != current` (one `.value` read plus compare per parameter).
- Measured earlier (survey, scipp 26.9.0): `_scalar.value` write
  0.23-0.28 us; `Parameter.value` write 1.3-1.7 us; with one dependent
  about 100 us.

## Design

`_fast/legacy_adapter.py`:

- `eligible(free_parameters) -> tuple[bool, str]`: all free parameters
  are independent (`_independent`) and have no observers
  (`_observers == []`). The reason string is kept for the log and tests.
- `LegacyFastLMFit(LMFit)` overrides `_generate_fit_function`: if
  eligible, the wrapped function clamps the incoming vector with a
  `ParameterArray` (one `np.clip`, honours `free`) and writes the floats
  straight into `parameter._scalar.value` (no type check, no observers);
  then calls the user's `f(x)`. If not eligible it returns the stock
  wrapper unchanged (correctness by default). Attribute
  `used_fast_path: bool` records the decision.
- After convergence the inherited `_set_parameter_fit_result` writes
  through the public setter, so observers (if any were added meanwhile)
  and the notify cascade run once per parameter.
- `LegacyFastFitter(Fitter)`: same `Fitter` API and calling convention;
  selects `LegacyFastLMFit`; non-lmfit minimizers use the stock factory
  (legacy engine), not an error, because the calling convention is
  unchanged.

## Tests first

1. Eligible model: result equals stock `Fitter` (p, chi2, n_evaluations,
   errors) and `used_fast_path is True`.
2. Model with a dependent on a free parameter: `used_fast_path is False`
   and result equals stock `Fitter`.
3. Free parameter with an external observer (a `DescriptorNumber` that
   depends on it): fallback.
4. Observers attached by a dependency added _after_ engine construction
   but before fit: decision is taken at fit time.
5. Model exception during the loop: values restored, `FitError` (as
   stock).
6. Bounds: a start vector outside bounds is clamped identically to the
   stock setter.
7. Writes bypass observers: a spy on `_notify_observers` sees zero calls
   during the loop of an eligible fit.
8. Harness: legacy workloads (`synthetic-*`, `quadratic`, `gaussian`)
   with `--legacy-fast` equal the stock result; `dependent-*` and
   `qens-*` report fallback and equal the stock result.
9. Race rule: same as Test B (separate objects in threads equal serial);
   the write-through-`_scalar` path shares the unit-mutation hazard of
   legacy arithmetic with the model itself; no new claim.

## Expectation (not a result)

Gain is limited to the write path: at most a few percent per evaluation
unless the model is trivial. Report it as measured, with the A/A band,
and say so if it is inside noise.

## Open questions for the developer

- Should the fallback be silent or log a one-line warning naming the
  reason?
- Is reaching into `_scalar` acceptable inside `_fast/`, given it
  bypasses the public setter on purpose?
