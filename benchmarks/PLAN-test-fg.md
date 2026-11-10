# Test F (iminuit / Minuit2) and Test G (BUMPS fit and DREAM) — design and results

Status: built and run once (2026-11-08, AC power, `performance` profile,
process pinned to one CPU with `taskset -c 0`, three repeats per cell,
one machine). Design source: `SPEC.md` §13.1; the G design was written
here because §13 had one line.

## Questions and success criteria (written before the numbers were read)

- **F:** does Minuit2 fit a native model faster than the scipy-direct
  engine at equal results? Criterion: chi2 rtol 1e-4, values rtol 1e-3
  against stock lmfit, median time below scipy-direct's by more than the
  noise (A/A band 0.94-1.08). Errors are reported, not gated. Variant:
  iminuit with an analytic gradient (the developer asked whether a fast
  `ParameterArray` would remove the many-parameter weakness).
- **G (fit):** does giving BUMPS the native-vector function (no
  `Parameter` reads or writes in the loop) speed up its fits? Criterion:
  identical results and evaluation counts, speed-up above the noise.
- **G (DREAM):** same, for the sampler, with equality as agreement of
  draw means and stds within sampling noise.

## What was built

- `src/easyscience/_fast/iminuit_engine.py`: `IminuitLeastSquares`,
  `IminuitFitter`, `IminuitMultiFitter`. Optional
  `engine_kwargs={'jacobian': g}` with `g(p) -> (N, n)` (it takes no
  `x`: `Fitter` hands the engine a dummy index array and injects the
  real x only into the model; found when an `x`-taking callback produced
  a wrong gradient).
- `src/easyscience/_fast/bumps_engine.py`: `FastBumps`,
  `FastDreamSampler`, `FastBumpsFitter` (borrow
  `FastLMFit._generate_fit_function`).
- `benchmarks/harness/engines_fg.py` (runner), tests
  `tests/unit/fast/test_iminuit_engine.py` (7), `test_bumps_engine.py`
  (6), `benchmarks/tests/test_engines_fg.py` (4: analytic Jacobians
  against finite differences).
- `iminuit 2.33.0` added to the `fast-spike` pixi feature only.

## Measured before designing G

- BUMPS `lm` is BUMPS' own pure-Python MINPACK port: on synthetic-100
  its QR step (`qrfac`) is 0.15 s of a 0.31 s fit; the model is about
  0.09 s.
- Warm DREAM on `gaussian`: 5130 evaluations in 0.41 s (about 80 us
  each); about 90% inside BUMPS' `nllf`, a third of that the model.
- DREAM compiles numba kernels on first use (about 8 s of a 10.6 s first
  run); the benchmark discards a warm-up run.

## Results: fits (median seconds; speed-up over stock lmfit; every row equal to stock lmfit at chi2 rtol 1e-4, values rtol 1e-3)

| workload (n)   | lmfit stock | lmfit fast | scipy engine | iminuit numeric | iminuit analytic | BUMPS lm stock -> fast |
| -------------- | ----------- | ---------- | ------------ | --------------- | ---------------- | ---------------------- |
| quadratic (3)  | 1.9 ms      | 0.98x      | 2.18x        | 1.18x           | 1.21x            | 1.8 -> 2.0 ms          |
| gaussian (3)   | 3.0 ms      | 1.01x      | 1.57x        | 1.54x           | 1.59x            | 4.9 -> 5.2 ms          |
| synthetic-10   | 6.4 ms      | 1.24x      | 2.79x        | 0.93x           | 1.05x            | 5.8 -> 5.7 ms          |
| synthetic-100  | 0.129 s     | 1.18x      | 3.32x        | 0.27x           | 0.28x            | 0.237 -> 0.191 s       |
| synthetic-1000 | 19.1 s      | 1.16x      | 5.10x        | skipped         | 0.12x (165 s)    | 23.1 -> 20.7 s         |

Timings under 10 ms have spreads of 4%-80%; read them as ordering, not
ratios.

**F verdict: criterion not met anywhere.** iminuit is never faster than
the scipy engine: slower on 3 of 5 workloads, a tie on `gaussian` (1.54x
vs 1.57x), and far slower from 100 parameters (0.08x of scipy at 100).
**The analytic gradient does not help**: 0.28x at 100 parameters and
0.12x at 1000 (165 s), with 6144 and 3620 cost calls. The cost is
MIGRAD's quasi-Newton iterations (thousands of them, each with O(n^2)
work inside Minuit), not the number of model evaluations, so a fast
`ParameterArray` cannot repair the many-parameter weakness. Errors:
iminuit's agree with lmfit's to 1e-6 on the linear models; on `gaussian`
they differ by 5% (HESSE's Hessian against lmfit's Gauss-Newton J^T J,
expected for a nonlinear model).

**G fit verdict: no useful speed-up.** The fast function gives exactly
the stock chi2 and evaluation counts for `lm`, `newton` and `amoeba`
(e.g. quadratic + newton: 22.7616, 68 evaluations, both) but the time
changes are within noise except at 100 parameters (1.24x; first-run
spread of the stock side was 30%) and 1000 (1.11x, spreads 1%-3%, small
but outside the noise). BUMPS `lm` itself is slower than stock lmfit at
100 and 1000 parameters (0.54x, 0.83x) because of its Python QR step,
and 3x-5x slower than the scipy engine. BUMPS' errors differ from
lmfit's by 0.3%-100% (it does not use the same covariance scaling);
reported, not gated.

## Results: DREAM (5000 samples, burn 200, three repeats after a discarded warm-up)

| workload      | stock   | fast    | speed-up                                   | draws agree?                                                    |
| ------------- | ------- | ------- | ------------------------------------------ | --------------------------------------------------------------- |
| quadratic (3) | 0.406 s | 0.425 s | 0.96x (spreads 5%, 10%: indistinguishable) | yes within 0.25 sigma (parameter order differs between engines) |
| gaussian (3)  | 0.463 s | 0.473 s | 0.98x (spreads 1%)                         | yes within 0.1 sigma                                            |
| synthetic-10  | 1.805 s | 1.333 s | **1.35x** (spreads 1%)                     | yes within 0.3 sigma                                            |

**G sampler verdict:** a 1.35x gain on the 10-parameter linear model,
none on the 3-parameter models. The remaining cost is BUMPS' own
parameter/`Curve` machinery; bypassing it with a custom problem object
is the next step, unmeasured. Limit: engine-level only — `Sampler`
(`fitting/sampler.py:593`) builds the stock `DreamSampler`, so users of
the public API do not get this.

## Rerun after the review fixes (same settings, same machine)

Every engine was 5%-40% slower in absolute time than in the first run,
stock lmfit included (cause not identified: unverified; other processes
were running), so compare ratios, not seconds. Equality: all 38 fit rows
equal to stock lmfit again, evaluation counts identical to the first
run. Ratios against stock lmfit: scipy engine 1.2x-5.9x (first run
1.6x-5.1x); iminuit numeric 0.29x at 100 parameters (first 0.27x);
iminuit analytic 0.11x at 1000 parameters (first 0.12x); BUMPS lm fast
vs stock 0.96x-1.08x at 100 (first 1.24x, spreads 3%-30%: not a stable
gain) and 0.9x at 1000 (first 1.11x). DREAM: synthetic-10 1.34x (first
1.35x), quadratic and gaussian 1.0x. The bound change (no error for a
parameter at a bound) was made after the `fit` process started; none of
these workloads ends at a bound. **The BUMPS-fit gain at 100-1000
parameters is not reproducible, so read it as none.**

## Limits

One machine, one CPU pinned, three repeats, small workloads (the sub-10
ms rows are noisy), 1000-parameter iminuit numeric not run, `amoeba`
above 10 parameters not run, DREAM equality is statistical (stochastic
algorithm), multi-dataset engines untested (`IminuitMultiFitter` has no
test; see the review). `pixi run check` NOT RUN (project rule).

## Recommendation (for the developer to decide)

- **iminuit: do not add it as a fit engine.** The scipy engine is faster
  at every size measured and gives the same results; analytic gradients
  do not change that. Worth keeping iminuit only if its profile/MINOS
  error tools are wanted, as a separate feature.
- **BUMPS fits: do not optimise further**; use the scipy engine for
  least squares. BUMPS stays for its other methods and DREAM.
- **DREAM: small gain (1.35x at best so far).** Decide after the
  bypass-the-Curve variant is measured.
