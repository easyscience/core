# Test H — sampling backends: PyMC and Dynesty against the current BUMPS DREAM sampler (design, revision 1)

Status: design only. Nothing installed (`pymc`, `dynesty`, `arviz`,
`emcee` are all missing from `fast-spike-env`); no code written. Order
set by the developer (2026-11-08): F+G, then **H** ("core requirement
for science"), then I.

## Question

EasyScience samples posteriors with BUMPS DREAM (`Sampler` ->
`DreamSampler`). Do PyMC or Dynesty give the same posterior **at lower
cost**, measured as time (and model evaluations) to reach a fixed
accuracy, not time per run? Different problem class from F and G
(posteriors, not point estimates), so the unit of comparison is
**accuracy per second**.

## Why the workloads are chosen this way

The accuracy target needs a known answer. A linear model with Gaussian
noise and a flat prior inside the bounds has an **exact Gaussian
posterior** (mean and covariance from the normal equations, truncated by
the bounds, which sit far from the mass). So:

- `quadratic` (3 parameters, linear in them) and `synthetic-10` (10
  parameters, linear): exact reference.
- `gaussian` (3 parameters, nonlinear): no closed form; reference = a
  long Dynesty run with a stated tolerance, cross-checked against a grid
  of the posterior (3 parameters make that cheap). Reported as
  "reference by long run", weaker than the other two. Prior: uniform on
  the EasyScience bounds, the same in every backend (Dynesty's prior
  transform is exactly this; PyMC `Uniform`; DREAM uses the bounds).
  Parameters with infinite bounds are out of scope for Dynesty (needs a
  finite box); stated as a limit.

## Candidates

1. `dream_stock`: today's `DreamSampler`. 2. `dream_fast`:
   `FastDreamSampler` (Test G; 1.34x on 10 parameters).
2. **Dynesty** (nested sampling, `NestedSampler` static,
   `sample='auto'`, which picks the move by dimension; also returns the
   evidence, which DREAM cannot).
3. **PyMC**, gradient-free step only (`DEMetropolisZ`, the DREAM
   relative), the model wrapped as a black box (`pytensor` `Op` around
   the native function). **NUTS is out of scope for generic EasyScience
   models**: it needs the model as a `pytensor` graph; an EasyScience
   fit function is arbitrary NumPy. A NUTS row would apply only to
   hand-written models (and the two linear workloads could show it as an
   upper bound); stated, not hidden.

## Metrics (one row per backend x workload x repeat)

- Accuracy: `|mean_est - mean_exact| / sigma_exact` (max over
  parameters) and `std_est / std_exact` (min and max over parameters).
- Cost: wall seconds (after a discarded warm-up run: numba/pytensor
  compile), model evaluations (a wrapper counts calls).
- Efficiency (planned, NOT reported in the results: the criterion is
  time to accuracy; Dynesty's Kish ESS and the MCMC ESS are different
  quantities and not comparable): effective sample size (ESS) per
  second. ESS from our own autocorrelation estimator (Geyer initial
  positive sequence, a small tested function; no `arviz`) for chain
  samplers; Kish ESS `(sum w)^2 / sum w^2` for Dynesty weights.
- Dynesty only: log-evidence with its error (reported, no counterpart to
  compare).
- System state and threads recorded in every row, process pinned to one
  CPU (`taskset -c 0`), same as F and G.

## Success criteria (before any number is read)

A backend **passes** on a workload if, at accuracy
`max |mean error| <= 0.1 sigma` and `0.9 <= std ratio <= 1.1`, its wall
time is **below half** of `dream_fast`'s, with the criterion met on at
least 2 of the 3 workloads. A backend that cannot reach the accuracy
within 10x the DREAM budget is recorded as "did not reach accuracy".
Backends are tuned once to a stated budget (live points or draws), not
per workload; the settings are in the plan before the run.
Recommendation rule: add a backend as a second `Sampler` engine only if
it passes and its input can be the native-vector function (no
`Parameter` writes in the loop).

## Risks to state in the result

Stochastic algorithms: three seeds per cell, report the spread. DREAM's
`samples/burn/thin` settings are tuned by hand, so the DREAM time at
"equal accuracy" depends on that tuning (the budget search is part of
the protocol: double the draws until the criterion is met). PyMC and
Dynesty are large new dependencies; they would live in `fast-spike` only
until an ADR decides.

## Build order (after the install is approved)

1. `benchmarks/harness/posterior_reference.py`: exact posterior for
   linear models + `ess` + accuracy metrics, tests first (analytic
   checks: iid normal samples give ESS about N, an AR(1) chain gives the
   known value).
2. Adapters: `dynesty_runner`, `pymc_runner` (black-box Op), each tested
   for the same log-likelihood as `DreamSampler`'s problem at random
   points.
3. Runner `benchmarks/harness/sampling_h.py`, a budget-search mode, then
   the measured run.

## Results (2026-11-08; one CPU via `taskset -c 0`, AC power, `performance` profile and governor, 3 seeds, budget doubled until 2 of 3 seeds meet the criterion)

Raw rows: `benchmarks/results/test-h-main.jsonl` (quadratic,
synthetic-10; the invalid first-run gaussian rows were removed from this
file, see Errors) and `benchmarks/results/test-h-gaussian.jsonl`
(gaussian, rerun). Median seconds to the criterion (mean within 0.1
sigma, std within 10%):

| Workload                               | dream_stock | dream_fast | dynesty                        | pymc (DEMetropolisZ) |
| -------------------------------------- | ----------- | ---------- | ------------------------------ | -------------------- |
| quadratic (3 par, exact reference)     | 0.37        | 0.37       | 0.55 (first rung: upper bound) | 0.66                 |
| synthetic-10 (10 par, exact reference) | 3.67        | 1.91       | 23.97                          | 3.51                 |
| gaussian (3 par, long-run reference)   | 0.61        | 0.48       | 0.81 (first rung: upper bound) | 0.69                 |

Gaussian reference: long DREAM and long Dynesty runs agree to 0.016
sigma in mean and std ratio 0.993–1.004.

**Criterion (under half of dream_fast's time on at least 2 of 3
workloads): no backend passes on any workload.** Dynesty is about 12x
slower than dream_fast at 10 parameters; PyMC about 1.8x slower.
dream_fast vs dream_stock: equal at 3 parameters; at 10 parameters 1.34x
at equal draws (16000 draws: 2.56 s against 1.91 s, the same as Test G).
The 3.67 s against 1.91 s in the table is not a speed ratio: dream_stock
met the criterion only at 32000 draws (1 of 3 seeds passed at 16000),
dream_fast at 16000, so the table mixes speed with the noise of the 2x
budget ladder. Dynesty also returns the evidence (logz), which DREAM
cannot; not compared here.

## Errors and limits

- First run's gaussian rows were invalid: `set_long_run_reference` did
  not normalise DREAM weights (reference std about 1e9 too large).
  Fixed, test added, gaussian rerun; only the rerun is used.
- Budget ladders are 2x steps and 3 seeds: differences under about 2x
  between dream_stock, dream_fast and pymc on 3 parameters are within
  the ladder resolution.
- Times include setup. PyMC builds and compiles its model inside the
  timed call: going from 500 to 1000 draws adds only 0.08 s, so about
  0.34 s of the 0.42 s at 500 draws is fixed. On the 3-parameter
  workloads that is most of PyMC's time. DREAM's setup (building the
  BUMPS problem) is smaller but also included; Dynesty has none.
- Quadratic and gaussian pass at the first rung for Dynesty, so its time
  there is an upper bound only.
- PyMC: gradient-free step only. NUTS (needs a pytensor graph) was not
  measured. PyMC and Dynesty give one chain here; no convergence
  diagnostics beyond the accuracy criterion.
- Only 3 and 10 parameters. Behaviour at 100+ parameters is unmeasured.
- Rerun on wall power with pinned threads in the final full re-run is
  still pending, as for all tests.

## Recommendation

Do not add PyMC or Dynesty as `Sampler` engines for speed. Keep BUMPS
DREAM. Dynesty is worth offering only if the evidence (model comparison)
is wanted, a different goal than this test measured.
