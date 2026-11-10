# Test I — thread-level parallelism (stdlib pool, then Dask) for fitting (design, revision 1)

Status: design only; no code, nothing installed. Dask is not in any pixi
environment (checked 2026-11-08, `fast-spike-env` and
`sampling-spike-env`: dask, distributed, loky missing). It is needed
only if the stdlib pool wins (see step 3), so no install is requested
now. Origin and background: `SPEC.md` §13.2 (a Scipp developer's note
that GIL-releasing Scipp functions let Dask's threaded scheduler speed
up trivially parallel steps).

## Questions

(a) Many independent fits (one per Q): does running them in threads beat
the serial loop? (b) One fit's finite-difference Jacobian: do threads
over its n columns beat scipy's built-in finite differences?

## Success criteria (from SPEC §13.2, fixed before any number)

A variant **passes** if it is >= 1.5x faster than the serial run at
equal results (chi2 rtol 1e-6, values rtol 1e-4):

- (a) at 40 and 400 independent fits of
  `benchmarks/harness/scipp_curve_fit.py` (160 energy points, 3 free
  parameters each);
- (b) on the Gaussian-sum cells of Test D where the model call dominates
  the fit (share >= 0.8 there). Dask passes only if it beats the stdlib
  pool by >= 1.2x as well (otherwise it adds a dependency for nothing).

## Design

1. **GIL release measured, not assumed.** For every model form, time N
   bare model calls on 1, 2, 4, 6, 12 threads (a `ThreadPoolExecutor`,
   process pinned with `sched_setaffinity` as in Test D); scaling ~
   thread count means the call releases the GIL. Forms: NumPy (small and
   large arrays), numba `nogil`, Cython `nogil`, Scipp ops. Result table
   = the explanation for (a) and (b).
2. **(a) Independent fits.** Drivers, all on the same data from
   `make_data`: serial loop of the native-engine fit;
   `ThreadPoolExecutor(w)` over bare `scipy.optimize.least_squares`
   calls on native functions (w = 2, 4, 6, 12); the same pool over
   prebuilt `ScipyFitter.fit` calls (fitters built serially because the
   global object registry is shared, `fit` then runs in threads);
   `scipp.curve_fit(workers=4)` for reference (processes, ~1.2 s
   start-up). Pool over `fit` is a safety question as much as a speed
   one: it is reported as "unsafe" if the races probe finds corrupted
   results or exceptions.
3. **Dask, only if a pool variant passes.** `dask.delayed` over the same
   tasks with the threaded scheduler, then `dask.bag`; the install is
   requested at that point.
4. **(b) Threaded Jacobian.** `least_squares(jac=callable)` where the
   callable evaluates the n forward-difference columns in a pool (numba
   `nogil` and Cython `nogil` forms, Test D's Gaussian-sum cells at n =
   10, 100). Compare with the built-in finite differences and with Test
   D's OpenMP-inside-the-kernel forms (threads on top of OpenMP
   oversubscribe 12 CPUs; measured at 1 OpenMP thread and at 12, not
   assumed).
5. **Races.** Extend `benchmarks/harness/races.py` with the pool case: N
   concurrent fits on private `ParameterArray`s must equal the serial
   results bit for bit; a shared `Parameter` case documents the
   unit-race known from the earlier probe.

## Expected limits (stated in advance, not results)

Python parts of each evaluation hold the GIL, so threads help only when
the compiled call dominates; fits of 160-point models are Python-bound
and may not scale at all. Run on wall power, `performance` profile,
threads pinned, after the other tests are built (Test I competes with D
for the same 12 CPUs, so it is not run concurrently with any other
timing job).

## Build order

1. `benchmarks/harness/threads_i.py`: GIL-scaling probe (step 1) with
   tests (a GIL-bound pure-Python function must not scale; a
   `time.sleep` function must scale).
2. Drivers for (a) with an equality test against the serial results
   (small n).
3. (b) threaded Jacobian with a test that its columns equal scipy's
   forward differences.
4. Races extension. Then the measured run (after the other tests, or
   when the user says so).

## Build status (2026-11-09): built and tested, NOT yet measured

- `benchmarks/harness/threads_i.py`: GIL-scaling probe
  (`python -m benchmarks.harness.threads_i out.jsonl`); forms: NumPy
  small and 1e6-point, numba with and without `nogil`, Cython exact.
- `benchmarks/harness/independent_fits_i.py`: (a) drivers `bare` and
  `prebuilt` with 1 worker (serial) and a pool;
  `python -m benchmarks.harness.independent_fits_i out.jsonl`.
- `benchmarks/harness/threaded_jacobian_i.py`: (b) threaded 2-point
  Jacobian with scipy's step; the fit equals scipy's built-in 2-point
  fit in `nfev`, chi2 and values (test);
  `python -m benchmarks.harness.threaded_jacobian_i out.jsonl`.
- `benchmarks/harness/races.py`: `pool_fit_probe` (pool against serial
  with a 1 microsecond switch interval).
- 23 tests (`test_threads_i`, `test_independent_fits_i`,
  `test_threaded_jacobian_i`, `test_races`) pass in `fast-spike-env`.
- Dask is not built: it is added only if a stdlib-pool variant passes
  (install to be requested then).
- Measured run: part of the full re-run on wall power, after all tests
  are built and optimised.
