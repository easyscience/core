# Test E: fast Parameter and DescriptorNumber (plan)

Spec section 2 note. Written before the code; status and results are
appended at the end.

## Question and success criterion (fixed before any code)

Creating a `Parameter`, or the temporary in `a + b`, costs O(live
objects): 421 us (`Parameter(0.0)`) and 424 us (`a + b`) with 1000 live
objects against 25 us / 45 us with 2 (RESULTS.md, registry scaling). Is
the name scan the cause, and how much of the cost is left once it is
removed?

Pass only if all hold:

1. **Same names as develop** for every sequence the tests cover: plain
   creation, numbers freed by garbage collection, explicitly named
   objects, renames, `registry.clear()`. (Not a looser "unique enough".)
2. **Creation no longer grows with live objects**: `Parameter(0.0)` and
   `a + b` at 4000 live objects within 1.5x of their cost at 2 live
   objects (measured with `registry_scaling`, fast names on).
3. **Fits unchanged**: A/B on the existing workloads still passes the
   equality gate; no workload slower beyond the noise band.
4. Decision rule for separate `FastParameter` / `FastDescriptorNumber`
   classes: only if, after the name fix, a profile of `Parameter(0.0)`
   and `a + b` at 2 live objects shows a remaining cost that a subclass
   can remove without changing behaviour. Otherwise the answer is "the
   fix is the name generator, not new classes".

## Design (step 1: names)

The scan is `GlobalObject.generate_unique_name`: it lists every registry
name with the prefix and takes max(number)+1 over the _live_ names.
Exact replacement: `FastObjectRegistry` (subclass of `ObjectRegistry`)
records every name that enters through `add` (explicit names, generated
names and renames all do) in a per-prefix max-heap of numbers; the
maximum live number is found by popping heap entries whose name is no
longer registered (garbage collected, discarded, cleared).
`install_fast_names()` swaps the registry and the method on the shared
singleton; `uninstall_fast_names()` restores them. The production form
of a win would be the same logic inside `global_object/` (a minor edit);
the install function lets the A/B harness switch it per run.

Known difference to stock, tested and documented: none intended. Edge:
stock removes _every_ `prefix_` occurrence inside a name before testing
for digits (`'A_A_3'`), the heap parses the last `_`-separated integer
after the prefix only.

## Status / results

(appended below)

## Results (2026-11-08)

Code: `src/easyscience/_fast/fast_names.py` (`FastObjectRegistry`,
`install_fast_names`, `uninstall_fast_names`), tests
`tests/unit/fast/test_fast_names.py` (4), harness flag `--fast-names`
(head tree only, via `EASYSCIENCE_FAST_NAMES=1`). Suite after the
change: 346 passed, 4 skipped.

1. **Same names as develop: met for the tested sequences.** Creation,
   numbers freed by garbage collection, an explicit `EasyBase_20`, a
   rename to `EasyBase_40`, a non-numeric suffix, and `registry.clear()`
   give identical names stock and fast. Not covered: names where stock's
   "strip every `prefix_`" quirk matters (`'A_A_3'`); the library does
   not create them.
2. **Creation cost (`registry_scaling`, us per call, one run each, extra
   live objects):**

| live  | `Parameter(0.0)` stock | fast | `a + b` stock | fast |
| ----- | ---------------------- | ---- | ------------- | ---- |
| 0     | 26.4                   | 16.6 | 43.4          | 27.5 |
| 1000  | 426.1                  | 24.2 | 443.7         | 41.0 |
| 4000  | 1119.9                 | 24.9 | 1607.9        | 42.1 |
| 16000 | 4471.7                 | 21.8 | 4454.1        | 36.3 |

Against the 0-live cost: `Parameter` 1.46x (1000) and 1.50x (4000);
`a + b` 1.49x and 1.53x. The strict "within 1.5x" is met for `Parameter`
and missed for `a + b` at 4000 by rounding. Beyond 1000 live objects the
cost is flat (24.2 -> 21.8 us), so the O(live objects) growth is gone;
the step from 0 to 1000 is not explained (memory/GC effects are a
guess). 3. **Decision rule 4: no new classes.** Profile of
`Parameter(0.0)` with fast names: about a quarter of what remains is
three `scipp.scalar` calls (value, min, max); the rest is attribute and
type checks in `DescriptorNumber.__init__` / `Parameter.__init__`.
Dropping the scipp scalars needs a near-copy of `Parameter` (setters,
cascade and serialization use them) for roughly 7 of 17 us.
Recommendation: move the generator into `global_object/` as a minor
edit, no `FastParameter` / `FastDescriptorNumber`. 4. **Fits
(`--fast-names`, stock fitting, 3 rounds x 5 repeats; equality gate
passed on all four):**

| workload         | base (s) | head (s) | ratio | verdict           |
| ---------------- | -------- | -------- | ----- | ----------------- |
| synthetic-100    | 0.1786   | 0.2028   | 0.88x | indistinguishable |
| dependent-10x100 | 0.1434   | 0.1048   | 1.37x | indistinguishable |
| qens-10          | 0.2000   | 0.1546   | 1.29x | head faster       |
| multi-64         | 3.4606   | 3.3756   | 1.03x | indistinguishable |

The spreads are large this time (up to 0.18 s on a 0.18 s fit), so only
qens-10 separates. Likely reason, **not verified**: the stock cascade
creates temporary `Parameter`s per evaluation, so fits with dependents
benefit; plain fits create almost no objects and show nothing. The value
of this change is in model construction, which the fit timer excludes
(see the creation table), and in dependent-heavy fits.
