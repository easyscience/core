# WP6 local run, 2026-11-10 (overview)

Measured on the author's laptop, **not confirmed as the benchmarking machine**: AC power, `performance` governor before and after, `taskset -c 2`, 15 fits per side (repeats 5 x rounds 3), interleaved base/head subprocesses. Base: `develop` 5660552; head: `fast` ec45712 (A/A: develop vs develop). Equality gate: all runs exit 0 (no `ResultMismatch`). Raw lines: `WP6-local-run-2026-11-10.txt`. One run per cell: nothing here is final.

| config | workload | base median (s) | base spread | head median (s) | head spread | speedup | harness verdict |
|---|---|---|---|---|---|---|---|
| AA | qens-10 | 0.1765 | 0.0180 | 0.1805 | 0.0240 | 0.978x | indistinguishable |
| WP1 | qens-10 | 0.1777 | 0.0132 | 0.0607 | 0.2131 | 2.930x | indistinguishable |
| WP2 | qens-10 | 0.1858 | 0.0567 | 0.0489 | 0.0074 | 3.802x | head faster |
| WP2+5 | qens-10 | 0.1801 | 0.0141 | 0.0445 | 0.0087 | 4.046x | head faster |
| WP4 | qens-10 | 0.1829 | 0.0376 | 0.0399 | 0.0120 | 4.587x | head faster |
| AA | qens-40 | 1.4418 | 0.0748 | 1.4560 | 0.1202 | 0.990x | indistinguishable |
| WP1 | qens-40 | 1.4298 | 0.0866 | 0.5526 | 0.2448 | 2.587x | head faster |
| WP2 | qens-40 | 1.3979 | 0.0742 | 0.4562 | 0.0351 | 3.064x | head faster |
| WP2+5 | qens-40 | 1.4595 | 0.1236 | 0.4097 | 0.0164 | 3.562x | head faster |
| WP4 | qens-40 | 1.5287 | 0.1241 | 0.2452 | 0.0315 | 6.233x | head faster |
| AA | qens-qtb-40 | 4.9034 | 0.1509 | 4.9356 | 0.1803 | 0.993x | indistinguishable |
| WP1 | qens-qtb-40 | 4.9878 | 0.3021 | 1.6766 | 0.4618 | 2.975x | head faster |
| WP2 | qens-qtb-40 | 4.5488 | 0.4781 | 1.2683 | 0.0232 | 3.587x | head faster |
| WP2+5 | qens-qtb-40 | 4.4966 | 0.5823 | 1.2061 | 0.0160 | 3.728x | head faster |
| WP4 | qens-qtb-40 | 4.4798 | 0.0845 | 0.7309 | 0.0298 | 6.129x | head faster |

## Against the acceptance criteria

| WP | qens-10 | qens-40 | qens-qtb-40 | criterion |
|---|---|---|---|---|
| WP1 vs develop | 2.93x (verdict indistinguishable, head spread 0.2131 s) | 2.59x | 2.98x | >= 2.5x on qens-10/-40 |
| WP2 vs develop | 3.80x | 3.06x | 3.59x | >= 3x |
| WP5 over WP2 | 1.10x | 1.11x | 1.05x | +9 % / +13 % |
| WP4 over WP2 | 1.23x | 1.86x | 1.74x | 1.1x / 2.0x / 1.7x (qens-40 7 % short) |

## Combined (one run each, same conditions)

| path | qens-10 | qens-40 | qens-qtb-40 |
|---|---|---|---|
| native: WP2 + WP4 + WP5 | 5.15x | 8.45x | 6.60x |
| legacy: WP1 + WP5 | 3.22x (indistinguishable, spread 0.2308 s) | 2.87x | 3.10x |

## Where asteval time goes (qens-10, measured with cProfile, profiled times are inflated)

| | stock MultiFitter | LegacyFastMultiFitter |
|---|---|---|
| asteval calls per fit | 300 | 40 |
| time inside asteval | 0.352 s (86.9 % of the fit) | 0.045 s (30.9 % of a 0.144 s fit) |
| one dependent recompute | 384 us (setter + cascade) | 0.12 us (compiled AST), 0.13 us (SymPy lambdify) |

The 40 remaining calls are the write-back after convergence (20 value cascades + 20 error cascades through `_set_parameter_fit_result`), not the optimiser loop.
