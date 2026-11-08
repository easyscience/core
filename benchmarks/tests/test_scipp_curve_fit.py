from benchmarks.harness.scipp_curve_fit import measure


def test_all_drivers_agree_on_a_tiny_problem():
    rows = measure(n_q=3, repeats=1, workers=2)  # raises if any driver's fitted values differ (rtol 1e-3)
    assert len(rows) == 5 and all(r['median_s'] > 0 for r in rows.values())
