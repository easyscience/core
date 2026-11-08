from benchmarks.harness.registry_scaling import measure


def test_measure_reports_each_size():
    rows = measure(sizes=(0, 50), number=5)
    assert [r['live_objects'] for r in rows] == [0, 50]
    assert {'a_plus_b_us', 'easybase_us', 'parameter_us'} <= set(rows[0])
