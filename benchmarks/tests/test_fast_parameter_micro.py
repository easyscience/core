import json

from benchmarks.harness import fast_parameter_micro
from easyscience import global_object
from easyscience._fast.fast_parameter import uninstall_fast_parameter


def test_measure_alternates_variants_reports_every_operation_and_leaves_the_stock_code_in_place(tmp_path, monkeypatch):
    uninstall_fast_parameter()
    global_object.registry.clear()
    monkeypatch.setattr(fast_parameter_micro, '_us', lambda function, number: (function(), 1.0)[1])  # run each once, "1 us"
    out = tmp_path / 'j.jsonl'
    fast_parameter_micro.measure(str(out), rounds=2, number=1)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    summaries = [r for r in rows if r['mode'] == 'summary']
    assert {r['operation'] for r in summaries} == set(fast_parameter_micro.operations())
    assert all(r['speedup'] == 1.0 for r in summaries)
    from easyscience import Parameter

    assert 'from_scipp' not in Parameter.__dict__  # uninstalled again
