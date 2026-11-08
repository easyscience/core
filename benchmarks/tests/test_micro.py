from benchmarks.harness.micro import run_micro

KEYS = {
    'float_add', 'scalar_value_set', 'parameter_value_set', 'parameter_add', 'parameter_mul',
    'set_1000_params', 'read_1000_values', 'read_1000_mins', 'easybase_init',
    'descriptor_array_init_1000',
}


def test_run_micro_keys():
    out = run_micro(n=20)
    assert KEYS <= set(out)
    assert all(isinstance(v, float) and v > 0 for v in out.values())
