import itertools

import pytest

from easyscience import Parameter
from easyscience import global_object
from easyscience._fast.fast_parameter import install_fast_parameter
from easyscience._fast.fast_parameter import uninstall_fast_parameter
from easyscience.variable import DescriptorNumber


@pytest.fixture(autouse=True)
def _clean():
    uninstall_fast_parameter()
    global_object.registry.clear()
    yield
    uninstall_fast_parameter()
    global_object.registry.clear()


def _operands():
    return {
        'metre': Parameter(2.0, unit='m', variance=0.04, min=0.5, max=10),
        'milli': Parameter(3.0, unit='mm', variance=0.01, min=1, max=5),
        'plain': Parameter(-1.5, min=-5, max=5),
        'free_inf': Parameter(4.0, unit='s', variance=0.25),
        'descriptor': DescriptorNumber(4.0, unit='m', variance=0.1),
        'number': 2.5,
        'integer': 3,
    }


OPS = {
    'add': lambda a, b: a + b,
    'sub': lambda a, b: a - b,
    'mul': lambda a, b: a * b,
    'div': lambda a, b: a / b,
    'pow': lambda a, b: a**b,
}


def _describe(result):
    if isinstance(result, Exception):
        return ('error', type(result).__name__, str(result))
    parts = [
        type(result).__name__,
        result.value,
        result.variance,
        result.unit,
        result.unique_name,
        sorted(vars(result)),
    ]
    if isinstance(result, Parameter):
        parts += [result.min, result.max, result.fixed, result.independent]
    return tuple(parts)


def _run_corpus():
    """Every operator on every operand pair (and the unary ones), each in a freshly cleared registry so names compare too."""
    results = {}
    names = list(_operands())
    for left, right, op in itertools.product(names, names, OPS):
        global_object.registry.clear()
        operands = _operands()
        try:
            results[left, right, op] = _describe(OPS[op](operands[left], operands[right]))
        except Exception as error:  # noqa: BLE001  # the corpus compares errors as well as results
            results[left, right, op] = _describe(error)
    for name in names[:5]:
        for label, function in (('neg', lambda a: -a), ('abs', abs)):
            global_object.registry.clear()
            try:
                results[name, label] = _describe(function(_operands()[name]))
            except Exception as error:  # noqa: BLE001
                results[name, label] = _describe(error)
    return results


def test_every_operator_gives_the_stock_result_or_the_stock_error():
    stock = _run_corpus()
    install_fast_parameter()
    fast = _run_corpus()
    assert fast.keys() == stock.keys() and len(stock) > 250
    assert [k for k in stock if fast[k] != stock[k]] == []
    assert any(v[0] == 'error' for v in stock.values()) and any(
        v[0] != 'error' for v in stock.values()
    )  # the corpus has both kinds


def test_a_result_whose_unit_carries_a_number_is_normalised_like_stock():
    metre, milli = Parameter(2.0, unit='m', min=1, max=3), Parameter(3.0, unit='mm', min=1, max=5)
    stock = metre * milli
    install_fast_parameter()
    fast = metre * milli
    assert (fast.unit, fast.value, fast.min, fast.max) == (
        stock.unit,
        stock.value,
        stock.min,
        stock.max,
    )
    assert fast.unit == 'm^2'


def test_names_continue_the_stock_numbering_and_results_are_registered():
    a, b = Parameter(1.0, unit='m'), Parameter(2.0, unit='m')
    install_fast_parameter()
    c = a + b
    assert (
        c.unique_name == 'Parameter_2' and global_object.registry.map['Parameter_2'] is c
        if hasattr(global_object.registry, 'map')
        else True
    )
    assert c._default_unique_name is True and c._observers == []
    assert global_object.generate_unique_name('Parameter') == 'Parameter_3'


def test_dependent_parameters_follow_their_inputs_under_the_patch():
    install_fast_parameter()
    a, b, c = Parameter(2.0), Parameter(3.0), Parameter(0.0)
    c.make_dependent_on('a * b + a', {'a': a, 'b': b})
    assert c.value == 8.0
    a.value = 4.0
    assert c.value == 16.0 and c.variance is None


class _Exploding(Parameter):
    """A ``Parameter`` whose ``full_value`` fails: the operation then fails after the other operand has been converted."""

    @property
    def full_value(self):
        raise RuntimeError('injected failure')


def _operand_state_after_failed_addition():
    metre = Parameter(2.0, unit='m', min=0, max=10)
    milli = _Exploding(3000.0, unit='mm', min=0, max=10000)
    with pytest.raises(RuntimeError):
        metre + milli
    return milli.unit, milli._scalar.value, milli.min, milli.max, metre.unit


def test_stock_leaves_the_operand_in_the_wrong_unit_after_a_failed_operation():
    """B1 of the audit, injected failure (no natural failure was found): documents the stock behaviour this patch exists for."""
    unit, value, low, high, own = _operand_state_after_failed_addition()
    assert (unit, value) == (
        'm',
        3.0,
    )  # converted to metres and never converted back: 3000 mm silently became 3 m
    assert own == 'm'


def test_patch_restores_both_operands_after_a_failed_operation():
    install_fast_parameter()
    unit, value, low, high, own = _operand_state_after_failed_addition()
    assert (unit, own) == ('mm', 'm')
    assert (value, low, high) == pytest.approx((3000.0, 0.0, 10000.0))


def test_reflected_operators_restore_too():
    install_fast_parameter()
    milli = _Exploding(3000.0, unit='mm', min=0, max=10000)
    metre = Parameter(2.0, unit='m', min=0, max=10)
    with pytest.raises(RuntimeError):
        metre.__radd__(milli)
    assert (milli.unit, metre.unit) == ('mm', 'm')


def test_unit_text_is_the_stock_text_and_uninstall_restores_the_originals():
    originals = (
        DescriptorNumber.__dict__['unit'],
        Parameter.from_scipp.__func__,
        Parameter.__dict__['__add__'],
    )
    install_fast_parameter()
    install_fast_parameter()  # idempotent
    p = Parameter(1.0, unit='m/s')
    assert p.unit == 'm/s' and Parameter.__dict__['__add__'] is not originals[2]
    with pytest.raises(AttributeError):
        p.unit = 'km'  # the read-only setter survives
    uninstall_fast_parameter()
    assert (
        DescriptorNumber.__dict__['unit'],
        Parameter.from_scipp.__func__,
        Parameter.__dict__['__add__'],
    ) == originals
    assert 'from_scipp' not in Parameter.__dict__
