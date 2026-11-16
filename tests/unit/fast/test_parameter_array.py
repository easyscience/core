# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

from easyscience import global_object
from easyscience._fast.parameter_array import ParameterArray


@pytest.fixture(autouse=True)
def clear():
    global_object.registry.clear()
    yield
    global_object.registry.clear()


def make(n=3, **kwargs):
    kwargs.setdefault('min', 0.0)
    kwargs.setdefault('max', 10.0)
    return ParameterArray(np.linspace(1.0, 2.0, n), **kwargs)


# --- views (spec section 4) -------------------------------------------------------------------
def test_values_is_view():
    a = make()
    assert np.shares_memory(a.values, a.full_value.values)


def test_variances_is_view_or_none():
    assert make().variances is None
    a = make(variance=np.ones(3))
    assert np.shares_memory(a.variances, a.full_value.variances)


def test_mins_maxs_are_float64_contiguous_and_stable():
    a = make()
    for arr in (a.mins, a.maxs):
        assert arr.dtype == np.float64 and arr.flags.c_contiguous
    assert a.mins is a.mins and a.maxs is a.maxs


def test_scalar_bounds_broadcast_and_array_bounds_kept():
    a = ParameterArray([1.0, 2.0], min=[0.0, 1.0], max=5.0)
    np.testing.assert_array_equal(a.mins, [0.0, 1.0])
    np.testing.assert_array_equal(a.maxs, [5.0, 5.0])


# --- set_values -------------------------------------------------------------------------------
def test_set_values_clamps_in_place():
    a = ParameterArray([1.0, 2.0, 3.0], min=0.0, max=10.0)
    before = a.values
    a.set_values(np.array([-5.0, 5.0, 50.0]))
    np.testing.assert_array_equal(a.values, [0.0, 5.0, 10.0])
    assert np.shares_memory(before, a.values)


def test_set_values_shape_error():
    with pytest.raises(ValueError):
        make().set_values(np.zeros(4))


# --- no arithmetic ----------------------------------------------------------------------------
@pytest.mark.parametrize('operation', [lambda a: a + 1, lambda a: a * a, lambda a: -a])
def test_no_arithmetic(operation):
    with pytest.raises(TypeError):
        operation(make())


# --- Review Focus 3: bounds validation mirrors Parameter.__init__ -----------------------------
@pytest.mark.parametrize(
    'value, low, high',
    [([1.0], 2.0, 5.0), ([6.0], 2.0, 5.0), ([2.0], 2.0, 2.0), ([2.0], 5.0, 1.0), ([], 5.0, 1.0)],
    ids=['below-min', 'above-max', 'min-equals-max', 'min-above-max', 'empty-min-above-max'],
)
def test_bounds_validation(value, low, high):
    with pytest.raises(ValueError):
        ParameterArray(value, min=low, max=high)


def test_bounds_shape_mismatch_raises():
    with pytest.raises(ValueError):
        ParameterArray([1.0, 2.0], min=[0.0, 0.0, 0.0])


# --- Review Focus 1: empty array --------------------------------------------------------------
def test_empty_array():
    a = ParameterArray([])
    a.set_values(np.array([]))
    assert a.values.shape == (0,)


# --- Review Focus 2: NaN and inf --------------------------------------------------------------
def test_set_values_nan_passes_through():
    a = make(2)
    a.set_values(np.array([np.nan, 3.0]))
    assert np.isnan(a.values[0]) and a.values[1] == 3.0


def test_set_values_inf_clamps():
    a = make(2)
    a.set_values(np.array([np.inf, -np.inf]))
    np.testing.assert_array_equal(a.values, [10.0, 0.0])


# --- Review Focus 4: raw view bypasses clamping -----------------------------------------------
def test_raw_view_write_is_not_clamped():
    a = make()
    a.values[0] = 1e9
    assert a.values[0] == 1e9


# --- Review Focus 5: unit is fixed once bounds exist ------------------------------------------
def test_convert_unit_after_construction_raises():
    a = ParameterArray([1.0, 2.0], unit='m', min=0.0, max=5.0)
    with pytest.raises(AttributeError):
        a.convert_unit('mm')


def test_unit_with_prefix_number_still_constructs():
    assert ParameterArray([1.0], unit='100m').unit == 'm'


# --- serialisation, names, free mask, shape ---------------------------------------------------
def test_to_dict_keeps_bounds_and_round_trips():
    a = ParameterArray(
        [1.0, 2.0], min=[0.0, 1.0], max=[5.0, 6.0], free=[True, False], names=['a', 'b']
    )
    d = a.to_dict()
    assert {'min', 'max', 'free', 'names'} <= set(d)
    b = ParameterArray.from_dict(a.to_dict(skip=['unique_name']))  # as __copy__ does
    np.testing.assert_array_equal(b.mins, a.mins)
    np.testing.assert_array_equal(b.maxs, a.maxs)
    np.testing.assert_array_equal(b.free, a.free)
    assert b.names == a.names


def test_names_default_and_length_check():
    assert make(2).names == ('p0', 'p1')
    with pytest.raises(ValueError):
        make(2, names=['only-one'])


def test_free_defaults_to_all_true():
    assert make(3).free.dtype == bool and make(3).free.all()


def test_non_1d_rejected():
    with pytest.raises(ValueError):
        ParameterArray(np.zeros((2, 2)))


def test_copy_keeps_bounds_and_gets_its_own_name():
    import copy

    a = ParameterArray([1.0, 2.0], min=[0.0, 1.0], max=[5.0, 6.0], names=['a', 'b'])
    b = copy.copy(a)
    np.testing.assert_array_equal(b.mins, a.mins)
    assert b.names == a.names and b.unique_name != a.unique_name


# --- review fix pass ----------------------------------------------------------------------------
@pytest.mark.parametrize('bound', ['min', 'max'])
def test_none_bound_rejected(bound):
    with pytest.raises(TypeError):
        ParameterArray([1.0], **{bound: None})


@pytest.mark.parametrize('bound', ['min', 'max'])
def test_nan_bound_rejected(bound):
    with pytest.raises(ValueError):
        ParameterArray([1.0, 2.0], **{bound: [np.nan, 5.0] if bound == 'max' else [0.0, np.nan]})


def test_prefixed_unit_scales_bounds_like_parameter():
    from easyscience import Parameter

    reference = Parameter(1.0, unit='100m', min=0, max=2)
    a = ParameterArray([1.0], unit='100m', min=0, max=2)
    assert a.unit == reference.unit == 'm'
    np.testing.assert_allclose(a.values, [reference.value])
    np.testing.assert_allclose(a.maxs, [reference.max])
    np.testing.assert_allclose(a.mins, [reference.min])


def test_unit_scale_keeps_infinite_default_bounds():
    a = ParameterArray([1.0], unit='100m')
    assert a.mins[0] == -np.inf and a.maxs[0] == np.inf


def test_to_dict_does_not_alias_internal_arrays():
    a = make(2)
    d = a.to_dict()
    for key in ('min', 'max', 'free', 'value'):
        assert not np.shares_memory(
            d[key],
            getattr(a, {'min': 'mins', 'max': 'maxs', 'free': 'free', 'value': 'values'}[key]),
        )


def test_set_values_leaves_fixed_elements_untouched():
    a = ParameterArray([1.0, 2.0, 3.0], min=0.0, max=10.0, free=[True, False, True])
    a.set_values(np.array([5.0, 9.0, 20.0]))
    np.testing.assert_array_equal(a.values, [5.0, 2.0, 10.0])


def test_set_values_all_fixed_changes_nothing():
    a = ParameterArray([1.0, 2.0], free=False)
    a.set_values(np.array([7.0, 8.0]))
    np.testing.assert_array_equal(a.values, [1.0, 2.0])


# --- Scipp functions on the underlying Variable (user note: add, multiply, pow, isclose, stddevs, ...) ----------------
def _with_variance():
    return ParameterArray([1.0, 2.0, 3.0], unit='m', variance=[0.1, 0.1, 0.1], min=0.0, max=10.0)


def test_scipp_functions_propagate_units_and_variances():
    import scipp as sc

    a, fv = _with_variance(), _with_variance().full_value
    other = sc.array(dims=fv.dims, values=[1.0, 1.0, 1.0], variances=[0.2] * 3, unit='m')
    np.testing.assert_allclose(sc.add(fv, other).variances, [0.3] * 3)
    np.testing.assert_allclose(sc.subtract(fv, other).values, [0.0, 1.0, 2.0])
    product = sc.multiply(fv, other)
    assert product.unit == 'm^2'
    np.testing.assert_allclose(product.values, [1.0, 2.0, 3.0])
    assert sc.divide(fv, other).unit == 'dimensionless'
    np.testing.assert_allclose(sc.pow(fv, 2).values, [1.0, 4.0, 9.0])
    np.testing.assert_allclose(sc.pow(fv, 2).variances, [0.4, 1.6, 3.6])  # (2 x)^2 var
    np.testing.assert_allclose(sc.negative(fv).values, [-1.0, -2.0, -3.0])
    np.testing.assert_allclose(sc.stddevs(fv).values, np.sqrt([0.1] * 3))
    assert a.full_value is a.full_value  # the live variable, not a copy


def test_scipp_functions_do_not_change_the_parameter_array():
    import scipp as sc

    a = _with_variance()
    before = (a.values.copy(), a.variances.copy())
    sc.add(a.full_value, a.full_value)
    sc.multiply(a.full_value, a.full_value)
    sc.negative(a.full_value)
    np.testing.assert_array_equal(a.values, before[0])
    np.testing.assert_array_equal(a.variances, before[1])


def test_same_operand_variance_is_correlated_like_parameter():
    """x - x = 0 and x * x has variance 4 x^2 var (scipp detects the same object), as for scalar Parameters."""
    import scipp as sc

    fv = _with_variance().full_value
    np.testing.assert_array_equal(sc.subtract(fv, fv).variances, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(sc.multiply(fv, fv).variances, 4 * fv.values**2 * 0.1)


def test_isclose_and_allclose_work_on_values():
    import scipp as sc

    a = _with_variance()
    other = sc.array(dims=a.full_value.dims, values=[1.0, 2.5, 3.0], unit='m')
    tolerance = sc.scalar(0.1, unit='m')
    np.testing.assert_array_equal(
        sc.isclose(a.full_value, other, rtol=sc.scalar(0.0), atol=tolerance).values,
        [True, False, True],
    )


def test_in_place_scipp_operator_on_full_value_bypasses_bounds():
    """HAZARD (documented): full_value is live, so `fv += 100` changes the array past its max of 10."""
    a = _with_variance()
    fv = a.full_value
    import scipp as sc

    fv += sc.scalar(100.0, unit='m')
    assert a.values.max() > 10.0


def test_from_dict_round_trip_while_the_original_is_alive():
    a = ParameterArray([1.0, 2.0], min=0.0, max=5.0)
    b = ParameterArray.from_dict(a.to_dict())
    assert b.unique_name != a.unique_name
    np.testing.assert_array_equal(b.values, a.values)
    np.testing.assert_array_equal(b.maxs, a.maxs)


@pytest.mark.parametrize('bad', [[1e9], [-1.0], [np.nan]])
def test_value_setter_refuses_values_outside_the_bounds_and_nan(bad):
    p = ParameterArray([1.0], min=0.0, max=2.0)
    with pytest.raises(ValueError):
        p.value = bad
    assert p.values[0] == 1.0


def test_value_setter_accepts_values_inside_the_bounds():
    p = ParameterArray([1.0], min=0.0, max=2.0)
    p.value = [1.5]
    assert p.values[0] == 1.5


@pytest.mark.parametrize('name', ['mins', 'maxs', 'free'])
def test_bounds_and_free_mask_cannot_be_written_through_the_properties(name):
    p = ParameterArray([1.0], min=0.0, max=2.0)
    with pytest.raises(ValueError, match='read-only'):
        getattr(p, name)[0] = 1
