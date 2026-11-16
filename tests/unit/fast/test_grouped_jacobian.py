# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from easyscience._fast.grouped_jacobian import column_groups
from easyscience._fast.grouped_jacobian import make_jacobian


def _uses(n_spectra, n_shared, extra_per_spectrum=0, shared_extra=0):
    """Columns: shared..., one scale per spectrum, optional per-spectrum extras, optional extra shared columns."""
    columns = [np.ones(n_spectra, bool) for _ in range(n_shared + shared_extra)]
    for _ in range(1 + extra_per_spectrum):
        columns += [np.eye(n_spectra, dtype=bool)[i] for i in range(n_spectra)]
    return np.array(columns).T


def test_scales_form_one_group_and_shared_parameters_one_each():
    groups = column_groups(_uses(4, 3))
    assert len(groups) == 4
    assert sorted(groups[-1].tolist()) == [3, 4, 5, 6]


def test_per_spectrum_background_adds_one_group_not_one_per_spectrum():
    # a background of spectrum i and its scale both act on spectrum i, so they cannot share a perturbation,
    # but all the backgrounds can: groups = shared + (per-spectrum parameters of one spectrum)
    groups = column_groups(_uses(4, 3, extra_per_spectrum=1))
    assert len(groups) == 5
    assert sorted(groups[-2].tolist()) == [3, 4, 5, 6] and sorted(groups[-1].tolist()) == [
        7,
        8,
        9,
        10,
    ]


def test_every_column_in_exactly_one_group_and_groups_are_disjoint():
    rng = np.random.default_rng(0)
    for _ in range(20):
        uses = rng.random((6, 9)) < 0.3
        uses[rng.integers(0, 6, 9), np.arange(9)] = True  # every column read by someone
        groups = column_groups(uses)
        flat = np.concatenate(groups)
        assert sorted(flat.tolist()) == list(range(9))
        for group in groups:
            assert (
                uses[:, group].sum(axis=1).max() <= 1
            )  # no spectrum read by two columns of one group


def test_all_false_column_raises():
    uses = _uses(3, 1)
    uses[:, 2] = False
    with pytest.raises(ValueError, match='read by no spectrum'):
        column_groups(uses)


def test_all_parameters_read_by_all_spectra_gives_one_group_per_parameter():
    assert len(column_groups(np.ones((3, 5), bool))) == 5


# --- make_jacobian ---
SIZES = [5, 5, 7, 6]
XS = [np.linspace(0.1, 1.0, n) for n in SIZES]


def _residual(p):
    """Spectrum i = p[3+i] * (p[0] x^2 + exp(-p[1] x)) + p[2]."""
    return np.concatenate([
        p[3 + i] * (p[0] * x**2 + np.exp(-p[1] * x)) + p[2] for i, x in enumerate(XS)
    ])


def _counting(function):
    def wrapped(p):
        wrapped.calls += 1
        return function(p)

    wrapped.calls = 0
    return wrapped


def test_grouped_equals_full_finite_difference():
    uses = _uses(4, 3)
    jac = make_jacobian(_residual, uses, SIZES)
    rng = np.random.default_rng(1)
    for _ in range(5):
        p = rng.uniform(0.5, 2.0, 7)
        np.testing.assert_allclose(
            jac(p), approx_derivative(_residual, p, method='2-point'), rtol=1e-6, atol=1e-9
        )


def test_calls_per_jacobian_are_groups_plus_one():
    uses = _uses(4, 3)
    residual = _counting(_residual)
    jac = make_jacobian(residual, uses, SIZES)
    p = np.full(7, 1.3)
    jac(p)
    assert residual.calls == len(column_groups(uses)) + 1
    residual.calls = 0
    jac.residual(p)  # the optimiser's own evaluation at p (cached: already computed above) ...
    jac(p)  # ... is reused: only the groups are called
    assert residual.calls == len(column_groups(uses))
    residual.calls = 0
    jac.residual(
        np.full(7, 1.4)
    )  # a new point: one call, then the Jacobian there costs only the groups
    jac(np.full(7, 1.4))
    assert residual.calls == 1 + len(column_groups(uses))


def test_shared_background_is_one_more_group_and_still_equal():
    uses = _uses(4, 3, shared_extra=1)  # columns: 4 shared, 4 scales
    n = uses.shape[1]

    def residual(p):
        return np.concatenate([
            p[4 + i] * (p[0] * x**2 + np.exp(-p[1] * x)) + p[2] + p[3] * x
            for i, x in enumerate(XS)
        ])

    assert len(column_groups(uses)) == 5
    p = np.linspace(0.6, 1.9, n)
    np.testing.assert_allclose(
        make_jacobian(residual, uses, SIZES)(p),
        approx_derivative(residual, p, method='2-point'),
        rtol=1e-6,
        atol=1e-9,
    )


def test_single_spectrum_and_fully_shared_equal_plain_difference():
    def residual(p):
        return p[0] * XS[0] + p[1] * XS[0] ** 2

    p = np.array([1.2, 0.7])
    jac = make_jacobian(residual, np.ones((1, 2), bool), [len(XS[0])])
    np.testing.assert_allclose(
        jac(p), approx_derivative(residual, p, method='2-point'), rtol=1e-6, atol=1e-9
    )


def test_zero_parameter_value_uses_unit_step():
    uses = _uses(4, 3)
    p = np.array([0.0, 1.0, 0.5, 1.0, 1.1, 0.9, 1.2])
    np.testing.assert_allclose(
        make_jacobian(_residual, uses, SIZES)(p),
        approx_derivative(_residual, p, method='2-point'),
        rtol=1e-6,
        atol=1e-9,
    )


# --- the declared pattern is checked against a dense difference ---
from easyscience._fast.grouped_jacobian import check_pattern


def test_check_pattern_accepts_the_true_pattern():
    p = np.linspace(0.6, 1.9, 7)
    check_pattern(_residual, p, _uses(4, 3), SIZES)


def test_check_pattern_names_the_columns_a_too_sparse_pattern_misses():
    uses = _uses(4, 3)
    uses[1:, 0] = False  # parameter 0 is read by every spectrum but declared for spectrum 0 only
    with pytest.raises(ValueError, match=r'parameter\(s\) \[0\]'):
        check_pattern(_residual, np.linspace(0.6, 1.9, 7), uses, SIZES)


def test_check_pattern_catches_permuted_columns():
    uses = _uses(4, 3)[:, [1, 0, 2, 3, 4, 5, 6]]  # pattern built for another parameter order
    uses[0, 0] = uses[0, 1] = True  # keep every column non-empty; the scales are untouched
    uses[:, 0] = np.array([True, False, False, False])
    with pytest.raises(ValueError, match='declared pattern'):
        check_pattern(_residual, np.linspace(0.6, 1.9, 7), uses, SIZES)


def test_check_pattern_does_not_raise_on_a_correct_pattern_with_strong_curvature():
    """Finite-difference error of a correct Jacobian may exceed the prediction tolerance; only a dense miss is an error."""

    def residual(p):
        return np.concatenate([np.exp(30.0 * p[0] * x) * p[1 + i] for i, x in enumerate(XS)])

    uses = np.hstack([np.ones((4, 1), bool), np.eye(4, dtype=bool)])
    check_pattern(residual, np.array([1.0, 1.0, 1.1, 0.9, 1.2]), uses, SIZES)


# --- bounds (trf branch), cache safety, and a dependence that vanishes at the start point ---
def test_parameter_at_its_upper_bound_gets_a_backward_step_like_scipy():
    uses = _uses(4, 3)
    p = np.array([1.0, 1.0, 0.5, 1.0, 1.1, 0.9, 2.0])  # last scale sits on its upper bound
    lower, upper = np.zeros(7), np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 2.0])
    jac = make_jacobian(_residual, uses, SIZES, bounds=(lower, upper))
    expected = approx_derivative(_residual, p, method='2-point', bounds=(lower, upper))
    np.testing.assert_allclose(jac(p), expected, rtol=1e-6, atol=1e-9)


def test_cached_residual_is_a_copy_so_in_place_changes_by_the_caller_do_not_leak():
    jac = make_jacobian(_residual, _uses(4, 3), SIZES)
    p = np.full(7, 1.2)
    first = jac.residual(p)
    expected = first.copy()
    first *= 10.0  # scipy's robust-loss scaling modifies the residual in place
    np.testing.assert_array_equal(jac.residual(p), expected)


def test_check_pattern_sees_a_dependence_that_vanishes_at_the_start_point():
    """Spectrum 1 reads p[0] only through p[0] * p[3]; p[3] is 0 at the start, so the start point alone shows no dependence."""

    def residual(p):
        return np.concatenate([
            p[1] * np.ones(3) + p[0] * p[3] * np.array([0.0, 1.0, 2.0]),
            p[2] * np.ones(3) + p[0] * p[3] * np.array([1.0, 2.0, 3.0]),
        ])

    uses = np.array([
        [True, True, False, True],
        [False, False, True, True],
    ])  # spectrum 1 does not declare p[0]
    start = np.array([1.0, 1.0, 1.0, 0.0])
    with pytest.raises(ValueError, match='declared pattern'):
        check_pattern(residual, start, uses, [3, 3], bounds=(np.full(4, -5.0), np.full(4, 5.0)))


@pytest.mark.parametrize('n_spectra', range(2, 31))
def test_check_pattern_catches_a_single_undeclared_leak_for_any_number_of_spectra(n_spectra):
    """A parameter read by one spectrum more than declared must be seen whatever the number of columns is."""
    x = np.linspace(0, 1, 5)
    uses = np.zeros((n_spectra, n_spectra + 1), bool)
    uses[:, 0] = True
    uses[np.arange(n_spectra), 1 + np.arange(n_spectra)] = True

    def residual(p):
        parts = [p[0] * x + p[1 + i] for i in range(n_spectra)]
        parts[1] = (
            parts[1] + 0.5 * p[1]
        )  # background of spectrum 0 also acts on spectrum 1: undeclared
        return np.concatenate(parts)

    with pytest.raises(ValueError, match='declared pattern misses'):
        check_pattern(residual, np.linspace(0.5, 1.5, n_spectra + 1), uses, [5] * n_spectra)


def _domain_edge_model(leak: bool):
    """sqrt(1 - p0) is NaN for p0 > 1: a forward step from p0 = 1 leaves the domain."""
    x = np.linspace(0, 1, 4)

    def residual(p):
        with np.errstate(invalid='ignore'):
            return np.concatenate([
                np.sqrt(1.0 - p[0]) * x + p[0],
                p[1] * x + (3 * p[0] if leak else 0.0),
            ])

    return residual


EDGE_BOUNDS = (np.array([0.0, -9.0]), np.array([1.0, 9.0]))
EDGE_USES = np.array([[True, False], [False, True]])


def test_check_pattern_steps_inside_the_bounds_so_a_point_on_the_edge_is_checked():
    with pytest.raises(ValueError, match='declared pattern misses'):
        check_pattern(
            _domain_edge_model(leak=True),
            np.array([1.0, 0.5]),
            EDGE_USES,
            [4, 4],
            bounds=EDGE_BOUNDS,
        )
    check_pattern(
        _domain_edge_model(leak=False), np.array([1.0, 0.5]), EDGE_USES, [4, 4], bounds=EDGE_BOUNDS
    )


def test_check_pattern_refuses_a_residual_that_is_not_finite_instead_of_passing():
    with pytest.raises(ValueError, match='not finite'):
        check_pattern(
            _domain_edge_model(leak=True), np.array([1.0, 0.5]), EDGE_USES, [4, 4]
        )  # no bounds: steps leave the domain


def test_jacobian_refuses_a_parameter_vector_of_the_wrong_length():
    jac = make_jacobian(lambda p: np.array([p[0], 2 * p[0]]), np.array([[True], [True]]), [1, 1])
    with pytest.raises(ValueError, match='parameter'):
        jac(np.array([1.0, 2.0]))


def test_jacobian_refuses_a_residual_of_the_wrong_length():
    jac = make_jacobian(
        lambda p: np.array([p[0], 2 * p[0], 3 * p[0]]), np.array([[True], [True]]), [1, 1]
    )
    with pytest.raises(ValueError, match='residual'):
        jac(np.array([1.0]))


def test_check_pattern_refuses_a_parameter_vector_that_does_not_match_the_declaration():
    with pytest.raises(ValueError, match='parameter'):
        check_pattern(
            lambda p: np.array([p[0], p[1]]),
            np.array([1.0, 2.0]),
            np.array([[True], [True]]),
            [1, 1],
        )
