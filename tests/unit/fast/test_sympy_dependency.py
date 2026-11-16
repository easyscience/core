# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import importlib.util

import numpy as np
import pytest

needs_sympy = pytest.mark.skipif(
    importlib.util.find_spec('sympy') is None, reason='needs SymPy (fast-spike environment)'
)

from asteval import Interpreter

from easyscience._fast.sympy_dependency import UnsafeExpression
from easyscience._fast.sympy_dependency import compile_ast_values
from easyscience._fast.sympy_dependency import compile_sympy_values
from easyscience._fast.sympy_dependency import gate
from easyscience._fast.sympy_dependency import register_function
from easyscience._fast.sympy_dependency import unregister_function

NAMES = ('a', 'b', 'x', 'temperature')

VALID = [
    '2*a',
    '2 * a',
    'a + b',
    'a - b',
    'a * b / (1 + x)',
    '-a',
    '+a',
    'a ** 2',
    'a ** 0.5',
    'a % 3',
    '2 * temperature + 5',
    'sqrt(a**2 + b**2)',
    'exp(-a) / (1 + exp(-b))',
    'log(1 + x**2)',
    'sin(a) * cos(b) + tan(x)',
    'abs(a - b)',
    '0.6582 * a * x**2 / (1 + a * x**2 * b)',
    '1e-3 * a',
    '(a + b) * (a - b)',
]

# Each must be refused by the gate (never reach sympy or eval). Includes unsupported-but-harmless syntax,
# which the caller turns into a fallback to asteval.
INJECTION = [
    "__import__('os').system('echo hi')",
    '().__class__.__mro__',
    'a.__class__',
    'a.__class__.__bases__[0]',
    'lambda: 1',
    '(lambda x: x)(1)',
    '[i for i in (1, 2)]',
    '{i: i for i in (1,)}',
    'f"{a}"',
    "'abc'",
    'a[0]',
    '(c := 1)',
    "eval('1')",
    "exec('1')",
    "open('f')",
    'print(1)',
    '__builtins__',
    '_a',
    '__a__',
    'a; b',
    'a +',
    '',
    '   ',
    'sqrt(a, b=1)',
    'sqrt(*args)',
    'sqrt(**kw)',
    'unknown + 1',
    'unknown(a)',
    'a is b',
    'a in b',
    'a.unit',
    'a.value.real',
    'a.value()',
    'b.value.value',
    'unknown.value',
    'a, b',
    '[a, b]',
    '(a, b)',
    '{a}',
    'a @ b',
    'a // b',
    'a << 1',
    'a & b',
    '~a',
    'await a',
    'yield a',
    '*a',
    'a.b.c.d',
    'getattr(a, "x")',
    'sqrt',
    '9**9**9',
    'a ** 1000',
    '10**100',
    '1e300 * 1e300',
    'a' * 2000,
    '+'.join(['a'] * 400),
]


@pytest.mark.parametrize('expression', VALID)
def test_gate_accepts_valid_arithmetic(expression):
    gate(expression, NAMES)


@pytest.mark.parametrize('expression', INJECTION)
def test_gate_refuses_everything_else(expression):
    with pytest.raises(UnsafeExpression):
        gate(expression, NAMES)


def test_gate_refuses_non_string_input():
    for bad in (None, 3, b'a', ['a']):
        with pytest.raises(UnsafeExpression):
            gate(bad, NAMES)


def _asteval(expression, values):
    interpreter = Interpreter()
    interpreter.symtable.update(values)
    result = interpreter(expression, raise_errors=True)
    return result


@pytest.mark.parametrize(
    'compile_values',
    [pytest.param(compile_sympy_values, marks=needs_sympy, id='sympy'), compile_ast_values],
)
@pytest.mark.parametrize('expression', VALID)
def test_compiled_values_equal_asteval(expression, compile_values):
    function = compile_values(expression, NAMES)
    rng = np.random.default_rng(0)
    for _ in range(5):
        values = dict(zip(NAMES, rng.uniform(0.5, 2.0, size=len(NAMES))))
        expected = _asteval(expression, values)
        assert function(*[values[n] for n in NAMES]) == pytest.approx(
            expected, rel=1e-12, abs=1e-15
        )


@pytest.mark.parametrize(
    'compile_values',
    [pytest.param(compile_sympy_values, marks=needs_sympy, id='sympy'), compile_ast_values],
)
def test_compile_refuses_unsafe_before_building_anything(compile_values):
    with pytest.raises(UnsafeExpression):
        compile_values("__import__('os').system('echo hi')", NAMES)


# Names come from the dependency map keys, which a user or a deserialised file controls (security review finding).
BAD_NAMES = [
    'x): __import__("os").system("echo hi") #',
    'a, b',
    'a b',
    '',
    ' a',
    'a.b',
    '1a',
    'a-b',
    "a'",
    '_a',
    '__class__',
    'lambda',
    'None',
    'sqrt',
    'abs',
    'a\nb',
    'a;b',
    'é!',
]


@pytest.mark.parametrize('bad', BAD_NAMES)
@pytest.mark.parametrize(
    'compile_values',
    [pytest.param(compile_sympy_values, marks=needs_sympy, id='sympy'), compile_ast_values],
)
def test_compile_refuses_bad_names_before_building_any_code(bad, compile_values):
    with pytest.raises(UnsafeExpression):
        compile_values('1 + 1', ['a', bad])


@pytest.mark.parametrize(
    'compile_values',
    [pytest.param(compile_sympy_values, marks=needs_sympy, id='sympy'), compile_ast_values],
)
def test_compile_refuses_duplicate_and_non_string_names(compile_values):
    with pytest.raises(UnsafeExpression):
        compile_values('a', ['a', 'a'])
    with pytest.raises(UnsafeExpression):
        compile_values('a', ['a', 3])


def test_injected_name_never_executes(tmp_path):
    marker = tmp_path / 'pwned'
    with pytest.raises(UnsafeExpression):
        compile_ast_values('1', [f'x): open({str(marker)!r}, "w") #'])
    assert not marker.exists()


# --- custom functions and constants (developer requirement: users must be able to define and use custom functions) ---
@pytest.fixture
def custom():
    register_function('lorentz', lambda x, w: w / (np.pi * (x**2 + w**2)))
    register_function('twice', lambda x: 2 * x)
    yield
    unregister_function('lorentz')
    unregister_function('twice')


@pytest.mark.parametrize(
    'compile_values',
    [pytest.param(compile_sympy_values, marks=needs_sympy, id='sympy'), compile_ast_values],
)
def test_registered_function_is_compiled_with_any_positional_arity(custom, compile_values):
    f = compile_values('twice(a) + lorentz(x, 0.5)', ('a', 'x'))
    assert f(1.5, 0.3) == pytest.approx(3.0 + 0.5 / (np.pi * (0.09 + 0.25)))


@pytest.mark.parametrize(
    'compile_values',
    [pytest.param(compile_sympy_values, marks=needs_sympy, id='sympy'), compile_ast_values],
)
def test_pi_and_e_are_available(compile_values):
    assert compile_values('pi * a + e', ('a',))(2.0) == pytest.approx(2 * np.pi + np.e)


def test_unregistered_or_misused_custom_names_are_refused(custom):
    for bad in (
        'nothing(a)',
        'lorentz',
        'lorentz()',
        'lorentz(*a)',
        'lorentz(x=1)',
        'twice(a)(1)',
    ):
        with pytest.raises(UnsafeExpression):
            gate(bad, NAMES)
    unregister_function('twice')
    with pytest.raises(UnsafeExpression):
        gate('twice(a)', NAMES)


def test_registration_validates_name_and_callable():
    for name in ('sqrt', 'pi', '_f', 'a b', 'x):', ''):
        with pytest.raises(UnsafeExpression):
            register_function(name, abs)
    with pytest.raises(UnsafeExpression):
        register_function('fine', 'not callable')


def test_a_variable_cannot_shadow_a_registered_function(custom):
    with pytest.raises(UnsafeExpression):
        gate('a', ['a', 'twice'])


# --- derivatives: first-order variance propagation, var(f) = sum_i (df/dx_i)^2 var_i for independent inputs ---
from easyscience import Parameter  # noqa: E402
from easyscience._fast.sympy_dependency import compile_variance  # noqa: E402


@pytest.mark.parametrize(
    'expression', ['2*a', 'a + b', 'a * b', 'a / b', 'sqrt(a**2 + b**2)', 'exp(-a) * b', 'a*b + a']
)
@needs_sympy
def test_variance_matches_numerical_derivative(expression):
    f = compile_sympy_values(expression, ('a', 'b'))
    g = compile_variance(expression, ('a', 'b'))
    x, var = np.array([1.3, 0.7]), np.array([0.04, 0.09])
    h = 1e-6
    grad = [(f(*(x + h * np.eye(2)[i])) - f(*(x - h * np.eye(2)[i]))) / (2 * h) for i in range(2)]
    assert g(*x, *var) == pytest.approx(sum(gi**2 * v for gi, v in zip(grad, var)), rel=1e-6)


@needs_sympy
def test_variance_agrees_with_parameter_arithmetic_when_each_symbol_appears_once():
    a, b = Parameter(1.3, variance=0.04), Parameter(0.7, variance=0.09)
    c = Parameter(0.0)
    c.make_dependent_on('a * b + 2', {'a': a, 'b': b})
    g = compile_variance('a * b + 2', ('a', 'b'))
    assert g(1.3, 0.7, 0.04, 0.09) == pytest.approx(c.variance, rel=1e-12)


@needs_sympy
def test_repeated_symbol_variance_is_right_where_parameter_arithmetic_ignores_the_correlation():
    a = Parameter(2.0, variance=0.25)
    b = Parameter(3.0, variance=0.0)
    c = Parameter(0.0)
    c.make_dependent_on('a * b + a', {'a': a, 'b': b})
    exact = compile_variance('a * b + a', ('a', 'b'))(
        2.0, 3.0, 0.25, 0.0
    )  # (b + 1)^2 var_a = 16 * 0.25 = 4
    assert exact == pytest.approx(4.0)
    assert c.variance != pytest.approx(
        exact
    )  # stock treats the two `a` as independent: 9*0.25 + 0.25 = 2.5


CONDITIONAL = [
    'a if a.value > 0 else -a',
    'a if a > 0 else -a',
    'a if a < b else b',
    'a if a >= 1 and b <= 3 else 0',
    'b if not a > 1 else a',
    'a if a != b else 2 * a',
    'a.value * 2',
    'a if a > 0.5 or b > 9 else 3 * b',
]


@pytest.mark.parametrize('expression', CONDITIONAL)
def test_ast_compiler_matches_python_semantics_for_conditionals(expression):
    f = compile_ast_values(expression, ('a', 'b'))
    for a, b in [(1.0, 2.0), (-1.0, 2.0), (2.0, 1.0), (0.2, 9.5), (1.0, 1.0)]:
        expected = eval(expression.replace('.value', ''), {}, {'a': a, 'b': b})  # noqa: S307  # fixed test strings
        assert f(a, b) == pytest.approx(expected)


@pytest.mark.parametrize('expression', CONDITIONAL[:3])
@needs_sympy
def test_sympy_compiler_refuses_conditionals_so_the_caller_falls_back(expression):
    with pytest.raises(UnsafeExpression):
        compile_sympy_values(expression, ('a', 'b'))


def test_value_attribute_only_on_a_mapped_name():
    for bad in ('c.value', 'sqrt.value', '(a+b).value', 'a.value.value'):
        with pytest.raises(UnsafeExpression):
            gate(bad, ('a', 'b'))


INTEGER_POWER_CHAINS = [
    '((((9**64)**64)**64)**64)**64',
    '(999999**64)**64',
    '((2**64)**64)**64 + a',
    'a + (10**64)**64 * b',
]


@pytest.mark.parametrize('expression', INTEGER_POWER_CHAINS)
def test_gate_refuses_constant_subexpressions_that_overflow(expression):
    """Integers are unbounded in Python and SymPy: a chain of small powers would otherwise allocate gigabytes."""
    with pytest.raises(UnsafeExpression, match='constant'):
        gate(expression, NAMES)


def test_gate_accepts_large_but_finite_constant_subexpressions():
    gate('(9**64) * a + 10**20', NAMES)


NON_BOOLEAN_TESTS = [
    'a if b else -a',
    'a and b',
    'a or 1',
    'not a',
    'a if a.value > 0 and b else 0',
    '1 if not b else a',
]
BOOLEAN_TESTS = [
    'a if a.value > 0 else -a',
    'a if a.value > 0 and b.value > 0 else 0',
    'b if not a.value > 1 else a',
    'a if (a.value > 0 or b.value > 0) else 1',
]


@pytest.mark.parametrize('expression', NON_BOOLEAN_TESTS)
def test_gate_refuses_truthiness_of_a_parameter(expression):
    """Stock treats a Parameter object as always true; the compiled float would be false at 0."""
    with pytest.raises(UnsafeExpression, match='boolean'):
        gate(expression, NAMES)


@pytest.mark.parametrize('expression', BOOLEAN_TESTS)
def test_gate_accepts_conditionals_whose_tests_are_comparisons(expression):
    gate(expression, NAMES)


def test_very_long_chains_are_refused_not_a_recursion_error():
    with pytest.raises(UnsafeExpression):
        gate('a+' * 499 + 'a', NAMES)
    with pytest.raises(UnsafeExpression):
        gate('-' * 600 + 'a', NAMES)


@needs_sympy
def test_exact_variance_of_abs_is_the_variance_of_the_input():
    g = compile_variance('abs(a)', ('a',))
    assert g(-1.0, 0.1) == pytest.approx(0.1)
    assert g(2.0, 0.1) == pytest.approx(0.1)


@needs_sympy
def test_sympy_never_parses_text(monkeypatch):
    """SymPy's parse_expr evaluates text; the gated tree must be translated node by node instead."""
    import sympy
    import sympy.parsing.sympy_parser as sympy_parser

    from easyscience._fast.sympy_dependency import parse_to_sympy

    def forbidden(*args, **kwargs):
        raise AssertionError('parse_expr must not be used')

    monkeypatch.setattr(sympy_parser, 'parse_expr', forbidden)
    monkeypatch.setattr('sympy.parse_expr', forbidden, raising=False)
    a, b = sympy.Symbol('a'), sympy.Symbol('b')
    assert parse_to_sympy('2 * a + sqrt(b) ** 2 - abs(a) / 4 + pi', {'a': a, 'b': b}) is not None
    assert parse_to_sympy('a % 3', {'a': a}) == sympy.Mod(a, 3)
    assert parse_to_sympy('1 / 3', {}) == sympy.Rational(1, 3)
