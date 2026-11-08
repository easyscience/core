import numpy as np
import pytest

pytest.importorskip("sympy")  # only in fast-spike-env

from asteval import Interpreter

from easyscience._fast.sympy_dependency import UnsafeExpression
from easyscience._fast.sympy_dependency import compile_ast_values
from easyscience._fast.sympy_dependency import compile_sympy_values
from easyscience._fast.sympy_dependency import gate

NAMES = ('a', 'b', 'x', 'temperature')

VALID = [
    '2*a', '2 * a', 'a + b', 'a - b', 'a * b / (1 + x)', '-a', '+a', 'a ** 2', 'a ** 0.5', 'a % 3',
    '2 * temperature + 5', 'sqrt(a**2 + b**2)', 'exp(-a) / (1 + exp(-b))', 'log(1 + x**2)',
    'sin(a) * cos(b) + tan(x)', 'abs(a - b)', '0.6582 * a * x**2 / (1 + a * x**2 * b)', '1e-3 * a', '(a + b) * (a - b)',
]

# Each must be refused by the gate (never reach sympy or eval). Includes unsupported-but-harmless syntax,
# which the caller turns into a fallback to asteval.
INJECTION = [
    "__import__('os').system('echo hi')", '().__class__.__mro__', 'a.__class__', 'a.__class__.__bases__[0]',
    'a.value', 'a.value > 0', 'lambda: 1', '(lambda x: x)(1)', '[i for i in (1, 2)]', '{i: i for i in (1,)}',
    'f"{a}"', "'abc'", 'a[0]', '(c := 1)', "eval('1')", "exec('1')", "open('f')", 'print(1)', '__builtins__',
    '_a', '__a__', 'a; b', 'a +', '', '   ', 'sqrt(a, b=1)', 'sqrt(*args)', 'sqrt(**kw)', 'unknown + 1', 'unknown(a)',
    'a if a > 0 else -a', 'a < b', 'a and b', 'not a', 'a is b', 'a in b', 'a, b', '[a, b]', '(a, b)', '{a}', 'a @ b',
    'a // b', 'a << 1', 'a & b', '~a', 'await a', 'yield a', '*a', 'a.b.c.d', 'getattr(a, "x")', 'sqrt',
    '9**9**9', 'a ** 1000', '10**100', '1e300 * 1e300', 'a' * 2000, '+'.join(['a'] * 400),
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


@pytest.mark.parametrize('compile_values', [compile_sympy_values, compile_ast_values])
@pytest.mark.parametrize('expression', VALID)
def test_compiled_values_equal_asteval(expression, compile_values):
    function = compile_values(expression, NAMES)
    rng = np.random.default_rng(0)
    for _ in range(5):
        values = dict(zip(NAMES, rng.uniform(0.5, 2.0, size=len(NAMES))))
        expected = _asteval(expression, values)
        assert function(*[values[n] for n in NAMES]) == pytest.approx(expected, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize('compile_values', [compile_sympy_values, compile_ast_values])
def test_compile_refuses_unsafe_before_building_anything(compile_values):
    with pytest.raises(UnsafeExpression):
        compile_values("__import__('os').system('echo hi')", NAMES)
