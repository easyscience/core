# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""
Compile a dependency expression (``'2 * a + b'``) into a plain function
of floats, once, behind an AST whitelist.

Expressions can come from files, so they are treated as untrusted. They
are never handed to ``eval`` or to SymPy's parser as text. ``gate``
parses an expression with ``ast`` and accepts only numeric constants,
``pi`` and ``e``, names from the dependency map, ``+ - * / ** %``, unary
``+ -``, one-argument calls of a fixed function table and calls of
functions registered with ``register_function``. Everything else
(attributes, subscripts, lambdas, comprehensions, f-strings, boolean
operators outside a conditional test, names starting with an underscore,
unknown names, keyword or starred arguments) raises
``UnsafeExpression``, and the caller falls back to the stock evaluation.

Two compilers work on the gated tree. ``compile_ast_values`` compiles it
directly and needs no extra package. ``compile_sympy_values`` translates
it node by node into a SymPy expression and uses ``lambdify``. Both
return a function of the floats in ``names`` order. They return values
only; unit, variance and bounds of a dependent stay the job of
``Parameter``, so callers must restrict this to dimensionless inputs.

Limits: at most 1000 characters and 200 nodes; constants up to 1e6;
``**`` needs a constant exponent of magnitude at most 64 or a name; a
subexpression made of constants only may not exceed about 2**1000 (so
``9**9**9``, ``a**1000`` and ``(9**64)**64**...`` are refused rather
than evaluated); a conditional needs a test made of comparisons.
"""

from __future__ import annotations

import ast
import keyword
import math
from collections.abc import Callable
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import sympy

MAX_LENGTH, MAX_NODES, MAX_CONSTANT, MAX_EXPONENT, MAX_BITS = 1000, 200, 1e6, 64, 1000

_NUMPY_FUNCTIONS = {
    'sqrt': np.sqrt,
    'exp': np.exp,
    'log': np.log,
    'log10': np.log10,
    'sin': np.sin,
    'cos': np.cos,
    'tan': np.tan,
    'arcsin': np.arcsin,
    'arccos': np.arccos,
    'arctan': np.arctan,
    'sinh': np.sinh,
    'cosh': np.cosh,
    'tanh': np.tanh,
    'abs': abs,
}
_CONSTANTS = {'pi': float(np.pi), 'e': float(np.e)}
_USER_FUNCTIONS: dict[str, Callable[..., float]] = {}


def register_function(name: str, function: Callable[..., float]) -> None:
    """
    Make a custom function callable from dependency expressions on the
    compiled path.

    The callable is supplied from Python code, so it is as trusted as
    the code that registers it; the expression string can only name it
    and pass numeric arguments (any number of positional ones). The
    stock ``Parameter.make_dependent_on`` cannot express custom
    functions (its dependency map holds descriptors only), so a
    dependent that uses one is only accelerated, never produced, by this
    module.


    Parameters
    ----------
    name : str
        Name the expressions use for the function.
    function : Callable[..., float]
        The function; called with floats.

    Raises
    ------
    UnsafeExpression
        If ``name`` is not a plain identifier, shadows a built-in
        function or constant, or ``function`` is not callable.
    """
    if not callable(function):
        raise UnsafeExpression('a registered function must be callable')
    _check_identifier(name, taken=set(_NUMPY_FUNCTIONS) | set(_CONSTANTS))
    _USER_FUNCTIONS[name] = function


def unregister_function(name: str) -> None:
    """Remove a registered custom function (no error if absent)."""
    _USER_FUNCTIONS.pop(name, None)


_BINARY = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod)
_UNARY = (ast.USub, ast.UAdd, ast.Not)
_COMPARE = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
_CONDITIONAL_NODES = (ast.IfExp, ast.Compare, ast.BoolOp)


class _StripValue(ast.NodeTransformer):
    """
    ``a.value`` -> ``a`` for mapped names: on floats the value of a
    parameter is the float itself.
    """

    def __init__(self, names: set[str]):
        self.names = names

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        if (
            node.attr == 'value'
            and isinstance(node.value, ast.Name)
            and node.value.id in self.names
        ):
            return ast.copy_location(ast.Name(id=node.value.id, ctx=ast.Load()), node)
        return self.generic_visit(node)


class UnsafeExpression(ValueError):
    """
    The expression uses syntax outside the whitelist (or is malformed);
    use the asteval path instead.
    """


def gate(expression: str, names: Sequence[str]) -> ast.Expression:
    """
    Parse ``expression`` and return its AST only if it is inside the
    whitelist.

    Parameters
    ----------
    expression : str
        Dependency expression, e.g. ``'2 * a + sqrt(b)'``.
    names : Sequence[str]
        The symbols allowed as variables (the dependency map keys).

    Returns
    -------
    ast.Expression
        The parsed tree, safe to compile or unparse.

    Raises
    ------
    UnsafeExpression
        If the input is not a string, is empty, too long, malformed, or
        uses anything outside the whitelist.
    """
    _check_names(names)
    if not isinstance(expression, str) or not expression.strip():
        raise UnsafeExpression('expression must be a non-empty string')
    if len(expression) > MAX_LENGTH:
        raise UnsafeExpression(f'expression longer than {MAX_LENGTH} characters')
    try:
        tree = ast.parse(expression.strip(), mode='eval')
    except SyntaxError as error:
        raise UnsafeExpression(f'not a valid expression: {error.msg}') from None
    except (RecursionError, MemoryError):
        raise UnsafeExpression('expression is nested too deeply') from None
    allowed_names = set(names)
    try:
        tree = ast.fix_missing_locations(_StripValue(allowed_names).visit(tree))
        nodes = list(ast.walk(tree))  # parents before children
        if len(nodes) > MAX_NODES:
            raise UnsafeExpression(f'expression has more than {MAX_NODES} nodes')
        call_functions = {id(n.func) for n in nodes if isinstance(n, ast.Call)}
        in_test: set[int] = set()
        for node in nodes:
            if isinstance(node, ast.IfExp):
                if not _is_condition(node.test):
                    raise UnsafeExpression(
                        'the test of a conditional must be a boolean made of comparisons'
                    )
                in_test.update(id(n) for n in ast.walk(node.test))
        bits: dict[int, float | None] = {}
        for node in reversed(nodes):  # children before parents, without recursion
            if (
                isinstance(node, ast.BoolOp)
                or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not))
            ) and id(node) not in in_test:
                raise UnsafeExpression(
                    'boolean operators are only allowed between comparisons in a conditional test'
                )
            _check(node, allowed_names, id(node) in call_functions)
            bits[id(node)] = _magnitude_bits(node, bits)
    except (RecursionError, MemoryError):
        raise UnsafeExpression('expression is nested too deeply') from None
    return tree


def _is_condition(node: ast.AST) -> bool:
    """
    True for a comparison, or ``and``/``or``/``not`` of conditions:
    stock treats a Parameter object as always true, a float is not.
    """
    if isinstance(node, ast.Compare):
        return True
    if isinstance(node, ast.BoolOp):
        return all(_is_condition(v) for v in node.values)
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.Not)
        and _is_condition(node.operand)
    )


def _magnitude_bits(node: ast.AST, bits: dict[int, float | None]) -> float | None:
    """
    Upper bound of ``log2|value|`` for a subtree of constants only
    (``None`` if it reads a name or calls a function).

    Python integers have no limit, so ``((9**64)**64)**64`` would
    allocate gigabytes at call time even though every constant and
    exponent is small.
    """
    if isinstance(node, ast.Constant):
        return math.log2(abs(node.value)) if node.value else 0.0
    if isinstance(node, ast.UnaryOp):
        return bits.get(id(node.operand))
    if not isinstance(node, ast.BinOp):
        return None
    left, right = bits.get(id(node.left)), bits.get(id(node.right))
    if left is None or right is None:
        return None
    if isinstance(node.op, ast.Pow):
        exponent = node.right
        exponent = exponent.operand if isinstance(exponent, ast.UnaryOp) else exponent
        result = max(left, 0.0) * abs(exponent.value)
    elif isinstance(node.op, ast.Mult):
        result = left + right
    else:  # + - / %
        result = max(left, right) + 1.0
    if result > MAX_BITS:
        raise UnsafeExpression(f'constant subexpression larger than 2**{MAX_BITS}')
    return result


def _check_identifier(name: object, taken: set[str]) -> None:
    if (
        not isinstance(name, str)
        or not name.isascii()
        or not name.isidentifier()
        or keyword.iskeyword(name)
        or name.startswith('_')
        or name in taken
    ):
        raise UnsafeExpression(f'invalid symbol name {name!r}')


def _check_names(names: Sequence[str]) -> None:
    """
    Names are dependency-map keys, i.e. user input: plain, unique ASCII
    identifiers only, never code.
    """
    taken = set(_NUMPY_FUNCTIONS) | set(_CONSTANTS) | set(_USER_FUNCTIONS)
    for name in names:
        _check_identifier(name, taken)
        taken.add(name)


def _check(node: ast.AST, names: set[str], is_call_function: bool) -> None:
    if isinstance(node, (ast.Expression, ast.Load)):
        return
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _BINARY):
            raise UnsafeExpression(f'operator {type(node.op).__name__} is not allowed')
        if isinstance(node.op, ast.Pow) and not _small_exponent(node.right):
            raise UnsafeExpression('exponent must be a name or a constant of magnitude <= 64')
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _UNARY):
            raise UnsafeExpression(f'unary operator {type(node.op).__name__} is not allowed')
        return
    if isinstance(node, ast.IfExp):
        return
    if isinstance(node, ast.Compare):
        if not all(isinstance(op, _COMPARE) for op in node.ops):
            raise UnsafeExpression('only < <= > >= == != comparisons are allowed')
        return
    if isinstance(node, ast.BoolOp):
        return
    if isinstance(node, (ast.operator, ast.unaryop, ast.cmpop, ast.boolop)):
        return  # operators were checked at their BinOp / UnaryOp / Compare parent
    if isinstance(node, ast.Constant):
        if (
            isinstance(node.value, bool)
            or not isinstance(node.value, (int, float))
            or abs(node.value) > MAX_CONSTANT
        ):
            raise UnsafeExpression(f'constant {node.value!r} is not allowed')
        return
    if isinstance(node, ast.Name):
        # a function-table name is only valid as the callee of a Call, never as a value
        callee = is_call_function and (node.id in _NUMPY_FUNCTIONS or node.id in _USER_FUNCTIONS)
        if node.id.startswith('_') or not (node.id in names or node.id in _CONSTANTS or callee):
            raise UnsafeExpression(f'name {node.id!r} is not allowed')
        return
    if isinstance(node, ast.Call):
        name = node.func.id if isinstance(node.func, ast.Name) else None
        one_argument = name in _NUMPY_FUNCTIONS and len(node.args) == 1
        custom = name in _USER_FUNCTIONS and len(node.args) >= 1
        if (
            not (one_argument or custom)
            or node.keywords
            or any(isinstance(a, ast.Starred) for a in node.args)
        ):
            raise UnsafeExpression(
                'only positional calls of the function table or registered functions are allowed'
            )
        return
    raise UnsafeExpression(f'{type(node).__name__} is not allowed')


def _small_exponent(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    if isinstance(node, ast.Name):
        return True
    return (
        isinstance(node, ast.Constant)
        and not isinstance(node.value, bool)
        and abs(node.value) <= MAX_EXPONENT
    )


def compile_ast_values(expression: str, names: Sequence[str]) -> Callable[..., float]:
    """
    Gate, then compile the gated tree into
    ``lambda *names: <expression>`` with no builtins and the NumPy
    function table.
    """
    tree = gate(expression, names)  # also validates the names
    # Built as a node, not by formatting source text, so that no name can end up as code.
    function = ast.Lambda(
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=name) for name in names],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=tree.body,
    )
    module = ast.fix_missing_locations(ast.Expression(body=function))
    return eval(
        compile(module, '<dependency>', 'eval'),
        {'__builtins__': {}, **_NUMPY_FUNCTIONS, **_CONSTANTS, **_USER_FUNCTIONS},
    )  # noqa: S307  # gated tree only


def parse_to_sympy(expression: str, mapping: dict) -> sympy.Expr:
    """
    Gate, then translate the gated tree into a SymPy expression; each
    name is replaced by ``mapping[name]``.

    ``mapping`` values are SymPy symbols or whole SymPy expressions, so
    a dependent can be written in terms of the inputs of its inputs
    (this is how a shared ancestor is seen once, not twice).


    Parameters
    ----------
    expression : str
        Dependency expression.
    mapping : dict
        Name to SymPy symbol or expression.

    Returns
    -------
    sympy.Expr
        The parsed expression.

    Notes
    -----
    ``UnsafeExpression`` propagates when the gate refuses the expression
    or a name, or when it contains a conditional (SymPy cannot take
    ``if``).
    """
    import sympy  # imported here: sympy is only an optional extra

    functions = {
        'sqrt': sympy.sqrt,
        'exp': sympy.exp,
        'log': sympy.log,
        'log10': lambda v: sympy.log(v, 10),
        'sin': sympy.sin,
        'cos': sympy.cos,
        'tan': sympy.tan,
        'arcsin': sympy.asin,
        'arccos': sympy.acos,
        'arctan': sympy.atan,
        'sinh': sympy.sinh,
        'cosh': sympy.cosh,
        'tanh': sympy.tanh,
        'abs': sympy.Abs,
        **{name: sympy.Function(name) for name in _USER_FUNCTIONS},
    }
    constants = {'pi': sympy.pi, 'e': sympy.E}
    binary = {
        ast.Add: lambda x, y: x + y,
        ast.Sub: lambda x, y: x - y,
        ast.Mult: lambda x, y: x * y,
        ast.Div: lambda x, y: x / y,
        ast.Pow: lambda x, y: x**y,
        ast.Mod: sympy.Mod,
    }

    def translate(node: ast.AST):
        # Node by node, so that no text ever reaches SymPy's parser (parse_expr evaluates its input).
        if isinstance(node, ast.Constant):
            if isinstance(node.value, int):
                return sympy.Integer(node.value)
            return sympy.Float(repr(node.value))
        if isinstance(node, ast.Name):
            return mapping[node.id] if node.id in mapping else constants[node.id]
        if isinstance(node, ast.UnaryOp):
            operand = translate(node.operand)
            return -operand if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.BinOp):
            return binary[type(node.op)](translate(node.left), translate(node.right))
        if isinstance(node, ast.Call):
            return functions[node.func.id](*[translate(arg) for arg in node.args])
        raise UnsafeExpression(f'{type(node).__name__} cannot be turned into a SymPy expression')

    tree = gate(expression, list(mapping))
    if any(
        isinstance(n, _CONDITIONAL_NODES)
        or (isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not))
        for n in ast.walk(tree)
    ):
        raise UnsafeExpression('conditionals are compiled by compile_ast_values only')
    return translate(tree.body)


def compile_sympy_values(expression: str, names: Sequence[str]) -> Callable[..., float]:
    """
    Gate, translate the gated tree to SymPy and ``lambdify`` to NumPy;
    same signature as ``compile_ast_values``.
    """
    import sympy

    gate(
        expression, names
    )  # a dict would hide duplicate names, so refuse them before the mapping is built
    symbols = {name: sympy.Symbol(name) for name in names}
    parsed = parse_to_sympy(expression, symbols)
    return sympy.lambdify(list(symbols.values()), parsed, modules=[dict(_USER_FUNCTIONS), 'numpy'])


def compile_variance(expression: str, names: Sequence[str]) -> Callable[..., float]:
    """
    Gate, then differentiate with SymPy and return
    ``g(*values, *variances)`` = ``sum_i (df/dx_i)**2 * var_i``.

    This is first-order propagation for *independent* inputs. Unlike
    chaining Scipp operations, it treats a symbol that appears twice
    (``'a * b + a'``) as one variable, so the shared-operand correlation
    is right. Inputs that came from one fit are correlated with each
    other; their covariance is not available here (``Parameter`` stores
    none). Needs SymPy (optional dependency). The gate's
    ``UnsafeExpression`` propagates for a refused expression or name.

    Parameters
    ----------
    expression : str
        Dependency expression.
    names : Sequence[str]
        The symbols allowed as variables, in the order of the arguments
        of the result.

    Returns
    -------
    Callable[..., float]
        ``g(*values, *variances)``.
    """
    import sympy

    gate(expression, names)
    symbols = [sympy.Symbol(name, real=True) for name in names]
    parsed = parse_to_sympy(expression, dict(zip(names, symbols)))
    # the gate refuses leading underscores, so no user name can clash with these
    variances = [sympy.Symbol(f'__var_{i}') for i in range(len(symbols))]
    total = sum(sympy.diff(parsed, s) ** 2 * v for s, v in zip(symbols, variances))
    return sympy.lambdify(symbols + variances, total, modules=[dict(_USER_FUNCTIONS), 'numpy'])
