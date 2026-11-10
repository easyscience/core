# Test C (SymPy / compiled dependency expressions): plan and status

Spec section 7. Written after the work, in the order it was done, so the
ledger can be checked against it.

1. **Gate** (`_fast/sympy_dependency.gate`): AST whitelist; 117 tests
   incl. an injection corpus of 60 strings; found one gap (bare function
   name as a value) via the corpus and fixed it.
2. **Two compilers behind the gate**: `compile_sympy_values` (parse_expr
   with no builtins + lambdify) and `compile_ast_values` (compile of the
   gated tree). Both equal asteval to 1e-12 on 19 expressions x 5 random
   inputs.
3. **Integration** (`_fast/legacy_adapter`): dependents that are
   dimensionless, one level deep, with gated expressions are recomputed
   in the fit loop; anything else falls back to the stock engine
   (logged). After convergence the public setters run the full cascade,
   so value, variance and bounds of every dependent end up equal to a
   stock fit (tested).
4. **Control** (`benchmarks/harness/dependency_micro.py`): does SymPy
   buy anything for plain values? No: 0.184 us against 0.171 us. SymPy
   would earn its place only for derivatives (variance propagation,
   Jacobians), which this plan does not touch.
5. **Generalised after review** (developer requests): custom functions
   (`register_function`, any positional arity; constants `pi`, `e`),
   conditionals and `.value` (AST compiler only; SymPy cannot take
   `if`), chained dependents (topological plan), and dependents whose
   inputs share one unit (no Scipp conversion happens, so raw floats are
   exact). Every plan is verified at the current point against the stock
   dependents' values before it is used. Still falls back: inputs with
   different units, a `desired_unit`, names starting with an underscore,
   expressions outside the whitelist.
6. **Variance, bounds, unit inside the loop**: not updated there, on
   purpose. They are outputs; the residual reads `.value` only, and
   recomputing them per evaluation would cost the ~400 us this removes.
   After convergence the public cascade runs, and `_equal_to_stock`
   compares value, variance, unit and bounds of every dependent with a
   stock fit (value, variance, unit, min, max). If a model reads a
   dependent's `.variance` inside `__call__`, it would see a stale one;
   no model in this repo does.
7. **Derivatives** (`compile_variance`): first-order propagation from
   SymPy gradients. This is where SymPy earns its place, in correctness,
   not speed: for `hbar*D*Q**2/(1+D*Q**2*tau)` stock Parameter
   arithmetic gives variance 2.38e-5, the exact first-order value is
   2.59e-6 (stock treats each repeated `D`, `Q**2` as independent).
   Compile cost ~300 ms per expression (once), call 1.8 us. Wired into
   the adapter after the 2026-11-09 ruling (`apply_exact_variances`,
   runs after the fit; handles chains and diamonds by expanding each
   dependent down to its independent ancestors). Results differ from
   develop where an ancestor repeats, by design. Inputs from one fit are
   correlated; covariance is not stored, so this too ignores it.
8. Security statement: the gate decides before anything is parsed by
   SymPy or compiled; symbol names are validated (a review found they
   were interpolated into source; fixed, lambda is built as an AST
   node). It cannot prove the absence of every bypass.
