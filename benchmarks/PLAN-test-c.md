# Test C (SymPy / compiled dependency expressions): plan and status

Spec section 7. Written after the work, in the order it was done, so the ledger can be checked against it.

1. **Gate** (`_fast/sympy_dependency.gate`): AST whitelist; 117 tests incl. an injection corpus of 60 strings; found one gap
   (bare function name as a value) via the corpus and fixed it.
2. **Two compilers behind the gate**: `compile_sympy_values` (parse_expr with no builtins + lambdify) and
   `compile_ast_values` (compile of the gated tree). Both equal asteval to 1e-12 on 19 expressions x 5 random inputs.
3. **Integration** (`_fast/legacy_adapter`): dependents that are dimensionless, one level deep, with gated expressions are
   recomputed in the fit loop; anything else falls back to the stock engine (logged). After convergence the public setters
   run the full cascade, so value, variance and bounds of every dependent end up equal to a stock fit (tested).
4. **Control** (`benchmarks/harness/dependency_micro.py`): does SymPy buy anything for plain values? No: 0.184 us against 0.171 us.
   SymPy would earn its place only for derivatives (variance propagation, Jacobians), which this plan does not touch.
5. **Not done**: variance/bound propagation from compiled functions, units, conditionals (`a if a.value > 0 else -a`),
   chained dependents; these fall back. Security statement: the gate decides before anything is parsed by SymPy or compiled;
   it cannot prove the absence of every bypass, only that none of the corpus passes.
