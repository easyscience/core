# Spec draft: keep the full covariance matrix of a fit

Status: brainstorm, nothing implemented.

## Why

A fit gives a covariance matrix of the free parameters. `Parameter`
keeps only its diagonal (the variance). Anything computed from two
fitted parameters at once then ignores the correlation between them. In
QENS the width of every spectrum depends on `D` and `tau`, which are
strongly correlated, so the error of each width is wrong in stock and in
`fast` today.

## What to store

- `FitResults.covariance`: float64 array `(n, n)` for the free
  parameters, in the order of `FitResults.p`. `None` when the fit could
  not form it (singular `J^T J`, fewer points than parameters, failed
  Hessian).
- `FitResults.parameter_names`: the unique names that label the rows and
  columns, so the matrix is usable without the fitter.
- Scale: the same one as the variances
  (`inv(J^T J) * chi2 / max(1, N - n)`), so the diagonal equals the
  variances written to the parameters.

## Where it comes from

- lmfit engine: `result.covar` of the minimizer result, reordered to the
  free-parameter order. lmfit only has it when it reports error bars.
- scipy engine: the matrix already computed for the standard errors;
  keep it instead of taking the diagonal only.
- Parameters at a bound: the matrix is computed as for any other
  parameter. Mark this in the docstring; it is not validated against
  lmfit.

## How it is used

1. Variance of a dependent: replace `sum_i (df/dx_i)^2 var_i` by
   `grad^T Sigma grad`, with the gradient from the SymPy derivative that
   is already computed. The leaves are the free parameters, so the
   sub-matrix is picked by name. Leaves that are not free (fixed, or set
   by the user with a variance only) get zero covariance with
   everything.
2. A helper for users: `FitResults.correlation()` and
   `FitResults.sub_covariance(names)`.
3. No change for models without dependents.

## Decisions to take

| question                                                      | proposal                                                                                                                                                                                                                 |
| ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Does `Parameter` also remember its covariance with others?    | No. It would go stale on any later set. Keep it on `FitResults` only.                                                                                                                                                    |
| What happens to a dependent's variance after the next setter? | Unchanged from today: stock recomputes it from Scipp. Document it.                                                                                                                                                       |
| Several fits touch the same parameters?                       | The matrix belongs to one fit; `apply_exact_variances` takes it as an argument.                                                                                                                                          |
| Multi-spectrum fits                                           | One matrix over all free parameters of the joint fit. `MultiFitter` returns one `FitResults` per dataset; every one points to the same matrix object, so the names label the joint parameter set, not the dataset's own. |
| Memory                                                        | n^2 floats; 1000 parameters is 8 MB.                                                                                                                                                                                     |
| Serialization                                                 | Not part of `Parameter.to_dict`; `FitResults` is not serialized today.                                                                                                                                                   |

## Checks

- With a diagonal matrix the result equals today's exact variance.
- On a diamond dependency the result is `49 var(m)`.
- A Monte Carlo draw from `N(theta, Sigma)` through the dependent
  expression agrees with `grad^T Sigma grad` for a linear expression to
  within sampling error, and for QENS widths to a few percent.
- The diagonal of `FitResults.covariance` equals the variances written
  to the parameters.
