# PETSc.jl

`OptimizationPETSc.jl` wraps the [Tao](https://petsc.org/release/manual/tao/) optimization solvers of
[PETSc](https://petsc.org/) through [PETSc.jl](https://github.com/JuliaParallel/PETSc.jl).
Its Newton methods solve each Newton step with a PETSc Krylov solver and preconditioner on
the problem's exact Hessian, stored as a sparse PETSc matrix, which suits large
bound-constrained problems with a sparse Hessian.

OptimizationPETSc requires Julia 1.12 or later (PETSc.jl 0.5). Problems run serially in
Float64. LinearSolve.jl and NonlinearSolve.jl currently restrict PETSc.jl to 0.4 through
their PETSc extensions, so OptimizationPETSc cannot yet be installed in an environment
that contains either of them (OrdinaryDiffEq.jl depends on LinearSolve.jl).

## Installation: OptimizationPETSc.jl

```julia
import Pkg
Pkg.add("OptimizationPETSc")
```

## Methods

  - `PETScTao(type; options...)`: the Tao solver `type`, such as `"bntr"`, `"bnls"`,
    `"bntl"`, `"tron"`, `"bqnls"` or `"blmvm"`. Each keyword becomes the PETSc option
    `-key value` for that solve only, so any Tao, KSP or PC option can be given, for
    example `PETScTao("bntr"; tao_bnk_pc_type = "jacobi")`. A value of `nothing` gives a
    flag (`tao_view = nothing`). These options take precedence over the defaults and
    common arguments below; global PETSc options (command line, `PETSC_OPTIONS`,
    `PETSc.initialize(...; options)`) do not reach the solve.
  - `TAOTRON(; options...)`: trust-region Newton with gradient projection, `PETScTao("tron"; options...)`.
    A good first choice for bound-constrained problems with a sparse exact Hessian.
  - `TAOBNTR(; options...)`: bounded Newton trust region, `PETScTao("bntr"; options...)`.
  - `TAOBNLS(; options...)`: bounded Newton line search, `PETScTao("bnls"; options...)`.
  - `TAOBQNLS(; options...)`: bounded quasi-Newton (limited-memory BFGS) line search,
    which uses gradients only, `PETScTao("bqnls"; options...)`.

The supported types are the bounded `bntr`, `bnls`, `bntl`, `tron`, `bqnls`, `bqnktr`,
`bqnktl`, `blmvm`, `bncg` and the unconstrained `nls`, `ntr`, `ntl`, `lmvm`, `cg`. Box
constraints (`lb`, `ub`) need a bounded type; the unconstrained types would ignore them,
so passing bounds to one is an error. General constraints are not supported. An Inf or NaN
objective at `u0` raises a `PetscError`; at later trial points the outcome depends on the
type.

The types that need the Hessian (`bntr`, `bnls`, `bntl`, `tron`, `nls`, `ntr`, `ntl`)
take it from the `OptimizationFunction`. Use an `AutoSparse(...)` AD
backend, or pass `hess` with a sparse `hess_prototype`, so PETSc receives the sparsity
pattern; otherwise the Hessian is stored dense.

Two defaults differ from Tao's own:

  - `bnls`, `bntr` and `bntl` precondition the Newton step with an incomplete Cholesky
    factorization (`icc`) of the exact Hessian. Tao's default, `lmvm`, is a quasi-Newton
    approximation that never looks at the Hessian. Override with `tao_bnk_pc_type`.
  - Without `maxiters`, the iteration limit is at least 1000. Tao's own default is 50 for
    the Newton types.

The common arguments map as follows: `maxiters` to `-tao_max_it`, `abstol` to
`-tao_gatol` (gradient norm), `reltol` to `-tao_grtol` (gradient norm relative to the
objective). `maxtime` is checked once per iteration and returns `ReturnCode.MaxTime`. The
`callback` is called with an `OptimizationState` at the start and after each iteration;
returning `true` stops the solve with `ReturnCode.Terminated`. Solves run one at a time,
since PETSc's options and error-handler stacks are global.

## Example: an obstacle problem with a sparse Hessian

```julia
using OptimizationBase, OptimizationPETSc, ForwardDiff

# A membrane fixed at both ends, pulled down by the load p[1] onto the obstacle x >= -0.5
function obstacle(x, p)
    n = length(x)
    h = 1 / (n + 1)
    s = (x[1]^2 + x[n]^2) / (2h)
    for i in 1:(n - 1)
        s += (x[i + 1] - x[i])^2 / (2h)
    end
    return s + h * p[1] * sum(x)
end

n = 1000
optf = OptimizationFunction(obstacle, AutoSparse(AutoForwardDiff()))
prob = OptimizationProblem(optf, zeros(n), [10.0]; lb = fill(-0.5, n), ub = fill(Inf, n))
sol = solve(prob, TAOTRON())

# Any PETSc option can be passed, here a Jacobi preconditioner and Tao's convergence report
sol = solve(prob, TAOBNTR(; tao_bnk_pc_type = "jacobi", tao_converged_reason = nothing))
```
