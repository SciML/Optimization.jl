module OptimizationPolyalgorithms

# Not re-exported: the optimization API comes from `Optimization`/`OptimizationBase`,
# which the user loads directly. This package's public surface is its own solvers.
using OptimizationBase: OptimizationBase
using SciMLBase: SciMLBase, OptimizationProblem, remake
using OptimizationOptimJL: OptimizationOptimJL
using OptimizationOptimisers: OptimizationOptimisers, Optimisers

"""
    PolyOpt()

Polyalgorithm that selects or sequences first-order and quasi-Newton optimizers
for Optimization.jl problems.
"""
struct PolyOpt end

SciMLBase.allowscallback(::PolyOpt) = SciMLBase.allowscallback(Optimisers.Adam) &&
    SciMLBase.allowscallback(OptimizationOptimJL.Optim.BFGS)
SciMLBase.requiresgradient(opt::PolyOpt) = true

function SciMLBase.__solve(
        prob::OptimizationProblem,
        opt::PolyOpt,
        args...;
        maxiters = nothing,
        kwargs...
    )
    loss, θ = x -> prob.f(x, prob.p), prob.u0
    deterministic = first(loss(θ)) == first(loss(θ))

    if (!isempty(args) || !deterministic) && maxiters === nothing
        error("Automatic optimizer determination requires deterministic loss functions (and no data) or maxiters must be specified.")
    end

    return if isempty(args) && deterministic && prob.lb === nothing && prob.ub === nothing
        # If deterministic then Adam -> finish with BFGS
        if maxiters === nothing
            res1 = OptimizationBase.solve(
                prob, Optimisers.Adam(0.01), args...; maxiters = 300,
                kwargs...
            )
        else
            res1 = OptimizationBase.solve(
                prob, Optimisers.Adam(0.01), args...; maxiters,
                kwargs...
            )
        end

        optprob2 = remake(prob, u0 = res1.u)
        res1 = OptimizationBase.solve(
            optprob2, OptimizationOptimJL.Optim.BFGS(initial_stepnorm = 0.01), args...;
            maxiters, kwargs...
        )
    elseif isempty(args) && deterministic
        res1 = OptimizationBase.solve(
            prob, OptimizationOptimJL.Optim.BFGS(initial_stepnorm = 0.01), args...; maxiters,
            kwargs...
        )
    else
        res1 = OptimizationBase.solve(prob, Optimisers.Adam(0.1), args...; maxiters, kwargs...)
    end
end

export PolyOpt

if isdefined(SciMLBase, :alg_spec) && isdefined(SciMLBase, :OptimizationAlgSpec)
    include("alg_specs.jl")
end

end
