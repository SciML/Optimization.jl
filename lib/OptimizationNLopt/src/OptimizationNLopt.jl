module OptimizationNLopt

using NLopt: NLopt, Algorithm, Opt
# NLopt names its algorithms `NLopt.LD_LBFGS()` etc. — those constants are not exported
# by NLopt itself, so the documented spelling has always been qualified and the exported
# `NLopt` module binding is what makes it work. `Opt` and `Algorithm` are the two names
# the docs do use bare (`solve(prob, Opt(:LD_LBFGS, 2))`), so they are re-surfaced here.
# NLopt's own solver-driving API (`optimize`, `lower_bounds!`, …) is not: Optimization.jl
# drives the solver, and `optimize` collides with the other wrapped backends.

@doc """
    Algorithm

Enumeration of NLopt algorithm identifiers. Access the identifiers through the `NLopt`
module, for example `NLopt.LD_LBFGS`.
""" Algorithm

@doc """
    Opt(algorithm, n)

Construct an NLopt optimizer for `n` variables using `algorithm`. The algorithm may be
an [`Algorithm`](@ref) value or its symbol, such as `:LD_LBFGS`.
""" Opt
# Not re-exported: the optimization API comes from `Optimization`/`OptimizationBase`,
# which the user loads directly. This package's public surface is its own solvers.
using OptimizationBase: OptimizationBase, OptimizationCache
using SciMLLogging: @SciMLMessage
using SciMLBase: SciMLBase, ReturnCode
using OptimizationBase: deduce_retcode

export NLopt

# Approved via `reexports_allow` in test/qa/qa.jl.
export Algorithm, Opt

(f::NLopt.Algorithm)() = f

SciMLBase.allowsbounds(opt::Union{NLopt.Algorithm, NLopt.Opt}) = true
SciMLBase.has_init(opt::Union{NLopt.Algorithm, NLopt.Opt}) = true
SciMLBase.allowscallback(opt::Union{NLopt.Algorithm, NLopt.Opt}) = true
OptimizationBase.supports_sense(::Union{NLopt.Algorithm, NLopt.Opt}) = true

function SciMLBase.requiresgradient(opt::Union{NLopt.Algorithm, NLopt.Opt})
    # https://github.com/JuliaOpt/NLopt.jl/blob/master/src/NLopt.jl#L18C7-L18C16
    str_opt = string(opt isa NLopt.Algorithm ? opt : opt.algorithm)
    return str_opt[2] != 'N'
end

#interferes with callback handling
# function SciMLBase.allowsfg(opt::Union{NLopt.Algorithm, NLopt.Opt})
#     str_opt = string(opt isa NLopt.Algorithm ? opt : opt.algorithm)
#     return str_opt[2] == 'D'
# end

function SciMLBase.requireshessian(opt::Union{NLopt.Algorithm, NLopt.Opt})
    # https://github.com/JuliaOpt/NLopt.jl/blob/master/src/NLopt.jl#L18C7-L18C16
    str_opt = string(opt isa NLopt.Algorithm ? opt : opt.algorithm)
    return !(str_opt[2] == 'N' || occursin(r"LD_LBFGS|LD_SLSQP", str_opt))
end

function SciMLBase.requiresconsjac(opt::Union{NLopt.Algorithm, NLopt.Opt})
    # https://github.com/JuliaOpt/NLopt.jl/blob/master/src/NLopt.jl#L18C7-L18C16
    str_opt = string(opt isa NLopt.Algorithm ? opt : opt.algorithm)
    return str_opt[3] ∈ ['O', 'I'] || str_opt[5] == 'G'
end

function SciMLBase.allowsconstraints(opt::NLopt.Algorithm)
    str_opt = string(opt)
    return occursin(r"AUGLAG|CCSA|MMA|COBYLA|ISRES|AGS|ORIG_DIRECT|SLSQP", str_opt)
end

function SciMLBase.requiresconsjac(opt::NLopt.Algorithm)
    str_opt = string(opt)
    return occursin(r"AUGLAG|CCSA|MMA|COBYLA|ISRES|AGS|ORIG_DIRECT|SLSQP", str_opt)
end

function SciMLBase.__init(
        prob::SciMLBase.OptimizationProblem, opt::NLopt.Algorithm,
        ; cons_tol = 1.0e-6,
        callback = OptimizationBase.DEFAULT_CALLBACK,
        progress = false, kwargs...
    )
    return OptimizationCache(
        prob, opt; cons_tol, callback, progress,
        kwargs...
    )
end

function __map_optimizer_args!(
        cache::OptimizationBase.OptimizationCache, opt::NLopt.Opt;
        callback = nothing,
        maxiters::Union{Number, Nothing} = nothing,
        maxtime::Union{Number, Nothing} = nothing,
        abstol::Union{Number, Nothing} = nothing,
        reltol::Union{Number, Nothing} = nothing,
        local_method::Union{NLopt.Algorithm, NLopt.Opt, Nothing} = nothing,
        local_maxiters::Union{Number, Nothing} = nothing,
        local_maxtime::Union{Number, Nothing} = nothing,
        local_options::Union{NamedTuple, Nothing} = nothing,
        kwargs...
    )

    # Check if AUGLAG algorithm requires local_method
    if opt.algorithm ∈ (NLopt.LN_AUGLAG, NLopt.LD_AUGLAG, NLopt.AUGLAG) &&
            local_method === nothing
        error(
            "NLopt.$(opt.algorithm) requires a local optimization method. " *
                "Please specify a local_method, e.g., solve(prob, NLopt.$(opt.algorithm)(); " *
                "local_method = NLopt.LN_NELDERMEAD())"
        )
    end

    if local_method !== nothing
        if isa(local_method, NLopt.Opt)
            if ndims(local_method) != length(cache.u0)
                error("Passed local NLopt.Opt optimization dimension does not match OptimizationProblem dimension.")
            end
            local_meth = local_method
        else
            local_meth = NLopt.Opt(local_method, length(cache.u0))
        end

        if !isnothing(local_options)
            for j in Dict(pairs(local_options))
                NLopt.nlopt_set_param(opt, j.first, j.second)
            end
        end

        if !(isnothing(local_maxiters))
            NLopt.maxeval!(local_meth, local_maxiters)
        end

        if !(isnothing(local_maxtime))
            NLopt.maxtime!(local_meth, local_maxtime)
        end

        NLopt.local_optimizer!(opt, local_meth)
    end

    # add optimiser options from kwargs
    for j in kwargs
        if j.first != :cons_tol
            NLopt.nlopt_set_param(opt, j.first, j.second)
        end
    end

    if cache.ub !== nothing
        opt.upper_bounds = cache.ub
    end

    if cache.lb !== nothing
        opt.lower_bounds = cache.lb
    end

    if !(isnothing(maxiters))
        NLopt.maxeval!(opt, maxiters)
    end

    if !(isnothing(maxtime))
        NLopt.maxtime!(opt, maxtime)
    end

    if !isnothing(abstol)
        NLopt.ftol_abs!(opt, abstol)
    end
    if !isnothing(reltol)
        NLopt.ftol_rel!(opt, reltol)
    end

    return nothing
end

function SciMLBase.__solve(cache::OptimizationCache{O}) where {
        O <: Union{
            NLopt.Algorithm, NLopt.Opt,
        },
    }
    local x

    # Check if algorithm requires gradients but none are provided
    opt = cache.opt isa NLopt.Opt ? cache.opt.algorithm : cache.opt
    if SciMLBase.requiresgradient(opt) && isnothing(cache.f.grad)
        throw(
            OptimizationBase.IncompatibleOptimizerError(
                "The NLopt algorithm $(opt) requires gradients, but no gradient function is available. " *
                    "Please use `OptimizationFunction` with an automatic differentiation backend, " *
                    "e.g., `OptimizationFunction(f, AutoForwardDiff())`, or provide gradients manually via the `grad` kwarg."
            )
        )
    end

    _loss = function (θ)
        x = cache.f(θ, cache.p)
        opt_state = OptimizationBase.OptimizationState(; u = θ, cache.p, objective = x[1])
        if cache.callback(opt_state, x...)
            NLopt.force_stop!(opt_setup)
        end
        return x[1]
    end

    fg! = function (θ, G)
        if length(G) > 0
            cache.f.grad(G, θ)
        end
        return _loss(θ)
    end

    opt_setup = if isa(cache.opt, NLopt.Opt)
        if ndims(cache.opt) != length(cache.u0)
            error("Passed NLopt.Opt optimization dimension does not match OptimizationProblem dimension.")
        end
        cache.opt
    else
        NLopt.Opt(cache.opt, length(cache.u0))
    end

    if cache.sense === OptimizationBase.MaxSense
        NLopt.max_objective!(opt_setup, fg!)
    else
        NLopt.min_objective!(opt_setup, fg!)
    end

    if cache.f.cons !== nothing
        eqinds = map((y) -> y[1] == y[2], zip(cache.lcons, cache.ucons))
        ineqinds = map((y) -> y[1] != y[2], zip(cache.lcons, cache.ucons))
        cons_cache = zeros(eltype(cache.u0), sum(eqinds) + sum(ineqinds))
        Jcache = zeros(eltype(cache.u0), sum(ineqinds) + sum(eqinds), length(cache.u0))
        evalcons = function (θ, ineqoreq)
            cache.f.cons(cons_cache, θ)
            if ineqoreq == :eq
                return @view(cons_cache[eqinds])
            else
                return @view(cons_cache[ineqinds])
            end
        end

        evalconj = function (θ, ineqoreq)
            cache.f.cons_j(Jcache, θ)
            if ineqoreq == :eq
                return @view(Jcache[eqinds, :])'
            else
                return @view(Jcache[ineqinds, :])'
            end
        end

        if sum(ineqinds) > 0
            ineqcons = function (res, θ, J)
                res .= copy(evalcons(θ, :ineq))
                return if length(J) > 0
                    J .= copy(evalconj(θ, :ineq))
                end
            end
            NLopt.inequality_constraint!(
                opt_setup, ineqcons, [cache.solver_args.cons_tol for i in 1:sum(ineqinds)]
            )
        end
        if sum(eqinds) > 0
            eqcons = function (res, θ, J)
                res .= copy(evalcons(θ, :eq))
                return if length(J) > 0
                    J .= copy(evalconj(θ, :eq))
                end
            end
            NLopt.equality_constraint!(
                opt_setup, eqcons, [cache.solver_args.cons_tol for i in 1:sum(eqinds)]
            )
        end
    end

    maxiters = OptimizationBase._check_and_convert_maxiters(cache.solver_args.maxiters)
    maxtime = OptimizationBase._check_and_convert_maxtime(cache.solver_args.maxtime)

    __map_optimizer_args!(
        cache, opt_setup; cache.callback, maxiters,
        maxtime,
        cache.solver_args...
    )

    t0 = time()
    (minf, minx, ret) = NLopt.optimize(opt_setup, cache.u0)
    t1 = time()
    retcode = deduce_retcode(ret)

    if retcode == ReturnCode.Failure
        @SciMLMessage(lazy"NLopt failed to converge: $(ret)", cache.verbose, :convergence_failure)
    end
    stats = OptimizationBase.OptimizationStats(; time = t1 - t0)
    return SciMLBase.build_solution(
        cache, cache.opt, minx,
        minf; original = opt_setup, retcode,
        stats
    )
end

if isdefined(SciMLBase, :alg_spec) && isdefined(SciMLBase, :OptimizationAlgSpec)
    include("alg_specs.jl")
end

end
