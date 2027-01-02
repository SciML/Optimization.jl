module OptimizationPRIMA

using OptimizationBase, SciMLBase, Reexport
@reexport using PRIMA
import PRIMA_jll

abstract type PRIMASolvers end

"""
    UOBYQA()

Derivative-free PRIMA optimizer for unconstrained problems using quadratic
approximations.
"""
struct UOBYQA <: PRIMASolvers end

"""
    NEWUOA()

Derivative-free PRIMA optimizer for unconstrained problems using Powell's NEWUOA
algorithm.
"""
struct NEWUOA <: PRIMASolvers end

"""
    BOBYQA()

Derivative-free PRIMA optimizer for bound-constrained problems.
"""
struct BOBYQA <: PRIMASolvers end

"""
    LINCOA()

Derivative-free PRIMA optimizer for bound-constrained problems with linear
constraints.
"""
struct LINCOA <: PRIMASolvers end

"""
    COBYLA()

Derivative-free PRIMA optimizer for constrained problems using linear
approximations.
"""
struct COBYLA <: PRIMASolvers end

export UOBYQA, NEWUOA, BOBYQA, LINCOA, COBYLA

SciMLBase.has_init(::PRIMASolvers) = true
SciMLBase.allowscallback(::PRIMASolvers) = true
SciMLBase.allowsconstraints(::Union{LINCOA, COBYLA}) = true
SciMLBase.allowsbounds(opt::Union{BOBYQA, LINCOA, COBYLA}) = true
SciMLBase.requiresconstraints(opt::COBYLA) = true
SciMLBase.requiresconsjac(opt::COBYLA) = true
SciMLBase.requiresconshess(opt::COBYLA) = true

function OptimizationBase.OptimizationCache(
        prob::SciMLBase.OptimizationProblem,
        opt::PRIMASolvers;
        callback = OptimizationBase.DEFAULT_CALLBACK,
        maxiters::Union{Number, Nothing} = nothing,
        maxtime::Union{Number, Nothing} = nothing,
        abstol::Union{Number, Nothing} = nothing,
        reltol::Union{Number, Nothing} = nothing,
        progress = false,
        verbose = OptimizationBase.OptimizationVerbosity(),
        cache_store_prob::Union{Val{true}, Val{false}} = Val(false),
        kwargs...
    )
    reinit_cache = OptimizationBase.ReInitCache(prob.u0, prob.p)
    num_cons = prob.ucons === nothing ? 0 : length(prob.ucons)
    f_base = if prob.sense === OptimizationBase.MaxSense && !OptimizationBase.supports_sense(opt)
        OptimizationBase.apply_sense(prob.f, prob.sense)
    else
        prob.f
    end
    # the solver may now minimize -f, but its callback should still see f (#858)
    callback = f_base === prob.f ? callback : OptimizationBase.sense_restored_callback(callback)

    if f_base.adtype isa SciMLBase.NoAD && opt isa COBYLA
        throw("We evaluate the jacobian and hessian of the constraints once to automatically detect
        linear and nonlinear constraints, please provide a valid AD backend for using COBYLA.")
    else
        if opt isa COBYLA
            f = OptimizationBase.instantiate_function(
                f_base, reinit_cache.u0, f_base.adtype, reinit_cache.p, num_cons,
                cons_j = true, cons_h = true
            )
        else
            f = OptimizationBase.instantiate_function(
                f_base, reinit_cache.u0, f_base.adtype, reinit_cache.p, num_cons
            )
        end
    end

    processed_verbose = OptimizationBase._process_verbose_param(verbose)

    return OptimizationBase.OptimizationCache(
        opt, f, reinit_cache, prob.lb, prob.ub, prob.lcons,
        prob.ucons, prob.sense,
        progress, callback, nothing,
        OptimizationBase.OptimizationBase.AnalysisResults(nothing, nothing),
        merge((; maxiters, maxtime, abstol, reltol), NamedTuple(kwargs)),
        processed_verbose, cache_store_prob isa Val{true} ? prob : nothing
    )
end

function get_solve_func(opt::PRIMASolvers)
    if opt isa UOBYQA
        return PRIMA.uobyqa
    elseif opt isa NEWUOA
        return PRIMA.newuoa
    elseif opt isa BOBYQA
        return PRIMA.bobyqa
    elseif opt isa LINCOA
        return PRIMA.lincoa
    elseif opt isa COBYLA
        return PRIMA.cobyla
    else
        error("Unknown PRIMA solver type: $(typeof(opt))")
    end
end

function __map_optimizer_args!(
        cache::OptimizationBase.OptimizationCache, opt::PRIMASolvers;
        callback = nothing,
        maxiters::Union{Number, Nothing} = nothing,
        maxtime::Union{Number, Nothing} = nothing,
        abstol::Union{Number, Nothing} = nothing,
        reltol::Union{Number, Nothing} = nothing,
        kwargs...
    )
    kws = (; kwargs...)

    if !isnothing(maxiters)
        kws = (; kws..., maxfun = maxiters)
    end

    if cache.ub !== nothing
        kws = (; kws..., xu = cache.ub, xl = cache.lb)
    end

    if !isnothing(maxtime) || !isnothing(abstol) || !isnothing(reltol)
        error("maxtime, abstol and reltol kwargs not supported in $opt")
    end

    return kws
end

function sciml_prima_retcode(status::PRIMA.Status)
    # PRIMA's own success predicate (PRIMA/src/PRIMA.jl):
    #     issuccess(status) = status == SMALL_TR_RADIUS || status == FTARGET_ACHIEVED
    if status == PRIMA.FTARGET_ACHIEVED || status == PRIMA.SMALL_TR_RADIUS
        return ReturnCode.Success
    elseif status == PRIMA.MAXFUN_REACHED || status == PRIMA.MAXTR_REACHED
        return ReturnCode.MaxIters
    elseif status == PRIMA.NO_SPACE_BETWEEN_BOUNDS ||
            status == PRIMA.ZERO_LINEAR_CONSTRAINT ||
            status == PRIMA.INVALID_INPUT
        return ReturnCode.InitialFailure
    elseif status == PRIMA.NAN_INF_X || status == PRIMA.NAN_INF_F ||
            status == PRIMA.NAN_INF_MODEL
        return ReturnCode.Unstable
    elseif status == PRIMA.DAMAGING_ROUNDING
        return ReturnCode.ConvergenceFailure
    else
        # TRSUBP_FAILED, ASSERTION_FAILS, VALIDATION_FAILS, MEMORY_ALLOCATION_FAILS
        return ReturnCode.Failure
    end
end

function SciMLBase.__solve(cache::OptimizationCache{O}) where {O <: PRIMASolvers}
    iter = 0
    _loss = function (θ)
        x = cache.f(θ, cache.p)
        iter += 1
        opt_state = OptimizationBase.OptimizationState(;
            u = θ, cache.p, objective = x[1], iter
        )
        if cache.callback(opt_state, x...)
            error("Optimization halted by callback.")
        end
        return x[1]
    end

    optfunc = get_solve_func(cache.opt)

    maxiters = OptimizationBase._check_and_convert_maxiters(cache.solver_args.maxiters)
    maxtime = OptimizationBase._check_and_convert_maxtime(cache.solver_args.maxtime)

    kws = __map_optimizer_args!(
        cache, cache.opt; cache.callback,
        maxiters,
        maxtime,
        cache.solver_args...
    )

    t0 = time()
    if cache.opt isa COBYLA
        lineqsinds = Int[]
        linineqsinds = Int[]
        nonlininds = Int[]
        H = [zeros(length(cache.u0), length(cache.u0)) for i in 1:length(cache.lcons)]
        J = zeros(length(cache.lcons), length(cache.u0))

        cache.f.cons_h(H, ones(length(cache.u0)))
        cache.f.cons_j(J, ones(length(cache.u0)))
        for i in eachindex(cache.lcons)
            if iszero(H[i]) && cache.lcons[i] == cache.ucons[i]
                push!(lineqsinds, i)
            elseif iszero(H[i]) && cache.lcons[i] != cache.ucons[i]
                push!(linineqsinds, i)
            elseif isfinite(cache.ucons[i])
                push!(nonlininds, i)
            end
        end
        upper = cache.ucons[nonlininds]
        values = zeros(length(cache.lcons))
        nonlincons = function (x)
            cache.f.cons(values, x)
            residuals = similar(x, length(nonlininds))
            @views residuals .= values[nonlininds] .- upper
            return residuals
        end
        A₁ = J[lineqsinds, :]
        b₁ = cache.lcons[lineqsinds]
        A₂ = J[linineqsinds, :]
        b₂ = cache.ucons[linineqsinds]

        (
            minx,
            inf,
        ) = optfunc(
            _loss,
            cache.u0;
            linear_eq = (A₁, b₁),
            linear_ineq = (A₂, b₂),
            nonlinear_ineq = nonlincons,
            kws...
        )
    else
        (minx, inf) = optfunc(_loss, cache.u0; kws...)
    end
    t1 = time()

    retcode = sciml_prima_retcode(inf.status)
    stats = OptimizationBase.OptimizationStats(; time = t1 - t0, fevals = inf.nf)
    return SciMLBase.build_solution(
        cache, cache.opt, minx,
        inf.fx; retcode,
        stats, original = inf
    )
end

if isdefined(SciMLBase, :alg_spec) && isdefined(SciMLBase, :OptimizationAlgSpec)
    include("alg_specs.jl")
end

end
