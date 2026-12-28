module OptimizationCMAEvolutionStrategy

# Not re-exported: the optimization API comes from `Optimization`/`OptimizationBase`,
# which the user loads directly. This package's public surface is its own solvers.
using OptimizationBase: OptimizationBase, OptimizationCache
using SciMLLogging: @SciMLMessage
using CMAEvolutionStrategy: CMAEvolutionStrategy, xbest, fbest
using SciMLBase: SciMLBase

export CMAEvolutionStrategyOpt

"""
    CMAEvolutionStrategyOpt()

Optimizer wrapper for CMAEvolutionStrategy.jl covariance matrix adaptation.
"""
struct CMAEvolutionStrategyOpt end

SciMLBase.allowscallback(opt::CMAEvolutionStrategyOpt) = true
SciMLBase.allowsbounds(::CMAEvolutionStrategyOpt) = true
SciMLBase.has_init(opt::CMAEvolutionStrategyOpt) = true
SciMLBase.requiresgradient(::CMAEvolutionStrategyOpt) = false
SciMLBase.requireshessian(::CMAEvolutionStrategyOpt) = false
SciMLBase.requiresconsjac(::CMAEvolutionStrategyOpt) = false
SciMLBase.requiresconshess(::CMAEvolutionStrategyOpt) = false

# Map `CMAEvolutionStrategy.Stop.reason` to a `SciMLBase.ReturnCode.T`. The
# reasons come from `CMAEvolutionStrategy/src/stop.jl` — the full set is
# `:maxiter`, `:maxtime`, `:maxfevals`, `:ftarget`, `:xtol`, `:ftol`, `:stagnation`
# (plus `:none` for the pre-termination state).
function _cma_retcode(reason::Symbol)
    if reason === :ftarget || reason === :xtol || reason === :ftol
        return SciMLBase.ReturnCode.Success
    elseif reason === :maxiter || reason === :maxfevals
        return SciMLBase.ReturnCode.MaxIters
    elseif reason === :maxtime
        return SciMLBase.ReturnCode.MaxTime
    elseif reason === :stagnation
        return SciMLBase.ReturnCode.Stalled
    else
        return SciMLBase.ReturnCode.Default
    end
end

function __map_optimizer_args(
        prob::OptimizationBase.OptimizationCache, opt::CMAEvolutionStrategyOpt;
        callback = nothing,
        maxiters::Union{Number, Nothing} = nothing,
        maxtime::Union{Number, Nothing} = nothing,
        abstol::Union{Number, Nothing} = nothing,
        reltol::Union{Number, Nothing} = nothing,
        verbose::Bool = false,
        # `sigma0` is the initial step size; it is the positional `s0` argument of
        # `CMAEvolutionStrategy.minimize`, so it is handled in `__solve` and only
        # captured here to keep it out of the forwarded `kwargs`.
        sigma0 = nothing,
        kwargs...
    )
    if !isnothing(reltol)
        @SciMLMessage(
            lazy"common reltol is currently not used by $(opt)",
            prob.verbose, :unsupported_kwargs
        )
    end

    mapped_args = (; kwargs...)
    mapped_args = (;
        mapped_args...,
        lower = prob.lb,
        upper = prob.ub,
        logger = CMAEvolutionStrategy.BasicLogger(
            prob.u0;
            verbosity = verbose ? 1 : 0,
            callback
        ),
    )

    if !isnothing(maxiters)
        mapped_args = (; mapped_args..., maxiter = maxiters)
    end

    if !isnothing(maxtime)
        mapped_args = (; mapped_args..., maxtime)
    end

    if !isnothing(abstol)
        mapped_args = (; mapped_args..., ftol = abstol)
    end

    return mapped_args
end

function SciMLBase.__solve(cache::OptimizationCache{O}) where {O <: CMAEvolutionStrategyOpt}
    local x, cur, state

    function _cb(opt, y, fvals, perm)
        curr_u = xbest(opt)
        opt_state = OptimizationBase.OptimizationState(;
            iter = length(opt.logger.fmedian),
            u = curr_u,
            cache.p,
            objective = fbest(opt),
            original = opt.logger
        )

        cb_call = cache.callback(opt_state, x...)
        if !(cb_call isa Bool)
            error("The callback should return a boolean `halt` for whether to stop the optimization process.")
        end
        return cb_call
    end

    maxiters = OptimizationBase._check_and_convert_maxiters(cache.solver_args.maxiters)
    maxtime = OptimizationBase._check_and_convert_maxtime(cache.solver_args.maxtime)

    _loss = function (θ)
        x = cache.f(θ, cache.p)
        return first(x)
    end

    opt_args = __map_optimizer_args(
        cache, cache.opt; callback = _cb, cache.solver_args...,
        maxiters,
        maxtime
    )

    sigma0 = get(cache.solver_args, :sigma0, 0.1)

    t0 = time()
    opt_res = CMAEvolutionStrategy.minimize(_loss, cache.u0, sigma0; opt_args...)
    t1 = time()

    opt_ret = _cma_retcode(opt_res.stop.reason)
    stats = OptimizationBase.OptimizationStats(;
        iterations = length(opt_res.logger.fmedian),
        time = t1 - t0,
        fevals = length(opt_res.logger.fmedian)
    )
    return SciMLBase.build_solution(
        cache, cache.opt,
        xbest(opt_res),
        fbest(opt_res); original = opt_res,
        retcode = opt_ret,
        stats
    )
end

if isdefined(SciMLBase, :alg_spec) && isdefined(SciMLBase, :OptimizationAlgSpec)
    include("alg_specs.jl")
end

end
