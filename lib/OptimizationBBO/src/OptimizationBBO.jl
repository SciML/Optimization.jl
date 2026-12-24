module OptimizationBBO

using Reexport
# Not re-exported: the optimization API comes from `Optimization`/`OptimizationBase`,
# which the user loads directly. This package's public surface is its own solvers.
using OptimizationBase
using SciMLBase
using SciMLLogging: @SciMLMessage
using BlackBoxOptim: BlackBoxOptim

abstract type BBO end

SciMLBase.requiresbounds(::BBO) = true
SciMLBase.allowsbounds(::BBO) = true
SciMLBase.allowscallback(opt::BBO) = true
SciMLBase.has_init(opt::BBO) = true

for method in BlackBoxOptim.SingleObjectiveMethodNames
    method_symbol = Symbol(method)
    name = Symbol("BBO_", method_symbol)
    doc = """
        $(name)()

    BlackBoxOptim global optimizer wrapper for the `$(method_symbol)` method.
    """
    @eval begin
        Base.@kwdef struct $name <: BBO
            method = $(QuoteNode(method_symbol))
        end
        export $name
    end
    @eval @doc $doc $name
end

"""
    BBO_borg_moea()

BlackBoxOptim multi-objective global optimizer wrapper using the `borg_moea`
method.
"""
Base.@kwdef struct BBO_borg_moea <: BBO
    method = :borg_moea
end
export BBO_borg_moea

function decompose_trace(opt::BlackBoxOptim.OptRunController, progress)
    if progress
        maxiters = opt.max_steps
        max_time = opt.max_time
        msg = "loss: " *
            sprint(show, BlackBoxOptim.best_fitness(opt), context = :compact => true)
        if iszero(max_time)
            # we stop at either convergence or max_steps
            n_steps = BlackBoxOptim.num_steps(opt)
            Base.@logmsg(
                Base.LogLevel(-1), msg, progress = n_steps / maxiters,
                _id = :OptimizationBBO
            )
        else
            # we stop at either convergence or max_time
            elapsed = BlackBoxOptim.elapsed_time(opt)
            Base.@logmsg(
                Base.LogLevel(-1), msg, progress = elapsed / max_time,
                _id = :OptimizationBBO
            )
        end
    end
    return BlackBoxOptim.best_candidate(opt)
end

function __map_optimizer_args(
        prob::OptimizationCache, opt::BBO;
        callback = nothing,
        maxiters::Union{Number, Nothing} = nothing,
        maxtime::Union{Number, Nothing} = nothing,
        abstol::Union{Number, Nothing} = nothing,
        reltol::Union{Number, Nothing} = nothing,
        verbose::Bool = false,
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
        mapped_args..., Method = opt.method,
        SearchRange = [(prob.lb[i], prob.ub[i]) for i in 1:length(prob.lb)],
    )

    if !isnothing(callback)
        mapped_args = (;
            mapped_args..., CallbackFunction = callback,
            CallbackInterval = 0.0,
        )
    end

    if !isnothing(maxiters)
        mapped_args = (; mapped_args..., MaxSteps = maxiters)
    end

    if !isnothing(maxtime)
        mapped_args = (; mapped_args..., MaxTime = maxtime)
    end

    if !isnothing(abstol)
        mapped_args = (; mapped_args..., MinDeltaFitnessTolerance = abstol)
    end

    if verbose
        mapped_args = (; mapped_args..., TraceMode = :verbose)
    else
        mapped_args = (; mapped_args..., TraceMode = :silent)
    end

    return mapped_args
end

# single objective
map_objective(obj) = obj
# multiobjective
function map_objective(obj::BlackBoxOptim.IndexedTupleFitness)
    return obj.orig
end

function SciMLBase.__solve(cache::OptimizationCache{O}) where {O <: BBO}
    function _cb(trace)
        if cache.callback === OptimizationBase.DEFAULT_CALLBACK
            cb_call = false
        else
            n_steps = BlackBoxOptim.num_steps(trace)
            curr_u = decompose_trace(trace, cache.progress)
            objective = map_objective(BlackBoxOptim.best_fitness(trace))
            opt_state = OptimizationBase.OptimizationState(;
                iter = n_steps,
                u = curr_u,
                cache.p,
                objective,
                original = trace
            )
            cb_call = cache.callback(opt_state, objective)
        end

        if !(cb_call isa Bool)
            error("The callback should return a boolean `halt` for whether to stop the optimization process.")
        end
        if cb_call == true
            BlackBoxOptim.shutdown_optimizer!(trace) #doesn't work
        end

        return cb_call
    end

    maxiters = OptimizationBase._check_and_convert_maxiters(cache.solver_args.maxiters)
    maxtime = OptimizationBase._check_and_convert_maxtime(cache.solver_args.maxtime)

    _loss = function (θ)
        return cache.f(θ, cache.p)
    end

    opt_args = __map_optimizer_args(
        cache, cache.opt;
        callback = cache.callback === OptimizationBase.DEFAULT_CALLBACK ?
            nothing : _cb,
        cache.solver_args...,
        maxiters,
        maxtime
    )

    opt_setup = BlackBoxOptim.bbsetup(_loss; opt_args...)

    # RandomSearcher does not implement set_candidate! in BlackBoxOptim,
    # so skip passing u0 (which bboptimize only uses to seed set_candidate!).
    opt_res = if isnothing(cache.u0) || cache.opt.method === :random_search
        BlackBoxOptim.bboptimize(opt_setup)
    else
        BlackBoxOptim.bboptimize(opt_setup, cache.u0)
    end

    if cache.progress
        # Set progressbar to 1 to finish it
        Base.@logmsg(Base.LogLevel(-1), "", progress = 1, _id = :OptimizationBBO)
    end

    # Use the improved convert function
    opt_ret = OptimizationBase.deduce_retcode(opt_res.stop_reason, cache.verbose)
    stats = OptimizationBase.OptimizationStats(;
        opt_res.iterations,
        time = opt_res.elapsed_time,
        fevals = opt_res.f_calls
    )
    return SciMLBase.build_solution(
        cache, cache.opt,
        BlackBoxOptim.best_candidate(opt_res),
        BlackBoxOptim.best_fitness(opt_res);
        original = opt_res,
        retcode = opt_ret,
        stats
    )
end

function _dominates(a, b, minimizing::Bool)
    length(a) == length(b) ||
        throw(ArgumentError("Objective vectors must have the same length."))
    strictly_better = false
    for (ai, bi) in zip(a, b)
        if minimizing
            ai > bi && return false
            ai < bi && (strictly_better = true)
        else
            ai < bi && return false
            ai > bi && (strictly_better = true)
        end
    end
    return strictly_better
end

function _nondominated_entries(entries, minimizing::Bool)
    finite_entries = filter(e -> all(isfinite, e.objective), entries)
    kept = empty(finite_entries)
    for (i, candidate) in pairs(finite_entries)
        dominated = false
        for (j, other) in pairs(finite_entries)
            i == j && continue
            if _dominates(other.objective, candidate.objective, minimizing)
                dominated = true
                break
            end
        end
        if !dominated &&
                !any(e -> e.u == candidate.u && e.objective == candidate.objective, kept)
            push!(kept, candidate)
        end
    end
    return kept
end

function OptimizationBase.pareto_solutions(sol, ::BBO)
    isnothing(sol.original) && return [(; u = sol.u, objective = sol.objective)]
    fit_scheme = BlackBoxOptim.fitness_scheme(sol.original)
    if !(fit_scheme isa BlackBoxOptim.TupleFitnessScheme)
        return [(; u = sol.u, objective = sol.objective)]
    end
    frontier = BlackBoxOptim.pareto_frontier(sol.original)
    isempty(frontier) && return [(; u = sol.u, objective = sol.objective)]
    entries = [
        (; u = copy(BlackBoxOptim.params(pt)), objective = BlackBoxOptim.fitness(pt))
            for pt in frontier
    ]
    minimizing = BlackBoxOptim.is_minimizing(fit_scheme)
    front = _nondominated_entries(entries, minimizing)
    return isempty(front) ? [(; u = sol.u, objective = sol.objective)] : front
end

if isdefined(SciMLBase, :alg_spec) && isdefined(SciMLBase, :OptimizationAlgSpec)
    include("alg_specs.jl")
end

end
