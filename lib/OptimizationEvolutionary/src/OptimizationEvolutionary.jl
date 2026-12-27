module OptimizationEvolutionary

using Reexport
@reexport using Evolutionary
# Not re-exported: the optimization API comes from `Optimization`/`OptimizationBase`,
# which the user loads directly. This package's public surface is its own solvers.
using OptimizationBase
using SciMLBase

SciMLBase.allowscallback(opt::Evolutionary.AbstractOptimizer) = true
SciMLBase.allowsbounds(opt::Evolutionary.AbstractOptimizer) = true
SciMLBase.allowsconstraints(opt::Evolutionary.AbstractOptimizer) = true
SciMLBase.has_init(opt::Evolutionary.AbstractOptimizer) = true
SciMLBase.requiresgradient(opt::Evolutionary.AbstractOptimizer) = false
SciMLBase.requiresgradient(opt::Evolutionary.NSGA2) = false
SciMLBase.requireshessian(opt::Evolutionary.AbstractOptimizer) = false
SciMLBase.requiresconsjac(opt::Evolutionary.AbstractOptimizer) = false
SciMLBase.requiresconshess(opt::Evolutionary.AbstractOptimizer) = false

decompose_trace(trace::Evolutionary.OptimizationTrace) = last(trace)
decompose_trace(trace::Evolutionary.OptimizationTraceRecord) = trace

# Overload the trace! function to add the population to the trace prior to calling any user-defined trace! method
function Evolutionary.trace!(
        tr, iteration, objfun, state, population,
        method::Evolutionary.AbstractOptimizer, options, curr_time = time()
    )
    dt = Dict{String, Any}()
    dt["time"] = curr_time

    # record current u0. Needed for constructing OptimizationState.
    dt["curr_u"] = population[end]

    # set additional trace value
    Evolutionary.trace!(dt, objfun, state, population, method, options)
    return Evolutionary.update!(
        tr,
        state,
        iteration,
        Evolutionary.value(state),
        dt,
        options.store_trace,
        options.show_trace,
        options.show_every,
        options.callback
    )
end

function __map_optimizer_args(
        cache::OptimizationBase.OptimizationCache,
        opt::Evolutionary.AbstractOptimizer;
        callback = nothing,
        maxiters::Union{Number, Nothing} = nothing,
        maxtime::Union{Number, Nothing} = nothing,
        abstol::Union{Number, Nothing} = nothing,
        reltol::Union{Number, Nothing} = nothing,
        kwargs...
    )
    mapped_args = (; kwargs...)

    if !isnothing(callback)
        mapped_args = (; mapped_args..., callback)
    end

    if !isnothing(maxiters)
        mapped_args = (; mapped_args..., iterations = maxiters)
    end

    if !isnothing(maxtime)
        mapped_args = (; mapped_args..., time_limit = Float64(maxtime))
    end

    if !isnothing(abstol)
        mapped_args = (; mapped_args..., abstol = Float64(abstol))
    end

    if !isnothing(reltol)
        mapped_args = (; mapped_args..., reltol = Float64(reltol))
    end

    return Evolutionary.Options(; mapped_args...)
end

function SciMLBase.__solve(cache::OptimizationCache{O}) where {
        O <:
        Evolutionary.AbstractOptimizer,
    }
    local x, cur, state

    function _cb(trace)
        curr_u = decompose_trace(trace).metadata["curr_u"]
        opt_state = OptimizationBase.OptimizationState(;
            iter = decompose_trace(trace).iteration,
            u = curr_u,
            cache.p,
            objective = x[1],
            original = trace
        )
        cb_call = cache.callback(opt_state, decompose_trace(trace).value...)
        if !(cb_call isa Bool)
            error("The callback should return a boolean `halt` for whether to stop the optimization process.")
        end
        return cb_call
    end

    maxiters = OptimizationBase._check_and_convert_maxiters(cache.solver_args.maxiters)
    maxtime = OptimizationBase._check_and_convert_maxtime(cache.solver_args.maxtime)

    f = cache.f

    _loss = function (θ)
        if isa(f, MultiObjectiveOptimizationFunction)
            x = f(θ, cache.p)
            return x
        else
            x = f(θ, cache.p)
            return first(x)
        end
    end

    opt_args = __map_optimizer_args(
        cache, cache.opt; callback = _cb, cache.solver_args...,
        maxiters,
        maxtime
    )

    t0 = time()
    if isnothing(cache.lb) || isnothing(cache.ub)
        if !isnothing(f.cons)
            c = x -> (res = zeros(length(cache.lcons)); f.cons(res, x); res)
            cons = WorstFitnessConstraints(
                Float64[], Float64[], cache.lcons, cache.ucons,
                c
            )
            if isa(f, MultiObjectiveOptimizationFunction)
                opt_res = Evolutionary.optimize(
                    _loss, _loss(cache.u0), cons, cache.u0, cache.opt, opt_args
                )
            else
                opt_res = Evolutionary.optimize(_loss, cons, cache.u0, cache.opt, opt_args)
            end
        else
            if isa(f, MultiObjectiveOptimizationFunction)
                opt_res = Evolutionary.optimize(
                    _loss, _loss(cache.u0), cache.u0, cache.opt, opt_args
                )
            else
                opt_res = Evolutionary.optimize(_loss, cache.u0, cache.opt, opt_args)
            end
        end
    else
        if !isnothing(f.cons)
            c = x -> (res = zeros(length(cache.lcons)); f.cons(res, x); res)
            cons = WorstFitnessConstraints(cache.lb, cache.ub, cache.lcons, cache.ucons, c)
        else
            cons = BoxConstraints(cache.lb, cache.ub)
        end
        # When bounds are provided, don't pass the initial point to allow
        # Evolutionary.jl to generate a random initial population within the bounds.
        # Passing the initial point causes the population to be copies of that point,
        # which prevents proper exploration of the search space.
        if isa(f, MultiObjectiveOptimizationFunction)
            opt_res = Evolutionary.optimize(_loss, cons, cache.opt, opt_args)
        else
            opt_res = Evolutionary.optimize(_loss, cons, cache.opt, opt_args)
        end
    end
    t1 = time()
    opt_ret = Evolutionary.converged(opt_res) ? SciMLBase.ReturnCode.Success :
        SciMLBase.ReturnCode.Failure
    stats = OptimizationBase.OptimizationStats(;
        opt_res.iterations,
        time = t1 - t0, fevals = opt_res.f_calls
    )
    return if !isa(f, MultiObjectiveOptimizationFunction)
        SciMLBase.build_solution(
            cache, cache.opt,
            Evolutionary.minimizer(opt_res),
            Evolutionary.minimum(opt_res); original = opt_res,
            retcode = opt_ret,
            stats
        )
    else
        ans = Evolutionary.minimizer(opt_res)
        SciMLBase.build_solution(
            cache, cache.opt,
            ans,
            _loss(ans[1]); original = opt_res,
            retcode = opt_ret,
            stats
        )
    end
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

function OptimizationBase.pareto_solutions(sol, ::Evolutionary.AbstractOptimizer)
    if isnothing(sol.cache) || !(sol.cache.f isa MultiObjectiveOptimizationFunction) ||
            isempty(sol.u)
        return [(; u = sol.u, objective = sol.objective)]
    end
    entries = map(sol.u) do u
        obj = sol.cache.f(u, sol.cache.p)
        (; u = copy(u), objective = obj isa AbstractArray ? copy(obj) : obj)
    end
    front = _nondominated_entries(entries, true)
    return isempty(front) ? [first(entries)] : front
end

if isdefined(SciMLBase, :alg_spec) && isdefined(SciMLBase, :OptimizationAlgSpec)
    include("alg_specs.jl")
end

end
