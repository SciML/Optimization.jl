isa_dataiterator(data) = false

struct AnalysisResults{O, C}
    objective::O
    constraints::C
end

"""
    OptimizationCache(prob::OptimizationProblem, opt; kwargs...)

Prepared optimization problem state used by cache-based solvers.

`OptimizationCache` stores the selected optimizer, instantiated objective and
constraint functions, bounds, constraint limits, callbacks, verbosity settings,
and solver keyword arguments. Use [`init`](@ref) to construct caches through the
public solver interface.

# Arguments

- `prob`: the optimization problem to prepare.
- `opt`: the selected optimization algorithm.

# Keyword Arguments

- `callback`: callback invoked after an optimization step.
- `save_state`: function of the state to save; see [`state_trajectory`](@ref).
- `save_every`: save every `save_every`-th callback call.
- `maxiters`: maximum number of iterations.
- `maxtime`: maximum runtime in seconds.
- `abstol`: absolute tolerance.
- `reltol`: relative tolerance.
- `progress`: whether to display progress information.
- `structural_analysis`: whether to perform structural analysis of the objective.
- `manifold`: manifold used for the optimization variables.
- `verbose`: verbosity setting or solver-specific verbosity value.
- `cache_store_prob`: `Val(true)` stores `prob` in `cache.prob`. The default
  `Val(false)` sets the field to `nothing`.
- `kwargs...`: solver-specific options.

# Fields

The fields store the instantiated objective, bounds, constraints, callback,
solver options, and progress state. Concrete solver caches may add fields, so
solver implementations should expose their supported state through methods
rather than requiring callers to access fields directly.

With `cache_store_prob = Val(true)`, `cache.prob` is the `OptimizationProblem`
the cache was built from, with the objective, constraints, and parameters as
given. On a solution, retrieve it as `sol.cache.prob`. The cache type then
depends on the problem type. `reinit!` updates the current values in `cache.u0`
and `cache.p` while preserving the retained problem. Solver-specific state can
retain its own reference to the problem.

# Examples

```julia
cache = OptimizationCache(prob, alg; maxiters = 100)
sol = solve!(cache)
```
"""
struct OptimizationCache{
        O, IIP, F <: SciMLBase.AbstractOptimizationFunction{IIP},
        RC, LB, UB, LC, UC, S, P, C, M, V, PR,
    } <:
    SciMLBase.AbstractOptimizationCache
    opt::O
    f::F
    reinit_cache::RC
    lb::LB
    ub::UB
    lcons::LC
    ucons::UC
    sense::S
    progress::P
    callback::C
    manifold::M
    analysis_results::AnalysisResults
    solver_args::NamedTuple
    verbose::V
    prob::PR
end

function OptimizationCache(
        opt, f, reinit_cache, lb, ub, lcons, ucons, sense, progress, callback,
        manifold, analysis_results, solver_args, verbose
    )
    return OptimizationCache(
        opt, f, reinit_cache, lb, ub, lcons, ucons, sense, progress, callback,
        manifold, analysis_results, solver_args, verbose, nothing
    )
end

function OptimizationCache(
        prob::SciMLBase.OptimizationProblem, opt;
        callback = DEFAULT_CALLBACK,
        save_state = nothing,
        save_every::Integer = 1,
        maxiters::Union{Number, Nothing} = nothing,
        maxtime::Union{Number, Nothing} = nothing,
        abstol::Union{Number, Nothing} = nothing,
        reltol::Union{Number, Nothing} = nothing,
        progress = false,
        structural_analysis = false,
        manifold = nothing,
        verbose = OptimizationVerbosity(),
        cache_store_prob::Union{Val{true}, Val{false}} = Val(false),
        kwargs...
    )
    prob_f, prob_p = despecialize(prob.f, prob.p)
    if isa_dataiterator(prob_p)
        reinit_cache = OptimizationBase.ReInitCache(prob.u0, iterate(prob_p)[1])
        reinit_cache_passedon = OptimizationBase.ReInitCache(prob.u0, prob_p)
    else
        reinit_cache = OptimizationBase.ReInitCache(prob.u0, prob_p)
        reinit_cache_passedon = reinit_cache
    end

    num_cons = prob.ucons === nothing ? 0 : length(prob.ucons)

    # Check if verbose is a solver-specific type (not OptimizationVerbosity-related)
    # If so, pass it through to solver_args and use default OptimizationVerbosity
    if !(
            verbose isa Bool || verbose isa OptimizationVerbosity ||
                verbose isa SciMLLogging.AbstractVerbosityPreset
        )
        # Solver-specific verbosity type (e.g., MadNLP.LogLevels)
        kwargs = merge(NamedTuple(kwargs), (; verbose))
        processed_verbose = OptimizationVerbosity()
    else
        processed_verbose = _process_verbose_param(verbose)
    end

    needs_second_order_ad =
        (SciMLBase.requireshessian(opt) && prob.f.hess === nothing) ||
        (SciMLBase.requiresconshess(opt) && prob.f.cons_h === nothing) ||
        (SciMLBase.requireslagh(opt) && prob.f.lag_h === nothing)

    if !(
            prob.f.adtype isa DifferentiationInterface.SecondOrder ||
                prob.f.adtype isa AutoSparse{<:DifferentiationInterface.SecondOrder} ||
                prob.f.adtype isa AutoZygote || prob.f.adtype isa AutoReactant
        ) &&
            needs_second_order_ad
        @SciMLMessage(
            lazy"The selected optimization algorithm requires second order derivatives, but `SecondOrder` ADtype was not provided. So a `SecondOrder` with $(prob.f.adtype) for both inner and outer will be created, this can be suboptimal and not work in some cases so an explicit `SecondOrder` ADtype is recommended.",
            processed_verbose, :missing_second_order_ad
        )
    elseif prob.f.adtype isa AutoZygote && needs_second_order_ad
        @SciMLMessage(
            lazy"The selected optimization algorithm requires second order derivatives, but `AutoZygote` ADtype was provided. So a `SecondOrder` with `AutoZygote` for inner and `AutoForwardDiff` for outer will be created, for choosing another pair an explicit `SecondOrder` ADtype is recommended.",
            processed_verbose, :incompatible_ad_backend
        )
    end

    f_base = if prob.sense === SciMLBase.MaxSense && !supports_sense(opt)
        apply_sense(prob_f, prob.sense)
    else
        prob_f
    end

    f = OptimizationBase.instantiate_function(
        f_base, reinit_cache, f_base.adtype, num_cons;
        g = SciMLBase.requiresgradient(opt), h = SciMLBase.requireshessian(opt),
        hv = SciMLBase.requireshessian(opt), fg = SciMLBase.allowsfg(opt),
        fgh = SciMLBase.allowsfgh(opt), cons_j = SciMLBase.requiresconsjac(opt), cons_h = SciMLBase.requiresconshess(opt),
        cons_vjp = _request_cons_vjp(opt, f_base), cons_jvp = _request_cons_jvp(opt, f_base),
        lag_h = SciMLBase.requireslagh(opt)
    )

    if structural_analysis
        obj_res, cons_res = symify_cache(f, prob, num_cons, manifold)
    else
        obj_res = nothing
        cons_res = nothing
    end

    return OptimizationCache(
        opt, f, reinit_cache_passedon, prob.lb, prob.ub, prob.lcons,
        prob.ucons, prob.sense,
        progress,
        despecialize_callback(prob.f, _state_saving_callback(callback, save_state, save_every)),
        manifold,
        AnalysisResults(obj_res, cons_res),
        merge((; maxiters, maxtime, abstol, reltol), NamedTuple(kwargs)),
        processed_verbose, stored_prob(cache_store_prob, prob)
    )
end

stored_prob(::Val{true}, prob) = prob
stored_prob(::Val{false}, prob) = nothing

function SciMLBase.__init(
        prob::SciMLBase.OptimizationProblem, opt;
        callback = DEFAULT_CALLBACK,
        maxiters::Union{Number, Nothing} = nothing,
        maxtime::Union{Number, Nothing} = nothing,
        abstol::Union{Number, Nothing} = nothing,
        reltol::Union{Number, Nothing} = nothing,
        progress = false,
        verbose = OptimizationVerbosity(),
        kwargs...
    )
    return OptimizationCache(
        prob, opt; maxiters, maxtime, abstol, callback,
        reltol, progress, verbose,
        kwargs...
    )
end

SciMLBase.isinplace(::OptimizationCache{o, iip}) where {o, iip} = iip

# Wrapper for fields that may change in `reinit!(cache)` of a cache.
mutable struct ReInitCache{uType, P}
    u0::uType
    p::P
end
