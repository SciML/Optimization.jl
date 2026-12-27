module OptimizationMetaheuristics

using Metaheuristics
# The Metaheuristics algorithm names are this package's whole point: `using
# Optimization, OptimizationMetaheuristics` has to be enough to write
# `solve(prob, ECA())`, exactly as the docs list them. They are re-surfaced by name
# below rather than by blanket `@reexport`, which also exported `optimize!`/`minimizer`
# /`Options` and the MCDM decision-making surface. Everything stays owned and
# documented upstream in Metaheuristics.jl.
using Metaheuristics: ABC, BRKGA, CCMO, CGSA, CSO, DE, ECA, GA, GRASP, MCCGA,
    MOEAD_DE, NSGA2, NSGA3, PSO, RDEx, SA, SHADE, SMS_EMOA, SPEA2, VND, VNS, WOA, εDE
# Not re-exported: the optimization API comes from `Optimization`/`OptimizationBase`,
# which the user loads directly. This package's public surface is its own solvers.
using OptimizationBase
using SciMLLogging: @SciMLMessage
using SciMLBase

export Metaheuristics

# Metaheuristics' algorithms; approved via `reexports_allow` in test/qa/qa.jl. The
# configuration objects stay qualified as the docs spell them (`Metaheuristics.Options`,
# `Metaheuristics.Information`) — `Options` is far too generic a name to export.
export ABC, BRKGA, CCMO, CGSA, CSO, DE, ECA, GA, GRASP, MCCGA,
    MOEAD_DE, NSGA2, NSGA3, PSO, RDEx, SA, SHADE, SMS_EMOA, SPEA2, VND, VNS, WOA, εDE

SciMLBase.requiresbounds(opt::Metaheuristics.AbstractAlgorithm) = true
SciMLBase.allowsbounds(opt::Metaheuristics.AbstractAlgorithm) = true
SciMLBase.allowscallback(opt::Metaheuristics.AbstractAlgorithm) = false
# Algorithms marked as supporting constraints in the algorithm table of the Metaheuristics.jl
# documentation. The others ignore the constraint violations returned by the objective.
# `BRKGA()` constructs a `GA`.
const ConstrainedAlgorithm = Metaheuristics.Algorithm{
    <:Union{
        CCMO, CSO, DE, ECA, GA, NSGA2, NSGA3, PSO, SA, SHADE, SMS_EMOA, SPEA2, εDE,
    },
}
SciMLBase.allowsconstraints(opt::ConstrainedAlgorithm) = true
SciMLBase.requiresconsjac(opt::Metaheuristics.AbstractAlgorithm) = false
SciMLBase.requiresconshess(opt::Metaheuristics.AbstractAlgorithm) = false
SciMLBase.has_init(opt::Metaheuristics.AbstractAlgorithm) = true

function initial_population!(opt, cache, bounds, f)
    opt_init = deepcopy(opt)
    opt_init.options.iterations = 2
    Metaheuristics.optimize(f, bounds, opt_init)

    pop_size = opt_init.parameters.N
    population_rand = [
        bounds[1, :] +
            rand(length(cache.u0)) .* (bounds[2, :] - bounds[1, :])
            for i in 1:(pop_size - 1)
    ]
    push!(population_rand, cache.u0)
    population_init = [Metaheuristics.create_child(x, f(x)) for x in population_rand]
    prev_status = Metaheuristics.State(
        Metaheuristics.get_best(population_init),
        population_init
    )
    opt.parameters.N = pop_size
    opt.status = prev_status
    return nothing
end

# Return a function mapping `θ` to the constraint values `(g, h)` in the form expected by
# Metaheuristics.jl, i.e., `g(θ) ≤ 0` and `h(θ) = 0`, from `lcons ≤ cons(θ) ≤ ucons`. A
# constraint with `lcons[i] == ucons[i]` is an equality constraint, and every finite bound of
# the remaining constraints is an inequality constraint.
function constraint_violations(cache)
    lcons, ucons = cache.lcons, cache.ucons
    eq = findall(lcons .== ucons)
    upper = findall(i -> lcons[i] != ucons[i] && isfinite(ucons[i]), eachindex(ucons))
    lower = findall(i -> lcons[i] != ucons[i] && isfinite(lcons[i]), eachindex(lcons))
    T = eltype(cache.u0)
    res = zeros(T, length(lcons))
    # The buffers are reused between evaluations, since Metaheuristics.jl copies `g` and `h`
    # into the solution it creates.
    g = zeros(T, length(upper) + length(lower))
    h = zeros(T, length(eq))
    nu = length(upper)
    return function (θ)
        cache.f.cons(res, θ)
        @views g[1:nu] .= res[upper] .- ucons[upper]
        @views g[(nu + 1):end] .= lcons[lower] .- res[lower]
        @views h .= res[eq] .- ucons[eq]
        return g, h
    end
end

function __map_optimizer_args!(
        cache::OptimizationBase.OptimizationCache,
        opt::Metaheuristics.AbstractAlgorithm;
        callback = nothing,
        maxiters::Union{Number, Nothing} = nothing,
        maxtime::Union{Number, Nothing} = nothing,
        abstol::Union{Number, Nothing} = nothing,
        reltol::Union{Number, Nothing} = nothing,
        kwargs...
    )
    for j in kwargs
        if j.first .∈ Ref(propertynames(Metaheuristics.Information()))
            error("Set $(j.first) by directly passing it to Information Structure which is passed to $(typeof(opt)) algorithms when calling solve().")
        elseif j.first .∈ Ref(propertynames(Metaheuristics.Options()))
            setproperty!(opt.options, j.first, j.second)
        elseif j.first in (:use_initial, :pareto_h_tol)
            continue
        else
            error("$(j.first) keyword is not a valid option for $(typeof(opt).super) algorithm.")
        end
    end

    if !isnothing(maxiters)
        opt.options.iterations = maxiters
    end

    if !isnothing(maxtime)
        opt.options.time_limit = maxtime
    end

    if !isnothing(abstol)
        opt.options.f_tol = abstol
    end

    if !isnothing(reltol)
        @SciMLMessage(
            lazy"common reltol is currently not used by $(typeof(opt).super)",
            cache.verbose, :unsupported_kwargs
        )
    end
    return nothing
end

function SciMLBase.__init(
        prob::SciMLBase.OptimizationProblem,
        opt::Metaheuristics.AbstractAlgorithm; use_initial = false,
        callback = OptimizationBase.DEFAULT_CALLBACK,
        progress = false, kwargs...
    )
    return OptimizationCache(
        prob, opt; use_initial,
        callback,
        progress,
        kwargs...
    )
end

function SciMLBase.__solve(cache::OptimizationCache{O}) where {
        O <:
        Metaheuristics.AbstractAlgorithm,
    }
    local x

    maxiters = OptimizationBase._check_and_convert_maxiters(cache.solver_args.maxiters)
    maxtime = OptimizationBase._check_and_convert_maxtime(cache.solver_args.maxtime)

    f = cache.f
    violations = isnothing(f.cons) ? nothing : constraint_violations(cache)
    _loss = function (θ)
        if isa(f, MultiObjectiveOptimizationFunction)
            fx = cache.f(θ, cache.p)
            isnothing(violations) && return fx
            # The objective returns the objective values and its own constraint values
            # `(F, g, h)`, to which the constraints of the problem are appended.
            F, g, h = fx
            gc, hc = violations(θ)
            return F, [g; gc], [h; hc]
        else
            fx = first(cache.f(θ, cache.p))
            isnothing(violations) && return fx
            g, h = violations(θ)
            return fx, g, h
        end
    end

    opt_bounds = nothing
    if !isnothing(cache.lb) & !isnothing(cache.ub)
        opt_bounds = [cache.lb cache.ub]'
    end

    __map_optimizer_args!(
        cache, cache.opt; cache.callback, cache.solver_args...,
        maxiters,
        maxtime
    )

    # `optimize` resumes from `opt.status`, which can lie outside this problem.
    cache.opt.status = Metaheuristics.State(nothing, [])
    multiobjective = isa(f, MultiObjectiveOptimizationFunction)

    if cache.solver_args.use_initial
        initial_population!(cache.opt, cache, opt_bounds, _loss)
    end
    h_tol = cache.opt.options.h_tol

    t0 = time()
    opt_res = Metaheuristics.optimize(_loss, opt_bounds, cache.opt)
    t1 = time()
    stats = OptimizationBase.OptimizationStats(; time = t1 - t0)
    if multiobjective
        entry = first(_metaheuristics_pareto_entries(opt_res, h_tol))
        sol_u, sol_obj = entry.u, entry.objective
        cache = _with_pareto_h_tol(cache, h_tol)
    else
        sol_u, sol_obj = Metaheuristics.minimizer(opt_res), Metaheuristics.minimum(opt_res)
    end
    return SciMLBase.build_solution(cache, cache.opt, sol_u, sol_obj; original = opt_res, stats)
end

# The solution keeps the feasibility tolerance of the solve that produced it, so that
# editing or reusing the algorithm afterwards does not change an old Pareto front.
function _with_pareto_h_tol(cache::OptimizationCache, h_tol)
    return OptimizationCache(
        cache.opt, cache.f, cache.reinit_cache, cache.lb, cache.ub, cache.lcons,
        cache.ucons, cache.sense, cache.progress, cache.callback, cache.manifold,
        cache.analysis_results, merge(cache.solver_args, (; pareto_h_tol = h_tol)),
        cache.verbose, cache.prob
    )
end

_finite_candidate(indiv) =
    all(isfinite, Metaheuristics.get_position(indiv)) && all(isfinite, Metaheuristics.fval(indiv))

_pareto_entry(indiv) =
    (; u = copy(Metaheuristics.get_position(indiv)), objective = copy(Metaheuristics.fval(indiv)))

function _mh_constraint_violation(indiv, h_tol)
    g = Metaheuristics.gval(indiv)
    h = Metaheuristics.hval(indiv)
    all(isfinite, h) || return Inf
    sum_g = foldl((total, gi) -> total + max(0.0, gi), g; init = 0.0)
    sum_h = foldl((total, hi) -> isapprox(hi, 0.0; atol = h_tol) ? total : total + abs(hi), h; init = 0.0)
    return isnan(sum_g) ? Inf : sum_g / max(length(g), 1) + sum_h / max(length(h), 1)
end

function _dominates(a, b)
    length(a) == length(b) ||
        throw(ArgumentError(lazy"Objective vectors must have the same length."))
    strictly_better = false
    for (ai, bi) in zip(a, b)
        ai > bi && return false
        strictly_better |= ai < bi
    end
    return strictly_better
end

function _metaheuristics_pareto_entries(opt_res, h_tol)
    population = filter(_finite_candidate, opt_res.population)
    if isempty(population)
        best = opt_res.best_sol
        if isnothing(best) || !_finite_candidate(best)
            throw(ArgumentError(lazy"Metaheuristics did not return a finite decision vector with a finite objective value."))
        end
        return [_pareto_entry(best)]
    end

    # Compare objectives only after selecting the lowest-violation candidates
    # using the solve-time tolerance.
    violations = map(indiv -> _mh_constraint_violation(indiv, h_tol), population)
    candidates = population[findall(==(minimum(violations)), violations)]
    objectives = Metaheuristics.fval.(candidates)
    front = findall(f -> !any(other -> _dominates(other, f), objectives), objectives)
    entries = map(_pareto_entry, candidates[front])
    kept = empty(entries)
    for entry in entries
        any(==(entry), kept) || push!(kept, entry)
    end
    return kept
end

function OptimizationBase.pareto_solutions(sol, alg::Metaheuristics.AbstractAlgorithm)
    if isnothing(sol.cache) || !(sol.cache.f isa MultiObjectiveOptimizationFunction) ||
            isnothing(sol.original)
        return [(; u = sol.u, objective = sol.objective)]
    end
    h_tol = get(sol.cache.solver_args, :pareto_h_tol, alg.options.h_tol)
    return _metaheuristics_pareto_entries(sol.original, h_tol)
end

if isdefined(SciMLBase, :alg_spec) && isdefined(SciMLBase, :OptimizationAlgSpec)
    include("alg_specs.jl")
end

end
