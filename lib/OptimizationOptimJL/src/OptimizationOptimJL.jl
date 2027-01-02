module OptimizationOptimJL

using Optim: Optim
# The Optim algorithm names are this package's whole point: `using Optimization,
# OptimizationOptimJL` has to be enough to write `solve(prob, BFGS())`, exactly as the
# docs show. They are re-surfaced by name below rather than by blanket `@reexport`,
# which also dragged in Optim's objective wrappers and its own `optimize`/`maximize`
# driver interface. Everything stays owned and documented upstream in Optim.jl.
using Optim: AcceleratedGradientDescent, BFGS, ConjugateGradient, Fminbox,
    GradientDescent, IPNewton, LBFGS, MomentumGradientDescent, NGMRES, NelderMead,
    Newton, NewtonTrustRegion, OACCEL, ParticleSwarm, SAMIN, SimulatedAnnealing

@doc """
    AcceleratedGradientDescent(; alphaguess, linesearch, manifold)

Construct Optim's Nesterov-style accelerated gradient-descent method. The keyword
arguments configure Optim's initial step estimate, line search, and manifold.
""" AcceleratedGradientDescent

@doc """
    MomentumGradientDescent(; mu = 0.01, alphaguess, linesearch, manifold)

Construct Optim's momentum gradient-descent method with momentum coefficient `mu`. The
remaining keyword arguments configure Optim's initial step estimate, line search, and
manifold.
""" MomentumGradientDescent
# Not re-exported: the optimization API comes from `Optimization`/`OptimizationBase`,
# which the user loads directly. This package's public surface is its own solvers.
using OptimizationBase: OptimizationBase, OptimizationCache
using SciMLBase: SciMLBase, OptimizationFunction, OptimizationProblem
using SparseArrays: SparseArrays

export Optim

# Optim's optimizers; approved via `reexports_allow` in test/qa/qa.jl. Deliberately
# excluded: `Optim.Adam`/`Optim.AdaMax` (the documented `Adam` is Optimisers'; exporting
# both makes the name ambiguous wherever OptimizationOptimisers is also loaded),
# `Optim.LBFGSB` (OptimizationLBFGSB owns `LBFGSB` here), the univariate `Brent`/
# `GoldenSection` (no `OptimizationProblem` dispatches to them), and Optim's objective
# wrappers and `optimize`/`maximize` entry points, which Optimization.jl replaces.
export AcceleratedGradientDescent, BFGS, ConjugateGradient, Fminbox,
    GradientDescent, IPNewton, LBFGS, MomentumGradientDescent, NGMRES, NelderMead,
    Newton, NewtonTrustRegion, OACCEL, ParticleSwarm, SAMIN, SimulatedAnnealing

# Construct a TwiceDifferentiable with Hessian-vector product support for KrylovTrustRegion.
function _make_hv_objective(f, fg!, hv!, x0)
    NLB = Optim.NLSolversBase
    u0_type = eltype(x0)
    F = real(zero(u0_type))
    G = NLB.alloc_DF(x0, F)
    H = NLB.alloc_H(x0, F)
    g! = let fg! = fg!
        function (_g, _x)
            fg!(_g, _x)
            return nothing
        end
    end
    x_f = fill!(similar(x0, u0_type), NaN)
    x_df = fill!(similar(x0, u0_type), NaN)
    x_jvp = fill!(similar(x0, u0_type), NaN)
    v_jvp = fill!(similar(x0, u0_type), NaN)
    x_h = fill!(similar(x0, u0_type), NaN)
    x_hvp = fill!(similar(x0, u0_type), NaN)
    v_hvp = fill!(similar(x0, u0_type), NaN)
    return NLB.TwiceDifferentiable(
        f, g!, fg!, nothing, nothing, nothing, nothing, nothing, hv!,
        F, copy(G), F, copy(H), copy(G),
        x_f, x_df, x_jvp, v_jvp, x_h, x_hvp, v_hvp,
        0, 0, 0, 0, 0
    )
end

SciMLBase.allowsconstraints(::IPNewton) = true
SciMLBase.allowsbounds(opt::Optim.AbstractOptimizer) = true
SciMLBase.allowsbounds(opt::Optim.SimulatedAnnealing) = false
SciMLBase.requiresbounds(opt::Optim.Fminbox) = true
SciMLBase.requiresbounds(opt::Optim.SAMIN) = true

function _optim_retcode(opt_res)
    if Optim.converged(opt_res)
        return SciMLBase.ReturnCode.Success
    elseif Optim.iteration_limit_reached(opt_res)
        return SciMLBase.ReturnCode.MaxIters
    else
        return SciMLBase.ReturnCode.Failure
    end
end

SciMLBase.has_init(opt::Optim.AbstractOptimizer) = true
SciMLBase.has_init(opt::Union{Optim.Fminbox, Optim.SAMIN}) = true
SciMLBase.has_init(opt::Optim.ConstrainedOptimizer) = true

SciMLBase.allowscallback(opt::Optim.AbstractOptimizer) = true
SciMLBase.allowscallback(opt::Union{Optim.Fminbox, Optim.SAMIN}) = true
SciMLBase.allowscallback(opt::Optim.ConstrainedOptimizer) = true
OptimizationBase.supports_sense(
    ::Union{Optim.AbstractOptimizer, Optim.Fminbox, Optim.SAMIN, Optim.ConstrainedOptimizer}
) = true

function SciMLBase.requiresgradient(opt::Optim.AbstractOptimizer)
    return !(opt isa Optim.ZerothOrderOptimizer)
end
SciMLBase.requiresgradient(::IPNewton) = true
SciMLBase.requireshessian(::IPNewton) = true
SciMLBase.requiresconsjac(::IPNewton) = true
SciMLBase.requiresconshess(::IPNewton) = true
function SciMLBase.requireshessian(
        opt::Union{
            Optim.Newton, Optim.NewtonTrustRegion, Optim.KrylovTrustRegion,
        }
    )
    return true
end
SciMLBase.requiresgradient(opt::Optim.Fminbox) = true
SciMLBase.allowsfg(opt::Union{Optim.AbstractOptimizer, Optim.ConstrainedOptimizer, Optim.Fminbox, Optim.SAMIN}) = true

function __map_optimizer_args(
        cache::OptimizationBase.OptimizationCache,
        opt::Union{
            Optim.AbstractOptimizer, Optim.Fminbox,
            Optim.SAMIN, Optim.ConstrainedOptimizer,
        };
        callback = nothing,
        maxiters::Union{Number, Nothing} = nothing,
        local_maxiters::Union{Number, Nothing} = nothing,
        maxtime::Union{Number, Nothing} = nothing,
        abstol::Union{Number, Nothing} = nothing,
        reltol::Union{Number, Nothing} = nothing,
        verbose = false,
        kwargs...
    )
    mapped_args = (; extended_trace = false, show_trace = verbose, kwargs...)

    if !isnothing(abstol)
        mapped_args = (; mapped_args..., f_abstol = abstol)
    end

    if !isnothing(callback)
        mapped_args = (; mapped_args..., callback)
    end

    if !isnothing(maxiters)
        if opt isa Optim.Fminbox
            if !isnothing(local_maxiters)
                mapped_args = (;
                    mapped_args...,
                    outer_iterations = maxiters,
                    iterations = local_maxiters,
                )
            else
                mapped_args = (; mapped_args..., outer_iterations = maxiters)
            end
        else
            mapped_args = (; mapped_args..., iterations = maxiters)
        end
    end

    if !isnothing(local_maxiters) && opt isa Optim.Fminbox
        mapped_args = (; mapped_args..., iterations = local_maxiters)
    end

    if !isnothing(maxtime)
        mapped_args = (; mapped_args..., time_limit = maxtime)
    end

    if !isnothing(reltol)
        mapped_args = (; mapped_args..., f_reltol = reltol)
    end

    return Optim.Options(; mapped_args...)
end

function SciMLBase.__init(
        prob::OptimizationProblem,
        opt::Union{
            Optim.AbstractOptimizer, Optim.Fminbox,
            Optim.SAMIN, Optim.ConstrainedOptimizer,
        };
        callback = OptimizationBase.DEFAULT_CALLBACK,
        maxiters::Union{Number, Nothing} = nothing,
        maxtime::Union{Number, Nothing} = nothing,
        abstol::Union{Number, Nothing} = nothing,
        reltol::Union{Number, Nothing} = nothing,
        progress = false,
        kwargs...
    )
    if !isnothing(prob.lb) || !isnothing(prob.ub)
        if !(opt isa Union{Optim.Fminbox, Optim.SAMIN, Optim.AbstractConstrainedOptimizer})
            if opt isa Optim.ParticleSwarm
                opt = Optim.ParticleSwarm(;
                    lower = prob.lb, upper = prob.ub,
                    opt.n_particles
                )
            else
                if prob.f isa OptimizationFunction &&
                        (!(prob.f.adtype isa SciMLBase.NoAD) || !isnothing(prob.f.grad))
                    opt = Optim.Fminbox(opt)
                else
                    throw(ArgumentError("Fminbox($opt) requires gradients, use `OptimizationFunction` either with a valid AD backend https://docs.sciml.ai/Optimization/stable/API/ad/ or a provided 'grad' function."))
                end
            end
        end
    end

    maxiters = OptimizationBase._check_and_convert_maxiters(maxiters)
    maxtime = OptimizationBase._check_and_convert_maxtime(maxtime)
    return OptimizationCache(
        prob, opt; callback, maxiters, maxtime, abstol,
        reltol, progress,
        kwargs...
    )
end

# Optim's objective wrappers expect mutating gradient callbacks.
function _gradient_callbacks(cache::OptimizationCache{O, true}) where {O}
    return cache.f.grad, cache.f.fg
end

function _gradient_callbacks(cache::OptimizationCache{O, false}) where {O}
    grad! = if cache.f.grad !== nothing
        (G, θ) -> copyto!(G, cache.f.grad(θ, cache.p))
    end
    fg! = if cache.f.fg !== nothing
        function (G, θ)
            y, gradient = cache.f.fg(θ, cache.p)
            if G !== nothing
                copyto!(G, gradient)
            end
            return y
        end
    end
    return grad!, fg!
end

function SciMLBase.__solve(cache::OptimizationCache{O}) where {O <: Optim.AbstractOptimizer}
    local x, cur, state
    !(cache.opt isa Optim.ZerothOrderOptimizer) && cache.f.grad === nothing &&
        error("Use OptimizationFunction to pass the derivatives or automatically generate them with one of the autodiff backends")

    iter_counter = Ref(0)
    function _cb(optim_state)
        iter_counter[] += 1
        θ = cache.opt isa Optim.NelderMead ? optim_state.x_centroid : optim_state.x
        loss_val = SciMLBase.value(optim_state.f_x)
        opt_state = OptimizationBase.OptimizationState(;
            iter = iter_counter[],
            u = θ,
            cache.p,
            objective = loss_val,
            grad = hasproperty(optim_state, :g_x) ? optim_state.g_x : nothing,
            hess = hasproperty(optim_state, :H_x) ? optim_state.H_x : nothing,
            original = optim_state
        )
        cb_call = cache.callback(opt_state, loss_val)
        if !(cb_call isa Bool)
            error("The callback should return a boolean `halt` for whether to stop the optimization process.")
        end
        return cb_call
    end

    _loss = function (θ)
        x = cache.f.f(θ, cache.p)
        __x = first(x)
        return cache.sense === OptimizationBase.MaxSense ? -__x : __x
    end

    grad!, value_gradient! = _gradient_callbacks(cache)
    fg! = if value_gradient! === nothing
        function (G, θ)
            if G !== nothing
                grad!(G, θ)
                if cache.sense === OptimizationBase.MaxSense
                    G .*= -one(eltype(G))
                end
            end
            return _loss(θ)
        end
    elseif cache.sense === OptimizationBase.MaxSense
        function (G, θ)
            y = value_gradient!(G, θ)
            G .*= -one(eltype(G))
            return -y
        end
    else
        value_gradient!
    end

    if cache.opt isa Optim.KrylovTrustRegion
        hv = function (H, θ, v)
            cache.f.hv(H, θ, v)
            return if cache.sense === OptimizationBase.MaxSense
                H .*= -one(eltype(H))
            end
        end
        optim_f = _make_hv_objective(_loss, fg!, hv, cache.u0)
    else
        gg = function (G, θ)
            grad!(G, θ)
            return if cache.sense === OptimizationBase.MaxSense
                G .*= -one(eltype(G))
            end
        end

        hh = function (H, θ)
            cache.f.hess(H, θ)
            return if cache.sense === OptimizationBase.MaxSense
                H .*= -one(eltype(H))
            end
        end
        u0_type = eltype(cache.u0)
        # The default Hessian buffer uses quadratic storage in the number of variables.
        optim_f = if SciMLBase.requireshessian(cache.opt)
            Optim.TwiceDifferentiable(
                _loss, gg, fg!, hh, cache.u0,
                real(zero(u0_type)),
                Optim.NLSolversBase.alloc_DF(
                    cache.u0,
                    real(zero(u0_type))
                ),
                isnothing(cache.f.hess_prototype) ?
                    Optim.NLSolversBase.alloc_H(
                        cache.u0,
                        real(zero(u0_type))
                    ) :
                    similar(cache.f.hess_prototype, u0_type)
            )
        else
            Optim.OnceDifferentiable(
                _loss, gg, fg!, cache.u0,
                real(zero(u0_type)),
                Optim.NLSolversBase.alloc_DF(
                    cache.u0,
                    real(zero(u0_type))
                )
            )
        end
    end

    opt_args = __map_optimizer_args(
        cache, cache.opt; callback = _cb,
        cache.solver_args.maxiters,
        cache.solver_args.maxtime,
        cache.solver_args.abstol,
        cache.solver_args.reltol,
        cache.solver_args...
    )

    t0 = time()
    opt_res = Optim.optimize(optim_f, cache.u0, cache.opt, opt_args)
    t1 = time()
    opt_ret = _optim_retcode(opt_res)
    stats = OptimizationBase.OptimizationStats(;
        opt_res.iterations,
        time = t1 - t0, fevals = opt_res.f_calls, gevals = opt_res.g_calls,
        hevals = opt_res.h_calls
    )
    return SciMLBase.build_solution(
        cache, cache.opt,
        opt_res.minimizer,
        cache.sense === OptimizationBase.MaxSense ? -opt_res.minimum :
            opt_res.minimum; original = opt_res, retcode = opt_ret,
        stats
    )
end

function SciMLBase.__solve(cache::OptimizationCache{O}) where {
        O <: Union{
            Optim.Fminbox, Optim.SAMIN,
        },
    }
    local x, cur, state

    iter_counter = Ref(0)
    inner_opt = cache.opt isa Optim.SAMIN ? cache.opt : cache.opt.method
    function _cb(optim_state)
        iter_counter[] += 1
        θ = inner_opt isa Optim.NelderMead ? optim_state.x_centroid : optim_state.x
        loss_val = SciMLBase.value(optim_state.f_x)
        opt_state = OptimizationBase.OptimizationState(;
            iter = iter_counter[],
            u = θ,
            cache.p,
            objective = loss_val,
            grad = hasproperty(optim_state, :g_x) ? optim_state.g_x : nothing,
            hess = hasproperty(optim_state, :H_x) ? optim_state.H_x : nothing,
            original = optim_state
        )
        cb_call = cache.callback(opt_state, loss_val)
        if !(cb_call isa Bool)
            error("The callback should return a boolean `halt` for whether to stop the optimization process.")
        end
        return cb_call
    end

    _loss = function (θ)
        x = cache.f.f(θ, cache.p)
        __x = first(x)
        return cache.sense === OptimizationBase.MaxSense ? -__x : __x
    end

    grad!, value_gradient! = _gradient_callbacks(cache)
    fg! = if value_gradient! === nothing
        function (G, θ)
            if G !== nothing
                grad!(G, θ)
                if cache.sense === OptimizationBase.MaxSense
                    G .*= -one(eltype(G))
                end
            end
            return _loss(θ)
        end
    elseif cache.sense === OptimizationBase.MaxSense
        function (G, θ)
            y = value_gradient!(G, θ)
            G .*= -one(eltype(G))
            return -y
        end
    else
        value_gradient!
    end

    gg = function (G, θ)
        grad!(G, θ)
        return if cache.sense === OptimizationBase.MaxSense
            G .*= -one(eltype(G))
        end
    end
    optim_f = Optim.OnceDifferentiable(_loss, gg, fg!, cache.u0)

    opt_args = __map_optimizer_args(
        cache, cache.opt; callback = _cb,
        cache.solver_args.maxiters,
        cache.solver_args.maxtime,
        cache.solver_args.abstol,
        cache.solver_args.reltol,
        cache.solver_args...
    )

    t0 = time()
    opt_res = Optim.optimize(optim_f, cache.lb, cache.ub, cache.u0, cache.opt, opt_args)
    t1 = time()
    opt_ret = _optim_retcode(opt_res)
    stats = OptimizationBase.OptimizationStats(;
        opt_res.iterations,
        time = t1 - t0, fevals = opt_res.f_calls, gevals = opt_res.g_calls,
        hevals = opt_res.h_calls
    )
    return SciMLBase.build_solution(
        cache, cache.opt,
        opt_res.minimizer,
        cache.sense === OptimizationBase.MaxSense ? -opt_res.minimum :
            opt_res.minimum;
        original = opt_res, retcode = opt_ret, stats
    )
end

function SciMLBase.__solve(cache::OptimizationCache{O}) where {
        O <:
        Optim.ConstrainedOptimizer,
    }
    local x, cur, state

    iter_counter = Ref(0)
    function _cb(optim_state)
        iter_counter[] += 1
        loss_val = SciMLBase.value(optim_state.f_x)
        opt_state = OptimizationBase.OptimizationState(;
            iter = iter_counter[],
            u = optim_state.x,
            cache.p,
            objective = loss_val,
            grad = hasproperty(optim_state, :g_x) ? optim_state.g_x : nothing,
            hess = hasproperty(optim_state, :H_x) ? optim_state.H_x : nothing,
            original = optim_state
        )
        cb_call = cache.callback(opt_state, loss_val)
        if !(cb_call isa Bool)
            error("The callback should return a boolean `halt` for whether to stop the optimization process.")
        end
        return cb_call
    end

    _loss = function (θ)
        x = cache.f.f(θ, cache.p)
        __x = first(x)
        return cache.sense === OptimizationBase.MaxSense ? -__x : __x
    end

    fg! = if cache.f.fg === nothing
        function (G, θ)
            if G !== nothing
                cache.f.grad(G, θ)
                if cache.sense === OptimizationBase.MaxSense
                    G .*= -one(eltype(G))
                end
            end
            return _loss(θ)
        end
    elseif cache.sense === OptimizationBase.MaxSense
        function (G, θ)
            y = cache.f.fg(G, θ)
            G .*= -one(eltype(G))
            return -y
        end
    else
        cache.f.fg
    end

    gg = function (G, θ)
        cache.f.grad(G, θ)
        return if cache.sense === OptimizationBase.MaxSense
            G .*= -one(eltype(G))
        end
    end

    hh = function (H, θ)
        cache.f.hess(H, θ)
        return if cache.sense === OptimizationBase.MaxSense
            H .*= -one(eltype(H))
        end
    end
    u0_type = eltype(cache.u0)

    optim_f = if SciMLBase.requireshessian(cache.opt)
        Optim.TwiceDifferentiable(
            _loss, gg, fg!, hh, cache.u0,
            real(zero(u0_type)),
            Optim.NLSolversBase.alloc_DF(
                cache.u0,
                real(zero(u0_type))
            ),
            isnothing(cache.f.hess_prototype) ?
                Optim.NLSolversBase.alloc_H(
                    cache.u0,
                    real(zero(u0_type))
                ) :
                similar(cache.f.hess_prototype, u0_type)
        )
    else
        Optim.OnceDifferentiable(
            _loss, gg, fg!, cache.u0,
            real(zero(u0_type)),
            Optim.NLSolversBase.alloc_DF(
                cache.u0,
                real(zero(u0_type))
            )
        )
    end

    cons_hl! = function (h, θ, λ)
        res = [similar(h) for i in 1:length(λ)]
        cache.f.cons_h(res, θ)
        for i in 1:length(λ)
            h .+= λ[i] * res[i]
        end
        return
    end

    lb = cache.lb === nothing ? [] : cache.lb
    ub = cache.ub === nothing ? [] : cache.ub

    optim_fc = if SciMLBase.requireshessian(cache.opt)
        if cache.f.cons !== nothing
            Optim.TwiceDifferentiableConstraints(
                cache.f.cons, cache.f.cons_j,
                cons_hl!,
                lb, ub,
                cache.lcons, cache.ucons
            )
        else
            Optim.TwiceDifferentiableConstraints(lb, ub)
        end
    else
        if cache.f.cons !== nothing
            Optim.OnceDifferentiableConstraints(
                cache.f.cons, cache.f.cons_j,
                lb, ub,
                cache.lcons, cache.ucons
            )
        else
            Optim.OnceDifferentiableConstraints(lb, ub)
        end
    end

    opt_args = __map_optimizer_args(
        cache, cache.opt; callback = _cb,
        cache.solver_args.maxiters,
        cache.solver_args.maxtime,
        cache.solver_args.abstol,
        cache.solver_args.reltol,
        cache.solver_args...
    )

    t0 = time()
    if lb === nothing && ub === nothing && cache.f.cons === nothing
        opt_res = Optim.optimize(optim_f, cache.u0, cache.opt, opt_args)
    else
        opt_res = Optim.optimize(optim_f, optim_fc, cache.u0, cache.opt, opt_args)
    end
    t1 = time()
    opt_ret = _optim_retcode(opt_res)
    stats = OptimizationBase.OptimizationStats(;
        opt_res.iterations,
        time = t1 - t0, fevals = opt_res.f_calls, gevals = opt_res.g_calls,
        hevals = opt_res.h_calls
    )
    return SciMLBase.build_solution(
        cache, cache.opt,
        opt_res.minimizer,
        cache.sense === OptimizationBase.MaxSense ? -opt_res.minimum :
            opt_res.minimum;
        original = opt_res, retcode = opt_ret,
        stats
    )
end

if isdefined(SciMLBase, :alg_spec) && isdefined(SciMLBase, :OptimizationAlgSpec)
    include("alg_specs.jl")
end

end
