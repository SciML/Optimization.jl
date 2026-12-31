using OptimizationOptimisers, ForwardDiff, OptimizationBase
using CommonSolve: solve
using Optimisers
using SciMLBase: OptimizationFunction, OptimizationProblem
using Test
using Zygote
using Lux, MLUtils, Random, ComponentArrays, Printf, MLDataDevices
import SciMLBase

@testset "OptimizationOptimisers.jl" begin
    @testset "Sense wrapping" begin
        x0 = [5.0, 5.0]
        linear_obj(x, p) = x[1] + x[2]
        function linear_grad!(G, x, p)
            G[1] = 1.0
            G[2] = 1.0
            return G
        end
        optf = OptimizationFunction(
            linear_obj, OptimizationBase.AutoZygote(); grad = linear_grad!
        )
        prob_max = OptimizationProblem(optf, x0, nothing; sense = OptimizationBase.MaxSense)
        cache = OptimizationBase.OptimizationCache(prob_max, Optimisers.Adam())
        G = zeros(2)
        @test isapprox(cache.f.f(x0, nothing), -10.0; atol = 1.0e-12)
        cache.f.grad(G, x0, nothing)
        @test isapprox(G[1], -1.0; atol = 1.0e-12)
        @test isapprox(G[2], -1.0; atol = 1.0e-12)
    end

    rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
    x0 = zeros(2)
    _p = [1.0, 100.0]
    l1 = rosenbrock(x0, _p)

    optprob = OptimizationFunction(rosenbrock, OptimizationBase.AutoZygote())

    prob = OptimizationProblem(optprob, x0, _p)

    prob = OptimizationProblem(optprob, x0, _p)
    sol = solve(prob, Optimisers.Adam(), maxiters = 1000, progress = false)
    @test 10 * sol.objective < l1

    x0 = 2 * ones(ComplexF64, 2)
    _p = ones(2)
    sumfunc(x0, _p) = sum(abs2, (x0 - _p))
    l1 = sumfunc(x0, _p)

    optprob = OptimizationFunction(sumfunc, OptimizationBase.AutoZygote())

    prob = OptimizationProblem(optprob, x0, _p)

    sol = solve(prob, Optimisers.Adam(), maxiters = 1000)
    @test 10 * sol.objective < l1
    @test sol.stats.iterations == 1000
    @test sol.stats.fevals == 1000
    @test sol.stats.gevals == 1000

    @testset "epochs & maxiters" begin
        optprob = SciMLBase.OptimizationFunction(
            (u, data) -> sum(u) + sum(data), OptimizationBase.AutoZygote()
        )
        prob = SciMLBase.OptimizationProblem(
            optprob, ones(2), MLUtils.DataLoader(ones(2, 2))
        )
        @test_throws ArgumentError("The number of iterations must be specified with either the epochs or maxiters kwarg. Where maxiters = epochs * length(data).") solve(
            prob, Optimisers.Adam()
        )
        @test_throws ArgumentError("Both maxiters and epochs were passed but maxiters != epochs * length(data).") solve(
            prob, Optimisers.Adam(), epochs = 2, maxiters = 2
        )
        sol = solve(prob, Optimisers.Adam(), epochs = 2)
        @test sol.stats.iterations == 4
        sol = solve(prob, Optimisers.Adam(), maxiters = 2)
        @test sol.stats.iterations == 2
        sol = solve(prob, Optimisers.Adam(), epochs = 2, maxiters = 4)
        @test sol.stats.iterations == 4
        @test_throws AssertionError("The number of iterations must be specified with either the epochs or maxiters kwarg. Where maxiters = epochs * length(data).") solve(
            prob, Optimisers.Adam(), maxiters = 3
        )
    end

    @testset "cache" begin
        objective(x, p) = (p[1] - x[1])^2
        x0 = zeros(1)
        p = [1.0]

        prob = OptimizationProblem(
            OptimizationFunction(
                objective,
                OptimizationBase.AutoForwardDiff()
            ), x0,
            p
        )
        cache = OptimizationBase.init(prob, Optimisers.Adam(0.1), maxiters = 1000)
        sol = OptimizationBase.solve!(cache)
        @test sol.u ≈ [1.0] atol = 1.0e-3

        cache = OptimizationBase.reinit!(cache; p = [2.0])
        sol = OptimizationBase.solve!(cache)
        @test sol.u ≈ [2.0] atol = 1.0e-3

        # No AD, user-supplied gradient: gradient and objective must both see the new `p`.
        grad!(G, x, p) = (G[1] = -2 * (p[1] - x[1]); nothing)
        prob = OptimizationProblem(OptimizationFunction(objective; grad = grad!), x0, p)
        cache = OptimizationBase.init(prob, Optimisers.Adam(0.1), maxiters = 1000)
        @test OptimizationBase.solve!(cache).u ≈ [1.0] atol = 1.0e-3
        cache = OptimizationBase.reinit!(cache; p = [2.0])
        @test OptimizationBase.solve!(cache).u ≈ [2.0] atol = 1.0e-3
    end

    @testset "callback" begin
        x0 = zeros(2)
        _p = [1.0, 100.0]

        optprob = OptimizationFunction(rosenbrock, OptimizationBase.AutoZygote())

        prob = OptimizationProblem(optprob, x0, _p)
        function callback(state, l)
            Optimisers.adjust!(state.original, 0.1 / state.iter)
            return false
        end
        sol = solve(
            prob,
            Optimisers.Adam(0.1);
            maxiters = 1000,
            progress = false,
            callback
        )
    end

    @testset "Objective evaluations" begin
        objective_calls = Ref(0)
        fg_calls = Ref(0)
        function counted_objective(x, p)
            objective_calls[] += 1
            return sum(abs2, x)
        end
        function counted_fg!(G, x, p)
            fg_calls[] += 1
            G .= 2 .* x
            return sum(abs2, x)
        end

        optf = OptimizationFunction(counted_objective; fg = counted_fg!)
        prob = OptimizationProblem(optf, ones(2), nothing)
        sol = solve(prob, Optimisers.Adam(); maxiters = 3, save_best = false)

        @test sol.stats.iterations == 3
        @test fg_calls[] == sol.stats.iterations
        @test objective_calls[] == 0

        objective_calls[] = 0
        fg_calls[] = 0
        sol = solve(prob, Optimisers.Adam(); maxiters = 0.4, save_best = false)

        @test sol.stats.iterations == 0
        @test sol.stats.fevals == objective_calls[] == 1
        @test fg_calls[] == 0

        inf_objective_calls = Ref(0)
        inf_fg_calls = Ref(0)
        function inf_objective(x, p)
            inf_objective_calls[] += 1
            return Inf32
        end
        function inf_fg!(G, x, p)
            inf_fg_calls[] += 1
            G .= 0
            return Inf32
        end

        inf_optf = OptimizationFunction(inf_objective; fg = inf_fg!)
        inf_prob = OptimizationProblem(inf_optf, ones(Float32, 2), nothing)
        inf_sol = solve(inf_prob, Optimisers.Adam(); maxiters = 1, save_best = false)

        @test isinf(inf_sol.objective)
        @test inf_sol.objective isa Float32
        @test inf_sol.stats.iterations == 1
        @test inf_sol.stats.fevals == 1
        @test inf_objective_calls[] == 0
        @test inf_fg_calls[] == 1
    end

    @test_throws ArgumentError sol = solve(prob, Optimisers.Adam())
end

@testset "Minibatching" begin
    x = rand(Float32, 10000)
    y = sin.(x)
    data = MLUtils.DataLoader((x, y), batchsize = 100)

    # Define the neural network
    model = Chain(Dense(1, 32, tanh), Dense(32, 1))
    ps, st = Lux.setup(Random.default_rng(), model)
    ps_ca = ComponentArray(ps)
    smodel = StatefulLuxLayer{true}(model, nothing, st)

    function callback(state, l)
        state.iter % 25 == 1 && Printf.@printf "Iteration: %5d, Loss: %.6e\n" state.iter l
        return l < 1.0e-4
    end

    function loss(ps, data)
        ypred = [smodel([data[1][i]], ps)[1] for i in eachindex(data[1])]
        return sum(abs2, ypred .- data[2])
    end

    optf = OptimizationFunction(loss, AutoZygote())
    prob = OptimizationProblem(optf, ps_ca, data)

    res = OptimizationBase.solve(prob, Optimisers.Adam(), epochs = 50)

    @test res.stats.iterations == 50 * length(data)
    @test res.stats.fevals == 50 * length(data)
    @test res.stats.gevals == 50 * length(data)

    res = OptimizationBase.solve(prob, Optimisers.Adam(); callback, epochs = 100)

    @test res.objective < 1.0e-3

    data = CPUDevice()(data)
    optf = OptimizationFunction(loss, AutoZygote())
    prob = OptimizationProblem(optf, ps_ca, data)

    res = OptimizationBase.solve(prob, Optimisers.Adam(); callback, epochs = 10000)

    @test res.objective < 1.0e-4
end

@testset "NaN/Inf gradient handling" begin
    # Test that optimizer skips updates when gradients contain NaN or Inf
    # Function that can produce NaN due to sqrt of negative number
    function weird_nan_function(x, p)
        val = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
        # sqrt of a value that can become negative produces NaN
        val += sqrt(max(x[1], 0.0)) * 0.01
        return val
    end

    x0 = [-0.5, 0.1]  # Start with negative x[1] to trigger sqrt of negative
    _p = [1.0, 100.0]

    optprob = OptimizationFunction(weird_nan_function, OptimizationBase.AutoZygote())
    prob = OptimizationProblem(optprob, x0, _p)

    # Should not throw error and should complete all iterations
    sol = solve(prob, Optimisers.Adam(0.01), maxiters = 50, progress = false)

    # Verify solution completed all iterations
    @test sol.stats.iterations == 50

    # Verify parameters are not NaN (would be NaN if updates were applied with NaN gradients)
    @test all(!isnan, sol.u)
    @test all(isfinite, sol.u)

    # Function with 1/x that can produce Inf gradient when x is very small
    function weird_inf_function(x, p)
        val = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
        # 1/(x[1] + 0.01) can have very large gradient near x[1] = -0.01
        val += 0.01 / (abs(x[1] - 0.1) + 1.0e-8)
        return val
    end

    optprob_inf = OptimizationFunction(weird_inf_function, OptimizationBase.AutoZygote())
    prob_inf = OptimizationProblem(optprob_inf, x0, _p)

    sol_inf = solve(prob_inf, Optimisers.Adam(0.01), maxiters = 50, progress = false)

    @test sol_inf.stats.iterations == 50
    @test all(!isnan, sol_inf.u)
    @test all(isfinite, sol_inf.u)
end

# A vector that errors on scalar indexing but supports `mapreduce` and broadcasting, like
# device arrays such as Reactant's. Unlike GPUArrays types it does not overload
# `all(f, x)`, so that falls back to iterating element by element.
struct NoScalarVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(x::NoScalarVector) = size(x.data)
Base.getindex(::NoScalarVector, ::Int) = error("Scalar indexing is disallowed")
Base.setindex!(::NoScalarVector, _, ::Int) = error("Scalar indexing is disallowed")
function Base.similar(x::NoScalarVector, ::Type{T}, dims::Dims{1}) where {T}
    return NoScalarVector(similar(x.data, T, dims))
end
Base.copy(x::NoScalarVector) = NoScalarVector(copy(x.data))
Base.copyto!(y::NoScalarVector, x::NoScalarVector) = (copyto!(y.data, x.data); y)
Base.fill!(x::NoScalarVector, v) = (fill!(x.data, v); x)
Base.mapreduce(f, op, x::NoScalarVector; kw...) = mapreduce(f, op, x.data; kw...)

struct NoScalarStyle <: Broadcast.AbstractArrayStyle{1} end
NoScalarStyle(::Val{1}) = NoScalarStyle()
Base.BroadcastStyle(::Type{<:NoScalarVector}) = NoScalarStyle()
unwrap(x::NoScalarVector) = x.data
unwrap(bc::Broadcast.Broadcasted) = Broadcast.broadcasted(bc.f, map(unwrap, bc.args)...)
unwrap(x) = x
function Base.similar(bc::Broadcast.Broadcasted{NoScalarStyle}, ::Type{T}) where {T}
    return NoScalarVector(similar(Vector{T}, axes(bc)))
end
function Base.copyto!(y::NoScalarVector, bc::Broadcast.Broadcasted{NoScalarStyle})
    copyto!(y.data, Broadcast.instantiate(unwrap(bc)))
    return y
end

@testset "NaN/Inf gradient check without scalar indexing" begin
    loss(u, p) = sum(abs2, u .- p)
    x0 = NoScalarVector([0.0, 0.0])
    p = NoScalarVector([1.0, 2.0])

    # Hand-written gradient `g(u, p)`, so that no AD backend is involved. `save_best`
    # is off so that `sol.u` is the last iterate, not the best one seen.
    function solve_with_grad(g, opt; maxiters)
        fg!(G, u, p) = (G .= g(u, p); loss(u, p))
        prob = OptimizationProblem(OptimizationFunction(loss; fg = fg!), x0, p)
        return solve(prob, opt; maxiters, save_best = false, verbose = false)
    end

    sol = solve_with_grad((u, p) -> 2 .* (u .- p), Optimisers.Adam(0.1), maxiters = 1000)
    @test sol.u isa NoScalarVector
    @test sol.u.data ≈ [1.0, 2.0] atol = 1.0e-3

    # Non-finite gradients are rejected, so the parameters never move.
    for bad in (NaN, Inf, -Inf)
        sol = solve_with_grad(
            (u, p) -> NoScalarVector([bad, 1.0]), Optimisers.Adam(0.1), maxiters = 10
        )
        @test sol.stats.iterations == 10
        @test sol.u.data == [0.0, 0.0]
    end

    # A finite gradient is accepted even if its sum overflows: each step moves by 1e8.
    sol = solve_with_grad(
        (u, p) -> NoScalarVector([1.0e308, 1.0e308]), Optimisers.Descent(1.0e-300),
        maxiters = 10
    )
    @test sol.u.data ≈ [-1.0e9, -1.0e9]
end

# Default callback must be a stable const so init with/without kwargs share a cache type.
@testset "DEFAULT_CALLBACK type stability across kwargs" begin
    loss(x, p) = (p[1] - x[1])^2 + (p[2] - x[2])^2
    optf = OptimizationFunction(loss, OptimizationBase.AutoForwardDiff())
    prob = OptimizationProblem(optf, zeros(2), [1.0, 2.0])
    @test typeof(OptimizationBase.init(prob, Optimisers.Adam())) ==
        typeof(OptimizationBase.init(prob, Optimisers.Adam(); maxiters = 100))
end

struct AnchoredDescent <: Optimisers.AbstractRule end
Optimisers.init(::AnchoredDescent, x) = x
function Optimisers.apply!(::AnchoredDescent, anchor, x, dx)
    return anchor, Optimisers.@lazy((dx + 2 * (x - anchor)) / 4)
end

@testset "In-place optimiser updates" begin
    loss(u, p) = sum(abs2, u)
    grad!(G, u, p) = (G .= 2 .* u)
    optf = OptimizationFunction(loss; grad = grad!)
    opt = Optimisers.Adam(2.0)

    for x0 in (Float32[0.25, -0.5], Float64[0.25, -0.5], ComponentArray(x = [0.25, -0.5]))
        initial = copy(x0)
        prob = OptimizationProblem(optf, x0)
        state = Optimisers.setup(opt, copy(x0))
        G = similar(x0)
        grad!(G, x0, nothing)
        state, first_step = Optimisers.update(state, x0, G)
        grad!(G, first_step, nothing)
        _, last_step = Optimisers.update(state, first_step, G)
        @test loss(first_step, nothing) > loss(initial, nothing)

        for (save_best, expected) in ((true, initial), (false, last_step))
            cache = OptimizationBase.init(prob, opt; maxiters = 2, save_best)
            sol = OptimizationBase.solve!(cache)
            @test sol.u == expected
            @test sol.objective == loss(save_best ? initial : first_step, nothing)
            @test cache.u0 == initial
        end
    end

    @testset "Custom rule parameter ownership" begin
        prob = OptimizationProblem(optf, [1.0])
        rule = AnchoredDescent()
        for opt in (rule, Optimisers.OptimiserChain(rule))
            sol = solve(prob, opt; maxiters = 3, save_best = false)
            @test sol.u == [0.5]
        end
    end

    @testset "Custom callback snapshots" begin
        x0 = [0.25, -0.5]
        prob = OptimizationProblem(optf, x0)
        snapshots = Vector{Float64}[]
        values_at_callback = Vector{Float64}[]
        function callback(state, loss)
            push!(snapshots, state.u)
            push!(values_at_callback, copy(state.u))
            return false
        end
        sol = solve(prob, opt; maxiters = 3, save_best = false, callback)
        @test length(snapshots) == 3
        @test all(snapshots[i] !== snapshots[i + 1] for i in 1:2)
        @test snapshots == values_at_callback
        @test sol.u !== last(snapshots)
    end

    @testset "Multi-step Adam allocations" begin
        prob = OptimizationProblem(optf, ones(10_000))
        adam = Optimisers.Adam()
        fast = OptimizationBase.init(prob, adam; maxiters = 20, save_best = false)
        copying = OptimizationBase.init(
            prob, adam; maxiters = 20, save_best = false, callback = (_, _) -> false
        )
        @test OptimizationBase.solve!(fast).u == OptimizationBase.solve!(copying).u
        @test (@allocated OptimizationBase.solve!(fast)) <
            (@allocated OptimizationBase.solve!(copying)) ÷ 2
    end
end

@testset "User-supplied gradient without AD" begin
    # With no AD backend and no `fg`, the solver evaluates the objective itself and must
    # pass the parameters to it.
    loss(u, p) = sum(abs2, u .- p)
    grad!(G, u, p) = (G .= 2 .* (u .- p))
    optf = OptimizationFunction(loss; grad = grad!)
    prob = OptimizationProblem(optf, zeros(2), [1.0, 2.0])
    sol = solve(prob, Optimisers.Adam(0.1), maxiters = 1000)
    @test sol.u ≈ [1.0, 2.0] atol = 1.0e-3
end

if isdefined(OptimizationBase.SciMLBase, :alg_spec) && isdefined(OptimizationBase.SciMLBase, :OptimizationAlgSpec)
    @testset "alg_spec" begin
        for (T, expected_id) in (
                (Optimisers.Adam, :optimisers_adam),
                (Optimisers.AdamW, :optimisers_adamw),
                (Optimisers.RMSProp, :optimisers_rmsprop),
            )
            s = OptimizationBase.SciMLBase.alg_spec(T)
            @test s isa OptimizationBase.SciMLBase.OptimizationAlgSpec
            @test s.id === expected_id
            @test s.stochastic === true
            @test OptimizationBase.SciMLBase.alg_spec(T()) == s
        end
    end
end
