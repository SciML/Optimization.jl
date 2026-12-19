using OptimizationBase, SciMLBase, ForwardDiff, Test
using OptimizationBase: OptimizationCache, OptimizationState, IncompatibleOptimizerError,
    DespecializedCallback, DEFAULT_CALLBACK, state_trajectory
using SciMLBase: AutoDespecialize, ReturnCode

# Mutates `θ` in place, like the real solvers.
struct MockCacheSolver end
SciMLBase.has_init(::MockCacheSolver) = true

function SciMLBase.__solve(cache::OptimizationCache{MockCacheSolver})
    θ = copy(cache.u0)
    maxiters = something(cache.solver_args.maxiters, 10)
    for iter in 1:maxiters
        θ .*= 0.5
        objective = cache.f(θ, cache.p)
        state = OptimizationState(; iter, u = θ, objective, p = cache.p)
        cache.callback(state, objective) && break
    end
    return SciMLBase.build_solution(
        cache, cache.opt, θ, cache.f(θ, cache.p); retcode = ReturnCode.Success
    )
end

struct MockNoCacheSolver end
function SciMLBase.__solve(
        prob::SciMLBase.OptimizationProblem, alg::MockNoCacheSolver; kwargs...
    )
    cache = SciMLBase.DefaultOptimizationCache(prob.f, prob.p)
    return SciMLBase.build_solution(cache, alg, prob.u0, prob.f(prob.u0, prob.p))
end

struct MockNoCallbackSolver end
SciMLBase.has_init(::MockNoCallbackSolver) = true
SciMLBase.allowscallback(::MockNoCallbackSolver) = false

struct MockOtherCacheSolver end
struct MockOtherCache <: SciMLBase.AbstractOptimizationCache end
SciMLBase.has_init(::MockOtherCacheSolver) = true
function SciMLBase.__init(
        prob::SciMLBase.OptimizationProblem, ::MockOtherCacheSolver; kwargs...
    )
    return MockOtherCache()
end

struct MockParams
    a::Float64
end

function mock_prob(u0 = [1.0, -2.0])
    f = OptimizationFunction((u, p) -> sum(abs2, u), SciMLBase.NoAD())
    return OptimizationProblem(f, u0)
end

@testset "state saving" begin
    alg = MockCacheSolver()

    @testset "nothing is saved by default" begin
        cache = init(mock_prob(), alg; maxiters = 3)
        @test cache.callback === DEFAULT_CALLBACK
        sol = solve!(cache)
        @test state_trajectory(sol) === nothing
        @test state_trajectory(solve(mock_prob(), alg; maxiters = 3)) === nothing
    end

    @testset "loss trace" begin
        sol = solve(mock_prob(), alg; maxiters = 5, save_state = s -> s.objective)
        losses = state_trajectory(sol)
        @test losses isa Vector{Float64}
        @test length(losses) == 5
        @test issorted(losses; rev = true)
        @test losses[end] ≈ sol.objective
    end

    @testset "saved arrays are copies of the working array" begin
        u0 = [1.0, -2.0]
        sol = solve(mock_prob(u0), alg; maxiters = 3, save_state = s -> s.u)
        us = state_trajectory(sol)
        @test us isa Vector{Vector{Float64}}
        @test us == [u0 / 2, u0 / 4, u0 / 8]
        @test us[1] !== us[2]
    end

    @testset "save_every" begin
        sol = solve(
            mock_prob(), alg; maxiters = 5, save_state = s -> s.iter, save_every = 2
        )
        @test state_trajectory(sol) == [1, 3, 5]
        @test_throws ArgumentError init(
            mock_prob(), alg; save_state = s -> s.iter, save_every = 0
        )
    end

    @testset "the user callback is called and can stop the run" begin
        ncalls = Ref(0)
        callback = (state, objective) -> (ncalls[] += 1; state.iter == 3)
        sol = solve(mock_prob(), alg; maxiters = 10, callback, save_state = s -> s.iter)
        @test ncalls[] == 3
        @test state_trajectory(sol) == [1, 2, 3]
    end

    @testset "values of any type" begin
        sol = solve(mock_prob(), alg; maxiters = 2, save_state = s -> (s.iter, s.objective))
        @test state_trajectory(sol) isa Vector{Tuple{Int, Float64}}
    end

    @testset "each solve! starts a new trajectory" begin
        cache = init(mock_prob(), alg; maxiters = 3, save_state = s -> s.iter)
        sol1 = solve!(cache)
        traj1 = state_trajectory(sol1)
        @test traj1 == [1, 2, 3]
        sol2 = solve!(cache)
        @test state_trajectory(sol2) == [1, 2, 3]
        @test traj1 == [1, 2, 3]
    end

    @testset "despecialized problems save the unwrapped parameters" begin
        p = MockParams(2.0)
        f = OptimizationFunction{true, AutoDespecialize}(
            (u, p) -> p.a * sum(abs2, u), AutoForwardDiff()
        )
        cache = init(OptimizationProblem(f, [1.0, -2.0], p), alg; save_state = s -> s.p)
        @test cache.callback isa DespecializedCallback
        sol = solve!(cache)
        @test state_trajectory(sol) == fill(p, 10)
    end

    @testset "unsupported algorithms throw" begin
        save_state = s -> s.objective
        @test_throws IncompatibleOptimizerError solve(
            mock_prob(), MockNoCacheSolver(); save_state
        )
        @test_throws IncompatibleOptimizerError solve(
            mock_prob(), MockNoCallbackSolver(); save_state
        )
        @test_throws IncompatibleOptimizerError init(
            mock_prob(), MockOtherCacheSolver(); save_state
        )
        @test init(mock_prob(), MockOtherCacheSolver()) isa MockOtherCache
        @test state_trajectory(MockOtherCache()) === nothing
    end
end
