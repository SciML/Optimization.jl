using Optimization, OptimizationOptimJL, OptimizationOptimisers, ForwardDiff, Test
using Optimization.OptimizationBase: state_trajectory

rosenbrock(u, p) = (p[1] - u[1])^2 + p[2] * (u[2] - u[1]^2)^2
optf = OptimizationFunction(rosenbrock, AutoForwardDiff())
prob = OptimizationProblem(optf, [0.0, 0.0], [1.0, 100.0])

@testset "$(nameof(typeof(alg)))" for alg in (Optim.BFGS(), OptimizationOptimisers.Adam(0.01))
    sol = solve(prob, alg; maxiters = 50, save_state = s -> s.objective)
    losses = state_trajectory(sol)
    @test losses isa Vector{Float64}
    @test !isempty(losses)
    @test minimum(losses) < losses[1]

    sol = solve(prob, alg; maxiters = 50, save_state = s -> s.u)
    us = state_trajectory(sol)
    @test eltype(us) <: AbstractVector{Float64}
    @test length(us) > 1
    @test us[1] != us[end]

    sol_every = solve(prob, alg; maxiters = 50, save_state = s -> s.u, save_every = 5)
    @test length(state_trajectory(sol_every)) == cld(length(us), 5)

    @test state_trajectory(solve(prob, alg; maxiters = 50)) === nothing
end
