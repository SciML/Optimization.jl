using OptimizationBase, Test, DifferentiationInterface, LinearAlgebra, SparseArrays, Symbolics
using ADTypes, ForwardDiff, Zygote, ReverseDiff, FiniteDiff, Tracker
using ModelingToolkit, Enzyme, Random, ComponentArrays, JLArrays, OffsetArrays
import SciMLBase

x0 = zeros(2)
rosenbrock(x, p = nothing) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
component_rosenbrock(x, p = nothing) = (1 - x.x[1])^2 + 100 * (x.x[2] - x.x[1]^2)^2
jlarray_constant(x::JLArray, p = nothing) = zero(eltype(x))
l1 = rosenbrock(x0)

function g!(G, x)
    G[1] = -2.0 * (1.0 - x[1]) - 400.0 * (x[2] - x[1]^2) * x[1]
    G[2] = 200.0 * (x[2] - x[1]^2)
    return
end

function h!(H, x)
    H[1, 1] = 2.0 - 400.0 * x[2] + 1200.0 * x[1]^2
    H[1, 2] = -400.0 * x[1]
    H[2, 1] = -400.0 * x[1]
    H[2, 2] = 200.0
    return
end

G1 = Array{Float64}(undef, 2)
G2 = Array{Float64}(undef, 2)
H1 = Array{Float64}(undef, 2, 2)
H2 = Array{Float64}(undef, 2, 2)

g!(G1, x0)
h!(H1, x0)

cons = (res, x, p) -> (res[1] = x[1]^2 + x[2]^2; return nothing)
optf = OptimizationFunction(rosenbrock, OptimizationBase.AutoSymbolics(); cons)
optprob = OptimizationBase.instantiate_function(
    optf, x0,
    OptimizationBase.AutoSymbolics(),
    nothing, 1, g = true, h = true, cons_j = true, cons_h = true
)
optprob.grad(G2, x0)
@test G1 == G2
optprob.hess(H2, x0)
@test H1 == H2
res = Array{Float64}(undef, 1)
optprob.cons(res, x0)
@test res == [0.0]
J = Array{Float64}(undef, 2)
optprob.cons_j(J, [5.0, 3.0])
@test J == [10.0, 6.0]
H3 = [Array{Float64}(undef, 2, 2)]
optprob.cons_h(H3, x0)
@test H3 == [[2.0 0.0; 0.0 2.0]]

function con2_c(res, x, p)
    res[1] = x[1]^2 + x[2]^2
    res[2] = x[2] * sin(x[1]) - x[1]
    return nothing
end
optf = OptimizationFunction(
    rosenbrock,
    OptimizationBase.AutoSymbolics(),
    cons = con2_c
)
optprob = OptimizationBase.instantiate_function(
    optf, x0,
    OptimizationBase.AutoSymbolics(),
    nothing, 2, g = true, h = true, cons_j = true, cons_h = true
)
optprob.grad(G2, x0)
@test G1 == G2
optprob.hess(H2, x0)
@test H1 == H2
res = Array{Float64}(undef, 2)
optprob.cons(res, x0)
@test res == [0.0, 0.0]
J = Array{Float64}(undef, 2, 2)
optprob.cons_j(J, [5.0, 3.0])
@test all(isapprox(J, [10.0 6.0; -0.149013 -0.958924]; rtol = 1.0e-3))
H3 = [Array{Float64}(undef, 2, 2), Array{Float64}(undef, 2, 2)]
optprob.cons_h(H3, x0)
@test H3 == [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]

@testset "one constraint tests" begin
    G2 = Array{Float64}(undef, 2)
    H2 = Array{Float64}(undef, 2, 2)
    optf = OptimizationFunction(rosenbrock, OptimizationBase.AutoEnzyme(); cons)
    optprob = OptimizationBase.instantiate_function(
        optf, x0, OptimizationBase.AutoEnzyme(),
        nothing, 1, g = true, h = true, hv = true,
        cons_j = true, cons_h = true, cons_vjp = true,
        cons_jvp = true, lag_h = true
    )
    optprob.grad(G2, x0)
    @test G1 == G2
    optprob.hess(H2, x0)
    @test H1 == H2
    Hv = Array{Float64}(undef, 2)
    optprob.hv(Hv, x0, [1.0, 1.0])
    @test Hv == [2.0, 200.0]
    res = Array{Float64}(undef, 1)
    optprob.cons(res, x0)
    @test res == [0.0]
    J = Array{Float64}(undef, 2)
    optprob.cons_j(J, [5.0, 3.0])
    @test J == [10.0, 6.0]
    vJ = Array{Float64}(undef, 2)
    v = [1.0]
    optprob.cons_vjp(vJ, [5.0, 3.0], v)
    @test vJ == [10.0, 6.0]
    @test v == [1.0]
    Jv = Array{Float64}(undef, 1)
    optprob.cons_jvp(Jv, [5.0, 3.0], [0.5, 0.5])
    @test Jv == [8.0]
    H3 = [Array{Float64}(undef, 2, 2)]
    optprob.cons_h(H3, x0)
    @test H3 == [[2.0 0.0; 0.0 2.0]]
    H4 = Array{Float64}(undef, 2, 2)
    μ = randn(1)
    σ = rand()
    optprob.lag_h(H4, x0, σ, μ)
    @test H4 ≈ σ * H2 + μ[1] * H3[1] rtol = 1.0e-6

    @testset "ComponentVector container preservation" begin
        θ = ComponentVector(x = zeros(2))
        optprob_abstractvector = OptimizationBase.instantiate_function(
            OptimizationFunction(component_rosenbrock, OptimizationBase.AutoEnzyme()), θ,
            OptimizationBase.AutoEnzyme(), nothing, 0, h = true, fgh = true
        )
        G_abstractvector = Enzyme.make_zero(θ)
        H_abstractvector = zeros(2, 2)
        optprob_abstractvector.hess(H_abstractvector, θ)
        @test H1 == H_abstractvector
        optprob_abstractvector.fgh(G_abstractvector, H_abstractvector, θ)
        @test typeof(G_abstractvector) === typeof(θ)
        @test G1 == collect(G_abstractvector)
        @test H1 == H_abstractvector
    end

    @testset "JLArray container preservation" begin
        x_jlarray = [1.0, 2.0]
        θ = JLArray(x_jlarray)
        optprob_abstractvector = OptimizationBase.instantiate_function(
            OptimizationFunction(jlarray_constant, OptimizationBase.AutoEnzyme()), θ,
            OptimizationBase.AutoEnzyme(), nothing, 0, h = true, fgh = true
        )
        G_abstractvector = zero(θ)
        fill!(G_abstractvector, 3)
        H_abstractvector = fill(3.0, 2, 2)
        optprob_abstractvector.hess(H_abstractvector, θ)
        @test iszero(H_abstractvector)
        @test x_jlarray == collect(θ)
        fill!(G_abstractvector, 3)
        fill!(H_abstractvector, 3)
        optprob_abstractvector.fgh(G_abstractvector, H_abstractvector, θ)
        @test typeof(G_abstractvector) === typeof(θ)
        @test iszero(collect(G_abstractvector))
        @test iszero(H_abstractvector)
        @test x_jlarray == collect(θ)
    end

    G2 = Array{Float64}(undef, 2)
    H2 = Array{Float64}(undef, 2, 2)

    optf = OptimizationFunction(rosenbrock, OptimizationBase.AutoForwardDiff(); cons)
    optprob = OptimizationBase.instantiate_function(
        optf, x0, OptimizationBase.AutoForwardDiff(),
        nothing, 1, g = true, h = true, hv = true,
        cons_j = true, cons_h = true, cons_vjp = true,
        cons_jvp = true, lag_h = true
    )
    optprob.grad(G2, x0)
    @test G1 == G2
    optprob.hess(H2, x0)
    @test H1 == H2
    Hv = Array{Float64}(undef, 2)
    optprob.hv(Hv, x0, [1.0, 1.0])
    @test Hv == [2.0, 200.0]
    res = Array{Float64}(undef, 1)
    optprob.cons(res, x0)
    @test res == [0.0]
    J = Array{Float64}(undef, 2)
    optprob.cons_j(J, [5.0, 3.0])
    @test J == [10.0, 6.0]
    vJ = Array{Float64}(undef, 2)
    optprob.cons_vjp(vJ, [5.0, 3.0], [1.0])
    @test vJ == [10.0, 6.0]
    Jv = Array{Float64}(undef, 1)
    optprob.cons_jvp(Jv, [5.0, 3.0], [0.5, 0.5])
    @test Jv == [8.0]
    H3 = [Array{Float64}(undef, 2, 2)]
    optprob.cons_h(H3, x0)
    @test H3 == [[2.0 0.0; 0.0 2.0]]
    H4 = Array{Float64}(undef, 2, 2)
    μ = randn(1)
    σ = rand()
    optprob.lag_h(H4, x0, σ, μ)
    @test H4 ≈ σ * H2 + μ[1] * H3[1] rtol = 1.0e-6

    # Test that the AD-generated lag_hess_prototype has correct dimensions
    @test !isnothing(optprob.lag_hess_prototype)
    @test size(optprob.lag_hess_prototype) == (length(x0), length(x0))  # Should be n×n, not num_cons×n

    # Test that we can actually use it as a buffer
    if !isnothing(optprob.lag_hess_prototype)
        H_proto = similar(optprob.lag_hess_prototype, Float64)
        optprob.lag_h(H_proto, x0, σ, μ)
        @test H_proto ≈ σ * H2 + μ[1] * H3[1] rtol = 1.0e-6
    end

    G2 = Array{Float64}(undef, 2)
    H2 = Array{Float64}(undef, 2, 2)

    optf = OptimizationFunction(rosenbrock, OptimizationBase.AutoReverseDiff(); cons)
    optprob = OptimizationBase.instantiate_function(
        optf, x0, OptimizationBase.AutoReverseDiff(),
        nothing, 1, g = true, h = true, hv = true,
        cons_j = true, cons_h = true, cons_vjp = true,
        cons_jvp = true, lag_h = true
    )
    optprob.grad(G2, x0)
    @test G1 == G2
    optprob.hess(H2, x0)
    @test H1 == H2
    Hv = Array{Float64}(undef, 2)
    optprob.hv(Hv, x0, [1.0, 1.0])
    @test Hv == [2.0, 200.0]
    res = Array{Float64}(undef, 1)
    optprob.cons(res, x0)
    @test res == [0.0]
    J = Array{Float64}(undef, 2)
    optprob.cons_j(J, [5.0, 3.0])
    @test J == [10.0, 6.0]
    vJ = Array{Float64}(undef, 2)
    optprob.cons_vjp(vJ, [5.0, 3.0], [1.0])
    @test vJ == [10.0, 6.0]
    Jv = Array{Float64}(undef, 1)
    optprob.cons_jvp(Jv, [5.0, 3.0], [0.5, 0.5])
    @test Jv == [8.0]
    H3 = [Array{Float64}(undef, 2, 2)]
    optprob.cons_h(H3, x0)
    @test H3 == [[2.0 0.0; 0.0 2.0]]
    H4 = Array{Float64}(undef, 2, 2)
    μ = randn(1)
    σ = rand()
    optprob.lag_h(H4, x0, σ, μ)
    @test H4 ≈ σ * H2 + μ[1] * H3[1] rtol = 1.0e-6

    G2 = Array{Float64}(undef, 2)
    H2 = Array{Float64}(undef, 2, 2)

    optf = OptimizationFunction(
        rosenbrock, OptimizationBase.AutoReverseDiff(; compile = true); cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0, OptimizationBase.AutoReverseDiff(; compile = true),
        nothing, 1, g = true, h = true, hv = true,
        cons_j = true, cons_h = true, cons_vjp = true,
        cons_jvp = true, lag_h = true
    )
    optprob.grad(G2, x0)
    @test G1 == G2
    optprob.hess(H2, x0)
    @test H1 == H2
    Hv = Array{Float64}(undef, 2)
    optprob.hv(Hv, x0, [1.0, 1.0])
    @test Hv == [2.0, 200.0]
    res = Array{Float64}(undef, 1)
    optprob.cons(res, x0)
    @test res == [0.0]
    J = Array{Float64}(undef, 2)
    optprob.cons_j(J, [5.0, 3.0])
    @test J == [10.0, 6.0]
    vJ = Array{Float64}(undef, 2)
    optprob.cons_vjp(vJ, [5.0, 3.0], [1.0])
    @test vJ == [10.0, 6.0]
    Jv = Array{Float64}(undef, 1)
    optprob.cons_jvp(Jv, [5.0, 3.0], [0.5, 0.5])
    @test Jv == [8.0]
    H3 = [Array{Float64}(undef, 2, 2)]
    optprob.cons_h(H3, x0)
    @test H3 == [[2.0 0.0; 0.0 2.0]]
    H4 = Array{Float64}(undef, 2, 2)
    μ = randn(1)
    σ = rand()
    optprob.lag_h(H4, x0, σ, μ)
    @test H4 ≈ σ * H2 + μ[1] * H3[1] rtol = 1.0e-6

    G2 = Array{Float64}(undef, 2)
    H2 = Array{Float64}(undef, 2, 2)

    optf = OptimizationFunction(
        rosenbrock, AutoZygote(); cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0, AutoZygote(),
        nothing, 1, g = true, h = true, hv = true,
        cons_j = true, cons_h = true, cons_vjp = true,
        cons_jvp = true, lag_h = true
    )
    optprob.grad(G2, x0)
    @test G1 == G2
    optprob.hess(H2, x0)
    @test H1 == H2
    Hv = Array{Float64}(undef, 2)
    optprob.hv(Hv, x0, [1.0, 1.0])
    @test Hv == [2.0, 200.0]
    res = Array{Float64}(undef, 1)
    optprob.cons(res, x0)
    @test res == [0.0]
    J = Array{Float64}(undef, 2)
    optprob.cons_j(J, [5.0, 3.0])
    @test J == [10.0, 6.0]
    vJ = Array{Float64}(undef, 2)
    optprob.cons_vjp(vJ, [5.0, 3.0], [1.0])
    @test vJ == [10.0, 6.0]
    Jv = Array{Float64}(undef, 1)
    optprob.cons_jvp(Jv, [5.0, 3.0], [0.5, 0.5])
    @test Jv == [8.0]
    H3 = [Array{Float64}(undef, 2, 2)]
    optprob.cons_h(H3, x0)
    @test H3 == [[2.0 0.0; 0.0 2.0]]
    H4 = Array{Float64}(undef, 2, 2)
    μ = randn(1)
    σ = rand()
    optprob.lag_h(H4, x0, σ, μ)
    @test H4 ≈ σ * H2 + μ[1] * H3[1] rtol = 1.0e-6

    # Test that the AD-generated lag_hess_prototype has correct dimensions
    @test !isnothing(optprob.lag_hess_prototype)
    @test size(optprob.lag_hess_prototype) == (length(x0), length(x0))  # Should be n×n, not num_cons×n

    # Test that we can actually use it as a buffer (this would fail with the bug)
    if !isnothing(optprob.lag_hess_prototype)
        H_proto = similar(optprob.lag_hess_prototype, Float64)
        optprob.lag_h(H_proto, x0, σ, μ)
        @test H_proto ≈ σ * H2 + μ[1] * H3[1] rtol = 1.0e-6
    end

    G2 = Array{Float64}(undef, 2)
    H2 = Array{Float64}(undef, 2, 2)

    optf = OptimizationFunction(
        rosenbrock,
        DifferentiationInterface.SecondOrder(
            ADTypes.AutoFiniteDiff(), ADTypes.AutoReverseDiff()
        );
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        DifferentiationInterface.SecondOrder(
            ADTypes.AutoFiniteDiff(), ADTypes.AutoReverseDiff()
        ),
        nothing, 1, g = true, h = true, hv = true,
        cons_j = true, cons_h = true, cons_vjp = true,
        cons_jvp = true, lag_h = true
    )
    optprob.grad(G2, x0)
    @test G1 ≈ G2 rtol = 1.0e-5
    optprob.hess(H2, x0)
    @test H1 ≈ H2 rtol = 1.0e-5
    Hv = Array{Float64}(undef, 2)
    optprob.hv(Hv, x0, [1.0, 1.0])
    @test Hv ≈ [2.0, 200.0] rtol = 1.0e-5
    res = Array{Float64}(undef, 1)
    optprob.cons(res, x0)
    @test res ≈ [0.0]
    J = Array{Float64}(undef, 1, 2)
    optprob.cons_j(J, [5.0, 3.0])
    @test J ≈ [10.0 6.0] rtol = 1.0e-5
    vJ = Array{Float64}(undef, 2)
    optprob.cons_vjp(vJ, [5.0, 3.0], [1.0])
    @test vJ ≈ [10.0, 6.0] rtol = 1.0e-5
    Jv = Array{Float64}(undef, 1)
    optprob.cons_jvp(Jv, [5.0, 3.0], [0.5, 0.5])
    @test Jv ≈ [8.0] rtol = 1.0e-5
    H3 = [Array{Float64}(undef, 2, 2)]
    optprob.cons_h(H3, x0)
    @test H3 ≈ [[2.0 0.0; 0.0 2.0]] rtol = 1.0e-5
    Random.seed!(123)
    H4 = Array{Float64}(undef, 2, 2)
    μ = randn(1)
    σ = rand()
    optprob.lag_h(H4, x0, σ, μ)
    @test H4 ≈ σ * H2 + μ[1] * H3[1] rtol = 1.0e-6
end

@testset "two constraints tests" begin
    G2 = Array{Float64}(undef, 2)
    H2 = Array{Float64}(undef, 2, 2)
    optf = OptimizationFunction(rosenbrock, OptimizationBase.AutoEnzyme(), cons = con2_c)
    optprob = OptimizationBase.instantiate_function(
        optf, x0, OptimizationBase.AutoEnzyme(),
        nothing, 2, g = true, h = true, hv = true,
        cons_j = true, cons_h = true, cons_vjp = true,
        cons_jvp = true, lag_h = true
    )
    optprob.grad(G2, x0)
    @test G1 == G2
    optprob.hess(H2, x0)
    @test H1 == H2
    Hv = Array{Float64}(undef, 2)
    optprob.hv(Hv, x0, [1.0, 1.0])
    @test Hv == [2.0, 200.0]
    res = Array{Float64}(undef, 2)
    optprob.cons(res, x0)
    @test res == [0.0, 0.0]
    J = Array{Float64}(undef, 2, 2)
    optprob.cons_j(J, [5.0, 3.0])
    @test all(isapprox(J, [10.0 6.0; -0.149013 -0.958924]; rtol = 1.0e-3))
    vJ = Array{Float64}(undef, 2)
    optprob.cons_vjp(vJ, [5.0, 3.0], [1.0, 1.0])
    @test vJ == sum(J, dims = 1)[:]
    Jv = Array{Float64}(undef, 2)
    optprob.cons_jvp(Jv, [5.0, 3.0], [0.5, 0.5])
    @test Jv ≈ 0.5 * sum(J, dims = 2)[:]
    H3 = [Array{Float64}(undef, 2, 2), Array{Float64}(undef, 2, 2)]
    optprob.cons_h(H3, x0)
    @test H3 == [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]
    H4 = Array{Float64}(undef, 2, 2)
    μ = randn(2)
    σ = rand()
    optprob.lag_h(H4, x0, σ, μ)
    @test H4 ≈ σ * H1 + sum(μ .* H3) rtol = 1.0e-6

    G2 = Array{Float64}(undef, 2)
    H2 = Array{Float64}(undef, 2, 2)

    optf = OptimizationFunction(
        rosenbrock, OptimizationBase.AutoReverseDiff(), cons = con2_c
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        OptimizationBase.AutoReverseDiff(),
        nothing, 2, g = true, h = true, hv = true,
        cons_j = true, cons_h = true, cons_vjp = true,
        cons_jvp = true, lag_h = true
    )
    optprob.grad(G2, x0)
    @test G1 == G2
    optprob.hess(H2, x0)
    @test H1 == H2
    Hv = Array{Float64}(undef, 2)
    optprob.hv(Hv, x0, [1.0, 1.0])
    @test Hv == [2.0, 200.0]
    res = Array{Float64}(undef, 2)
    optprob.cons(res, x0)
    @test res == [0.0, 0.0]
    J = Array{Float64}(undef, 2, 2)
    optprob.cons_j(J, [5.0, 3.0])
    @test all(isapprox(J, [10.0 6.0; -0.149013 -0.958924]; rtol = 1.0e-3))
    vJ = Array{Float64}(undef, 2)
    optprob.cons_vjp(vJ, [5.0, 3.0], [1.0, 1.0])
    @test vJ == sum(J, dims = 1)[:]
    Jv = Array{Float64}(undef, 2)
    optprob.cons_jvp(Jv, [5.0, 3.0], [0.5, 0.5])
    @test Jv == 0.5 * sum(J, dims = 2)[:]
    H3 = [Array{Float64}(undef, 2, 2), Array{Float64}(undef, 2, 2)]
    optprob.cons_h(H3, x0)
    @test H3 == [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]
    H4 = Array{Float64}(undef, 2, 2)
    μ = randn(2)
    σ = rand()
    optprob.lag_h(H4, x0, σ, μ)
    @test H4 ≈ σ * H1 + sum(μ .* H3) rtol = 1.0e-6

    G2 = Array{Float64}(undef, 2)
    H2 = Array{Float64}(undef, 2, 2)

    optf = OptimizationFunction(
        rosenbrock, OptimizationBase.AutoReverseDiff(; compile = true), cons = con2_c
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        OptimizationBase.AutoReverseDiff(; compile = true),
        nothing, 2, g = true, h = true, hv = true,
        cons_j = true, cons_h = true, cons_vjp = true,
        cons_jvp = true, lag_h = true
    )
    optprob.grad(G2, x0)
    @test G1 == G2
    optprob.hess(H2, x0)
    @test H1 == H2
    Hv = Array{Float64}(undef, 2)
    optprob.hv(Hv, x0, [1.0, 1.0])
    @test Hv == [2.0, 200.0]
    res = Array{Float64}(undef, 2)
    optprob.cons(res, x0)
    @test res == [0.0, 0.0]
    J = Array{Float64}(undef, 2, 2)
    optprob.cons_j(J, [5.0, 3.0])
    @test all(isapprox(J, [10.0 6.0; -0.149013 -0.958924]; rtol = 1.0e-3))
    vJ = Array{Float64}(undef, 2)
    optprob.cons_vjp(vJ, [5.0, 3.0], [1.0, 1.0])
    @test vJ == sum(J, dims = 1)[:]
    Jv = Array{Float64}(undef, 2)
    optprob.cons_jvp(Jv, [5.0, 3.0], [0.5, 0.5])
    @test Jv == 0.5 * sum(J, dims = 2)[:]
    H3 = [Array{Float64}(undef, 2, 2), Array{Float64}(undef, 2, 2)]
    optprob.cons_h(H3, x0)
    @test H3 == [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]
    H4 = Array{Float64}(undef, 2, 2)
    μ = randn(2)
    σ = rand()
    optprob.lag_h(H4, x0, σ, μ)
    @test H4 ≈ σ * H1 + sum(μ .* H3) rtol = 1.0e-6

    G2 = Array{Float64}(undef, 2)
    H2 = Array{Float64}(undef, 2, 2)

    optf = OptimizationFunction(
        rosenbrock, OptimizationBase.AutoForwardDiff(), cons = con2_c
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        OptimizationBase.AutoReverseDiff(; compile = true),
        nothing, 2, g = true, h = true, hv = true,
        cons_j = true, cons_h = true, cons_vjp = true,
        cons_jvp = true, lag_h = true
    )
    optprob.grad(G2, x0)
    @test G1 == G2
    optprob.hess(H2, x0)
    @test H1 == H2
    Hv = Array{Float64}(undef, 2)
    optprob.hv(Hv, x0, [1.0, 1.0])
    @test Hv == [2.0, 200.0]
    res = Array{Float64}(undef, 2)
    optprob.cons(res, x0)
    @test res == [0.0, 0.0]
    J = Array{Float64}(undef, 2, 2)
    optprob.cons_j(J, [5.0, 3.0])
    @test all(isapprox(J, [10.0 6.0; -0.149013 -0.958924]; rtol = 1.0e-3))
    vJ = Array{Float64}(undef, 2)
    optprob.cons_vjp(vJ, [5.0, 3.0], [1.0, 1.0])
    @test vJ == sum(J, dims = 1)[:]
    Jv = Array{Float64}(undef, 2)
    optprob.cons_jvp(Jv, [5.0, 3.0], [0.5, 0.5])
    @test Jv == 0.5 * sum(J, dims = 2)[:]
    H3 = [Array{Float64}(undef, 2, 2), Array{Float64}(undef, 2, 2)]
    optprob.cons_h(H3, x0)
    @test H3 == [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]
    H4 = Array{Float64}(undef, 2, 2)
    μ = randn(2)
    σ = rand()
    optprob.lag_h(H4, x0, σ, μ)
    @test H4 ≈ σ * H1 + sum(μ .* H3) rtol = 1.0e-6

    G2 = Array{Float64}(undef, 2)
    H2 = Array{Float64}(undef, 2, 2)

    optf = OptimizationFunction(
        rosenbrock, AutoZygote(), cons = con2_c
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0, AutoZygote(),
        nothing, 2, g = true, h = true, hv = true,
        cons_j = true, cons_h = true, cons_vjp = true,
        cons_jvp = true, lag_h = true
    )
    optprob.grad(G2, x0)
    @test G1 == G2
    optprob.hess(H2, x0)
    @test H1 == H2
    Hv = Array{Float64}(undef, 2)
    optprob.hv(Hv, x0, [1.0, 1.0])
    @test Hv == [2.0, 200.0]
    res = Array{Float64}(undef, 2)
    optprob.cons(res, x0)
    @test res == [0.0, 0.0]
    J = Array{Float64}(undef, 2, 2)
    optprob.cons_j(J, [5.0, 3.0])
    @test all(isapprox(J, [10.0 6.0; -0.149013 -0.958924]; rtol = 1.0e-3))
    vJ = Array{Float64}(undef, 2)
    optprob.cons_vjp(vJ, [5.0, 3.0], [1.0, 1.0])
    @test vJ == sum(J, dims = 1)[:]
    Jv = Array{Float64}(undef, 2)
    optprob.cons_jvp(Jv, [5.0, 3.0], [0.5, 0.5])
    @test Jv == 0.5 * sum(J, dims = 2)[:]
    H3 = [Array{Float64}(undef, 2, 2), Array{Float64}(undef, 2, 2)]
    optprob.cons_h(H3, x0)
    @test H3 == [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]
    H4 = Array{Float64}(undef, 2, 2)
    μ = randn(2)
    σ = rand()
    optprob.lag_h(H4, x0, σ, μ)
    @test H4 ≈ σ * H1 + sum(μ .* H3) rtol = 1.0e-6

    # Test that the AD-generated lag_hess_prototype has correct dimensions
    @test !isnothing(optprob.lag_hess_prototype)
    @test size(optprob.lag_hess_prototype) == (length(x0), length(x0))  # Should be n×n, not num_cons×n

    # Test that we can actually use it as a buffer (this would fail with the bug)
    if !isnothing(optprob.lag_hess_prototype)
        H_proto = similar(optprob.lag_hess_prototype, Float64)
        optprob.lag_h(H_proto, x0, σ, μ)
        @test H_proto ≈ σ * H1 + sum(μ .* H3) rtol = 1.0e-6
    end

    G2 = Array{Float64}(undef, 2)
    H2 = Array{Float64}(undef, 2, 2)

    optf = OptimizationFunction(
        rosenbrock, DifferentiationInterface.SecondOrder(
            ADTypes.AutoFiniteDiff(), ADTypes.AutoReverseDiff()
        ),
        cons = con2_c
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        DifferentiationInterface.SecondOrder(
            ADTypes.AutoFiniteDiff(), ADTypes.AutoReverseDiff()
        ),
        nothing, 2, g = true, h = true, hv = true,
        cons_j = true, cons_h = true, cons_vjp = true,
        cons_jvp = true, lag_h = true
    )
    optprob.grad(G2, x0)
    @test G1 ≈ G2 rtol = 1.0e-5
    optprob.hess(H2, x0)
    @test H1 ≈ H2 rtol = 1.0e-5
    Hv = Array{Float64}(undef, 2)
    optprob.hv(Hv, x0, [1.0, 1.0])
    @test Hv ≈ [2.0, 200.0] rtol = 1.0e-5
    res = Array{Float64}(undef, 2)
    optprob.cons(res, x0)
    @test res ≈ [0.0, 0.0]
    J = Array{Float64}(undef, 2, 2)
    optprob.cons_j(J, [5.0, 3.0])
    @test all(isapprox(J, [10.0 6.0; -0.149013 -0.958924]; rtol = 1.0e-3))
    vJ = Array{Float64}(undef, 2)
    optprob.cons_vjp(vJ, [5.0, 3.0], [1.0, 1.0])
    @test vJ ≈ sum(J, dims = 1)[:] rtol = 1.0e-5
    Jv = Array{Float64}(undef, 2)
    optprob.cons_jvp(Jv, [5.0, 3.0], [0.5, 0.5])
    @test Jv ≈ 0.5 * sum(J, dims = 2)[:] rtol = 1.0e-5
    H3 = [Array{Float64}(undef, 2, 2), Array{Float64}(undef, 2, 2)]
    optprob.cons_h(H3, x0)
    @test H3 ≈ [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]] rtol = 1.0e-5
    H4 = Array{Float64}(undef, 2, 2)
    μ = randn(2)
    σ = rand()
    optprob.lag_h(H4, x0, σ, μ)
    @test H4 ≈ σ * H1 + sum(μ .* H3) rtol = 1.0e-6
end

@testset "Sparse Tests" begin
    # Define a sparse objective function
    function sparse_objective(x, p)
        return x[1]^2 + 100 * (x[3] - x[2]^2)^2
    end

    # Define sparse constraints
    function sparse_constraints(res, x, p)
        res[1] = x[1] + x[2] + (x[2] * x[3])^2 - 1
        res[2] = x[1]^2 + x[3]^2 - 1
    end

    # Initial point
    x0 = [0.5, 0.5, 0.5]

    # Create OptimizationFunction
    optf = OptimizationFunction(
        sparse_objective, AutoSparse(OptimizationBase.AutoForwardDiff()),
        cons = sparse_constraints
    )

    # Instantiate the optimization problem
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        AutoSparse(OptimizationBase.AutoForwardDiff()),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true, lag_h = true
    )
    # Test gradient
    G = zeros(3)
    optprob.grad(G, x0)
    @test G ≈ [1.0, -50.0, 50.0]

    # Test Hessian
    H_expected = sparse(
        [1, 2, 2, 3, 3], [1, 2, 3, 2, 3], [2.0, 100.0, -200.0, -200.0, 200.0], 3, 3
    )
    H = similar(optprob.hess_prototype, Float64)
    optprob.hess(H, x0)
    @test H ≈ H_expected
    @test nnz(H) == 5  # Check sparsity

    # Test constraints
    res = zeros(2)
    optprob.cons(res, x0)
    @test res ≈ [0.0625, -0.5]

    # Test constraint Jacobian
    J_expected = sparse([1, 1, 1, 2, 2], [1, 2, 3, 1, 3], [1.0, 1.25, 0.25, 1.0, 1.0], 2, 3)
    J = similar(optprob.cons_jac_prototype, Float64)
    optprob.cons_j(J, x0)
    @test J ≈ J_expected
    @test nnz(J) == 5  # Check sparsity

    # Test constraint Hessians
    H_cons_expected = [
        sparse([2, 2, 3, 3], [2, 3, 2, 3], [0.5, 1.0, 1.0, 0.5], 3, 3),
        sparse([1, 3], [1, 3], [2.0, 2.0], 3, 3),
    ]
    H_cons = [similar(h, Float64) for h in optprob.cons_hess_prototype]
    optprob.cons_h(H_cons, x0)
    @test all(H_cons .≈ H_cons_expected)
    @test all(nnz.(H_cons) .== [4, 2])  # Check sparsity

    lag_H_expected = sparse(
        [1, 2, 3, 2, 3], [1, 2, 2, 3, 3], [6.0, 100.5, -199.0, -199.0, 204.5], 3, 3
    )
    σ = 1.0
    λ = [1.0, 2.0]
    lag_H = similar(optprob.lag_hess_prototype, Float64)
    optprob.lag_h(lag_H, x0, σ, λ)
    @test lag_H ≈ lag_H_expected
    @test nnz(lag_H) == 5

    optf = OptimizationFunction(
        sparse_objective, AutoSparse(OptimizationBase.AutoReverseDiff()),
        cons = sparse_constraints
    )

    # Instantiate the optimization problem
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        AutoSparse(OptimizationBase.AutoForwardDiff()),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true, lag_h = true
    )
    # Test gradient
    G = zeros(3)
    optprob.grad(G, x0)
    @test G ≈ [1.0, -50.0, 50.0]

    # Test Hessian
    H_expected = sparse(
        [1, 2, 2, 3, 3], [1, 2, 3, 2, 3], [2.0, 100.0, -200.0, -200.0, 200.0], 3, 3
    )
    H = similar(optprob.hess_prototype, Float64)
    optprob.hess(H, x0)
    @test H ≈ H_expected
    @test nnz(H) == 5  # Check sparsity

    # Test constraints
    res = zeros(2)
    optprob.cons(res, x0)
    @test res ≈ [0.0625, -0.5]

    # Test constraint Jacobian
    J_expected = sparse([1, 1, 1, 2, 2], [1, 2, 3, 1, 3], [1.0, 1.25, 0.25, 1.0, 1.0], 2, 3)
    J = similar(optprob.cons_jac_prototype, Float64)
    optprob.cons_j(J, x0)
    @test J ≈ J_expected
    @test nnz(J) == 5  # Check sparsity

    # Test constraint Hessians
    H_cons_expected = [
        sparse([2, 2, 3, 3], [2, 3, 2, 3], [0.5, 1.0, 1.0, 0.5], 3, 3),
        sparse([1, 3], [1, 3], [2.0, 2.0], 3, 3),
    ]
    H_cons = [similar(h, Float64) for h in optprob.cons_hess_prototype]
    optprob.cons_h(H_cons, x0)
    @test all(H_cons .≈ H_cons_expected)
    @test all(nnz.(H_cons) .== [4, 2])  # Check sparsity

    lag_H_expected = sparse(
        [1, 2, 3, 2, 3], [1, 2, 2, 3, 3], [6.0, 100.5, -199.0, -199.0, 204.5], 3, 3
    )
    σ = 1.0
    λ = [1.0, 2.0]
    lag_H = similar(optprob.lag_hess_prototype, Float64)
    optprob.lag_h(lag_H, x0, σ, λ)
    @test lag_H ≈ lag_H_expected
    @test nnz(lag_H) == 5

    optf = OptimizationFunction(
        sparse_objective, AutoSparse(OptimizationBase.AutoReverseDiff(; compile = true)),
        cons = sparse_constraints
    )

    # Instantiate the optimization problem
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        AutoSparse(OptimizationBase.AutoForwardDiff()),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true, lag_h = true
    )
    # Test gradient
    G = zeros(3)
    optprob.grad(G, x0)
    @test G ≈ [1.0, -50.0, 50.0]

    # Test Hessian
    H_expected = sparse(
        [1, 2, 2, 3, 3], [1, 2, 3, 2, 3], [2.0, 100.0, -200.0, -200.0, 200.0], 3, 3
    )
    H = similar(optprob.hess_prototype, Float64)
    optprob.hess(H, x0)
    @test H ≈ H_expected
    @test nnz(H) == 5  # Check sparsity

    # Test constraints
    res = zeros(2)
    optprob.cons(res, x0)
    @test res ≈ [0.0625, -0.5]

    # Test constraint Jacobian
    J_expected = sparse([1, 1, 1, 2, 2], [1, 2, 3, 1, 3], [1.0, 1.25, 0.25, 1.0, 1.0], 2, 3)
    J = similar(optprob.cons_jac_prototype, Float64)
    optprob.cons_j(J, x0)
    @test J ≈ J_expected
    @test nnz(J) == 5  # Check sparsity

    # Test constraint Hessians
    H_cons_expected = [
        sparse([2, 2, 3, 3], [2, 3, 2, 3], [0.5, 1.0, 1.0, 0.5], 3, 3),
        sparse([1, 3], [1, 3], [2.0, 2.0], 3, 3),
    ]
    H_cons = [similar(h, Float64) for h in optprob.cons_hess_prototype]
    optprob.cons_h(H_cons, x0)
    @test all(H_cons .≈ H_cons_expected)
    @test all(nnz.(H_cons) .== [4, 2])  # Check sparsity

    lag_H_expected = sparse(
        [1, 2, 3, 2, 3], [1, 2, 2, 3, 3], [6.0, 100.5, -199.0, -199.0, 204.5], 3, 3
    )
    σ = 1.0
    λ = [1.0, 2.0]
    lag_H = similar(optprob.lag_hess_prototype, Float64)
    optprob.lag_h(lag_H, x0, σ, λ)
    @test lag_H ≈ lag_H_expected
    @test nnz(lag_H) == 5

    optf = OptimizationFunction(
        sparse_objective, AutoSparse(OptimizationBase.AutoFiniteDiff()),
        cons = sparse_constraints
    )

    # Instantiate the optimization problem
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        AutoSparse(OptimizationBase.AutoForwardDiff()),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true, lag_h = true
    )
    # Test gradient
    G = zeros(3)
    optprob.grad(G, x0)
    @test G ≈ [1.0, -50.0, 50.0]

    # Test Hessian
    H_expected = sparse(
        [1, 2, 2, 3, 3], [1, 2, 3, 2, 3], [2.0, 100.0, -200.0, -200.0, 200.0], 3, 3
    )
    H = similar(optprob.hess_prototype, Float64)
    optprob.hess(H, x0)
    @test H ≈ H_expected
    @test nnz(H) == 5  # Check sparsity

    # Test constraints
    res = zeros(2)
    optprob.cons(res, x0)
    @test res ≈ [0.0625, -0.5]

    # Test constraint Jacobian
    J_expected = sparse([1, 1, 1, 2, 2], [1, 2, 3, 1, 3], [1.0, 1.25, 0.25, 1.0, 1.0], 2, 3)
    J = similar(optprob.cons_jac_prototype, Float64)
    optprob.cons_j(J, x0)
    @test J ≈ J_expected
    @test nnz(J) == 5  # Check sparsity

    # Test constraint Hessians
    H_cons_expected = [
        sparse([2, 2, 3, 3], [2, 3, 2, 3], [0.5, 1.0, 1.0, 0.5], 3, 3),
        sparse([1, 3], [1, 3], [2.0, 2.0], 3, 3),
    ]
    H_cons = [similar(h, Float64) for h in optprob.cons_hess_prototype]
    optprob.cons_h(H_cons, x0)
    @test all(H_cons .≈ H_cons_expected)
    @test all(nnz.(H_cons) .== [4, 2])  # Check sparsity

    lag_H_expected = sparse(
        [1, 2, 3, 2, 3], [1, 2, 2, 3, 3], [6.0, 100.5, -199.0, -199.0, 204.5], 3, 3
    )
    σ = 1.0
    λ = [1.0, 2.0]
    lag_H = similar(optprob.lag_hess_prototype, Float64)
    optprob.lag_h(lag_H, x0, σ, λ)
    @test lag_H ≈ lag_H_expected
    @test nnz(lag_H) == 5

    optf = OptimizationFunction(
        sparse_objective,
        AutoSparse(
            DifferentiationInterface.SecondOrder(
                ADTypes.AutoForwardDiff(), ADTypes.AutoZygote()
            )
        ),
        cons = sparse_constraints
    )

    # Instantiate the optimization problem
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        AutoSparse(
            DifferentiationInterface.SecondOrder(
                ADTypes.AutoForwardDiff(), ADTypes.AutoZygote()
            )
        ),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true, lag_h = true
    )
    # Test gradient
    G = zeros(3)
    optprob.grad(G, x0)
    @test G ≈ [1.0, -50.0, 50.0]

    # Test Hessian
    H_expected = sparse(
        [1, 2, 2, 3, 3], [1, 2, 3, 2, 3], [2.0, 100.0, -200.0, -200.0, 200.0], 3, 3
    )
    H = similar(optprob.hess_prototype, Float64)
    optprob.hess(H, x0)
    @test H ≈ H_expected
    @test nnz(H) == 5  # Check sparsity

    # Test constraints
    res = zeros(2)
    optprob.cons(res, x0)
    @test res ≈ [0.0625, -0.5]

    # Test constraint Jacobian
    J_expected = sparse([1, 1, 1, 2, 2], [1, 2, 3, 1, 3], [1.0, 1.25, 0.25, 1.0, 1.0], 2, 3)
    J = similar(optprob.cons_jac_prototype, Float64)
    optprob.cons_j(J, x0)
    @test J ≈ J_expected
    @test nnz(J) == 5  # Check sparsity

    # Test constraint Hessians
    H_cons_expected = [
        sparse([2, 2, 3, 3], [2, 3, 2, 3], [0.5, 1.0, 1.0, 0.5], 3, 3),
        sparse([1, 3], [1, 3], [2.0, 2.0], 3, 3),
    ]
    H_cons = [similar(h, Float64) for h in optprob.cons_hess_prototype]
    optprob.cons_h(H_cons, x0)
    @test all(H_cons .≈ H_cons_expected)
    @test all(nnz.(H_cons) .== [4, 2])  # Check sparsity

    lag_H_expected = sparse(
        [1, 2, 3, 2, 3], [1, 2, 2, 3, 3], [6.0, 100.5, -199.0, -199.0, 204.5], 3, 3
    )
    σ = 1.0
    λ = [1.0, 2.0]
    lag_H = similar(optprob.lag_hess_prototype, Float64)
    optprob.lag_h(lag_H, x0, σ, λ)
    @test lag_H ≈ lag_H_expected
    @test nnz(lag_H) == 5
end

@testset "sparse constraint Jacobians use live parameters" begin
    objective(x, p) = sum(abs2, x)
    constraints(x, p) = [p[1] * x[1]]
    function constraints!(res, x, p)
        res[1] = p[1] * x[1]
        return nothing
    end
    constraint_jacobian(x, p) = sparse([1], [1], [p[1]], 1, 2)
    function constraint_jacobian!(J, x, p)
        J[1, 1] = p[1]
        return nothing
    end

    x = [1.0, 1.0]
    initial_p = [2.0]
    live_p = [3.0]

    @testset "in-place = $iip, analytic = $analytic" for iip in (false, true),
            analytic in (false, true)
        jacobian_kwargs = analytic ?
            (;
                cons_j = iip ? constraint_jacobian! : constraint_jacobian,
                cons_jac_prototype = sparse([1], [1], [1.0], 1, 2),
            ) : (;)
        optf = OptimizationFunction{iip}(
            objective, AutoSparse(AutoForwardDiff());
            cons = iip ? constraints! : constraints, jacobian_kwargs...
        )
        optprob = OptimizationBase.instantiate_function(
            optf, x, optf.adtype, initial_p, 1; cons_j = true
        )

        if iip
            J = similar(optprob.cons_jac_prototype, Float64)
            optprob.cons_j(J, x, live_p)
            @test vec(Array(J)) == [3.0, 0.0]
        else
            @test vec(Array(optprob.cons_j(x, live_p))) == [3.0, 0.0]
        end
    end
end

@testset "AutoEnzyme in-place products use a user cons_j" begin
    # A user `cons_j` is used for `cons_vjp`/`cons_jvp` instead of differentiating `cons`
    user_J = [1.0 2.0; 3.0 4.0]
    cons2! = (res, x, p) -> (res .= [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]])
    optf = OptimizationFunction(
        rosenbrock, OptimizationBase.AutoEnzyme(),
        cons = cons2!, cons_j = (J, x, p) -> copyto!(J, user_J)
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0, OptimizationBase.AutoEnzyme(),
        nothing, 2, cons_vjp = true, cons_jvp = true
    )
    vJ = zeros(2)
    optprob.cons_vjp(vJ, [5.0, 3.0], [1.0, 2.0])
    @test vJ == user_J' * [1.0, 2.0]
    Jv = zeros(2)
    optprob.cons_jvp(Jv, [5.0, 3.0], [0.5, 0.5])
    @test Jv == user_J * [0.5, 0.5]
end

@testset "AutoEnzyme in-place cons_vjp checks the seed length" begin
    cons2! = (res, x, p) -> (res .= [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]])
    optf = OptimizationFunction(rosenbrock, OptimizationBase.AutoEnzyme(), cons = cons2!)
    optprob = OptimizationBase.instantiate_function(
        optf, x0, OptimizationBase.AutoEnzyme(), nothing, 2, cons_vjp = true
    )
    vJ = zeros(2)
    @test_throws DimensionMismatch optprob.cons_vjp(vJ, [1.0, 2.0], [1.0])
    @test_throws DimensionMismatch optprob.cons_vjp(vJ, [1.0, 2.0], [1.0, 2.0, 3.0])
    optprob.cons_vjp(vJ, [1.0, 2.0], [1.0, 0.0])
    @test vJ ≈ [2.0, 4.0]
end

@testset "AutoEnzyme constraint products" begin
    @test Base.get_extension(OptimizationBase, :OptimizationEnzymeExt) !== nothing

    # Three constraints of two variables, against their analytic Jacobian
    cons_rect = (x, p) -> [x[1]^2 * x[2], sin(x[1]) + x[2], p[1] * x[2]^3]
    jac_rect = (x, p) -> [2x[1] * x[2] x[1]^2; cos(x[1]) 1.0; 0.0 3p[1] * x[2]^2]
    p = [2.0]
    θ = [0.5, -1.5]
    w = [1.0, -2.0, 0.5]
    v = [0.3, 0.7]
    @testset "$name" for (name, ad) in (
            ("AutoEnzyme()", AutoEnzyme()),
            ("runtime activity", AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Forward))),
        )
        optf = OptimizationFunction{false}(rosenbrock, ad; cons = cons_rect)
        optprob = OptimizationBase.instantiate_function(
            optf, θ, ad, p, 3; cons_vjp = true, cons_jvp = true
        )
        vjp = optprob.cons_vjp(θ, w)
        @test vjp ≈ jac_rect(θ, p)' * [1.0, -2.0, 0.5]
        @test w == [1.0, -2.0, 0.5]
        @test optprob.cons_jvp(θ, v) ≈ jac_rect(θ, p) * [0.3, 0.7]
        @test v == [0.3, 0.7]
        # each call returns a new array
        optprob.cons_vjp(2θ, w)
        @test vjp ≈ jac_rect(θ, p)' * w
        jvp = optprob.cons_jvp(θ, v)
        jvp2 = optprob.cons_jvp(2θ, 2v)
        @test jvp ≈ jac_rect(θ, p) * v
        @test jvp2 ≈ jac_rect(2θ, p) * 2v
        @test jvp !== jvp2

        # one seed entry per constraint; a valid call afterwards still works
        @test_throws DimensionMismatch optprob.cons_vjp(θ, [1.0])
        @test_throws DimensionMismatch optprob.cons_vjp(θ, [1.0, 2.0, 3.0, 4.0])
        @test optprob.cons_vjp(θ, w) ≈ jac_rect(θ, p)' * w

        # the VJP keeps the decision's container
        θc = ComponentVector(a = 0.5, b = -1.5)
        optprob = OptimizationBase.instantiate_function(
            optf, θc, ad, p, 3; cons_vjp = true, cons_jvp = true
        )
        vjpc = optprob.cons_vjp(θc, w)
        @test vjpc isa ComponentVector
        @test collect(vjpc) ≈ jac_rect(θ, p)' * w
        @test vjpc.a ≈ (jac_rect(θ, p)' * w)[1]
        vjpc2 = optprob.cons_vjp(2θc, w)
        @test collect(vjpc2) ≈ jac_rect(2θ, p)' * w
        @test collect(vjpc) ≈ jac_rect(θ, p)' * w

        # A constraint that returns `p` has zero products, not an alias of `p`
        p_cons = [3.0, -2.0]
        optf = OptimizationFunction{false}(rosenbrock, ad; cons = (x, p) -> p)
        optprob = OptimizationBase.instantiate_function(
            optf, θ, ad, p_cons, 2; cons_vjp = true, cons_jvp = true
        )
        @test optprob.cons_jvp(θ, v) == zeros(2)
        @test optprob.cons_vjp(θ, [1.0, 1.0]) == zeros(2)
        @test p_cons == [3.0, -2.0]
    end

    # A user `cons_j` of a single constraint, stored as a vector
    J1 = [-9.0, 6.0, 1.0]
    optf = OptimizationFunction{true}(
        rosenbrock, AutoEnzyme();
        cons = (res, x, p) -> (res[1] = dot(J1, x); nothing),
        cons_j = (J, x, p) -> (J .= J1; nothing), cons_jac_prototype = zeros(3)
    )
    optprob = OptimizationBase.instantiate_function(
        optf, zeros(3), AutoEnzyme(), nothing, 1; cons_vjp = true, cons_jvp = true
    )
    res = zeros(3)
    optprob.cons_vjp(res, zeros(3), [-2.0])
    @test res == -2J1
    res = zeros(1)
    optprob.cons_jvp(res, zeros(3), [1.0, 1.0, 1.0])
    @test res == [sum(J1)]
    optf = OptimizationFunction{false}(
        rosenbrock, AutoEnzyme();
        cons = (x, p) -> [dot(J1, x)], cons_j = (x, p) -> copy(J1),
        cons_jac_prototype = zeros(3)
    )
    optprob = OptimizationBase.instantiate_function(
        optf, zeros(3), AutoEnzyme(), nothing, 1; cons_vjp = true, cons_jvp = true
    )
    @test optprob.cons_vjp(zeros(3), [-2.0]) == -2J1
    @test optprob.cons_jvp(zeros(3), [1.0, 1.0, 1.0]) == [sum(J1)]

    # A user `cons_j` with a matrix-shaped decision variable
    A = [1.0 2.0 3.0 4.0; -1.0 0.0 5.0 2.0]
    X = [1.0 0.0; 2.0 -1.0]
    optf = OptimizationFunction{true}(
        (x, p) -> sum(abs2, x), AutoEnzyme();
        cons = (res, x, p) -> (res .= A * vec(x); nothing), cons_j = (J, x, p) -> (J .= A; nothing)
    )
    optprob = OptimizationBase.instantiate_function(
        optf, zeros(2, 2), AutoEnzyme(), nothing, 2; cons_vjp = true, cons_jvp = true
    )
    res = zeros(2, 2)
    optprob.cons_vjp(res, zeros(2, 2), [1.0, -1.0])
    @test res == reshape(A' * [1.0, -1.0], 2, 2)
    res = zeros(2)
    optprob.cons_jvp(res, zeros(2, 2), X)
    @test res == A * vec(X)
    optf = OptimizationFunction{false}(
        (x, p) -> sum(abs2, x), AutoEnzyme();
        cons = (x, p) -> A * vec(x), cons_j = (x, p) -> A
    )
    optprob = OptimizationBase.instantiate_function(
        optf, zeros(2, 2), AutoEnzyme(), nothing, 2; cons_vjp = true, cons_jvp = true
    )
    @test optprob.cons_vjp(zeros(2, 2), [1.0, -1.0]) == reshape(A' * [1.0, -1.0], 2, 2)
    @test optprob.cons_jvp(zeros(2, 2), X) == A * vec(X)

    # A user `cons_j` that is not an array
    optf = OptimizationFunction{false}(
        rosenbrock, AutoEnzyme(); cons = (x, p) -> copy(x), cons_j = (x, p) -> I
    )
    optprob = OptimizationBase.instantiate_function(
        optf, zeros(2), AutoEnzyme(), nothing, 2; cons_vjp = true, cons_jvp = true
    )
    @test optprob.cons_vjp(zeros(2), [1.0, 2.0]) == [1.0, 2.0]
    @test optprob.cons_jvp(zeros(2), [1.0, 2.0]) == [1.0, 2.0]
end

@testset "out-of-place products through an AD Jacobian, matrix-shaped x" begin
    # ForwardDiff builds `cons_vjp`, and ReverseDiff `cons_jvp`, from the Jacobian
    cons = (x, p) -> [sum(x), x[1, 2]]
    obj = (x, p) -> sum(abs2, x)
    optf = OptimizationFunction{false}(obj, AutoForwardDiff(); cons = cons)
    optprob = OptimizationBase.instantiate_function(
        optf, zeros(2, 2), AutoForwardDiff(), nothing, 2; cons_vjp = true
    )
    @test optprob.cons_vjp(zeros(2, 2), [1.0, 2.0]) ≈ [1.0 3.0; 1.0 1.0]
    optf = OptimizationFunction{false}(obj, AutoReverseDiff(); cons = cons)
    optprob = OptimizationBase.instantiate_function(
        optf, zeros(2, 2), AutoReverseDiff(), nothing, 2; cons_jvp = true
    )
    X = [1.0 0.0; 2.0 -1.0]
    @test optprob.cons_jvp(zeros(2, 2), X) ≈ [sum(X), X[1, 2]]
end

@testset "out-of-place products through a user cons_j keep the solver's shapes" begin
    obj = (x, p) -> sum(abs2, x)
    @testset "$name" for (name, ad) in (
            ("dense", AutoForwardDiff()), ("sparse", AutoSparse(AutoForwardDiff())),
        )
        # A vector decision with custom axes: the VJP keeps them
        θ = OffsetArray([1.0, 2.0, 3.0], 0:2)
        w = 3θ
        optf = OptimizationFunction{false}(
            obj, ad; cons = (x, p) -> 2x, cons_j = (x, p) -> 2I
        )
        optprob = OptimizationBase.instantiate_function(
            optf, θ, ad, nothing, 3; cons_vjp = true, cons_jvp = true
        )
        vjp = optprob.cons_vjp(θ, w)
        @test axes(vjp) == axes(θ)
        dest = zero(θ)
        dest .+= vjp
        @test dest == 2w
        jvp = optprob.cons_jvp(θ, w)
        @test axes(jvp) == axes(θ)
        @test jvp == 2w

        # A matrix decision: the JVP has the shape of the constraint's value
        X = [1.0 0.0; 2.0 -1.0]
        V = [4.0 3.0; 2.0 1.0]
        for cons in ((x, p) -> 2x, (x, p) -> vec(2x))
            optf = OptimizationFunction{false}(obj, ad; cons = cons, cons_j = (x, p) -> 2I)
            optprob = OptimizationBase.instantiate_function(
                optf, X, ad, nothing, 4; cons_vjp = true, cons_jvp = true
            )
            jvp = optprob.cons_jvp(X, V)
            @test jvp == (cons(X + V, nothing) - cons(X - V, nothing)) / 2
            dest = zero(cons(X, nothing))
            dest .+= jvp
            @test dest == jvp
            @test optprob.cons_vjp(X, cons(V, nothing) / 2) == 2V
        end

        # A zero-indexed matrix decision: both products keep its axes
        X0 = OffsetArray([1.0 2.0; 3.0 4.0], 0:1, 0:1)
        optf = OptimizationFunction{false}(
            obj, ad; cons = (x, p) -> 2x, cons_j = (x, p) -> 2I
        )
        optprob = OptimizationBase.instantiate_function(
            optf, X0, ad, nothing, 4; cons_vjp = true, cons_jvp = true
        )
        for product in (optprob.cons_jvp, optprob.cons_vjp)
            r = product(X0, 3X0)
            @test axes(r) == axes(X0)
            dest = zero(X0)
            dest .+= r
            @test dest == 6X0
        end

        # A materialized Jacobian of a matrix-valued constraint: a matrix-shaped seed gives the
        # same VJP as the flat one, and the JVP has the constraint's shape
        A = [1.0 2.0 0.0 1.0; 0.0 -1.0 3.0 0.0; 2.0 0.0 1.0 -1.0; 0.0 1.0 0.0 2.0]
        optf = OptimizationFunction{false}(
            obj, ad; cons = (x, p) -> reshape(A * vec(x), 2, 2), cons_j = (x, p) -> A
        )
        optprob = OptimizationBase.instantiate_function(
            optf, X, ad, nothing, 4; cons_vjp = true, cons_jvp = true
        )
        @test optprob.cons_vjp(X, V) == optprob.cons_vjp(X, vec(V)) == reshape(A' * vec(V), 2, 2)
        @test optprob.cons_jvp(X, V) == reshape(A * vec(V), 2, 2)
    end
end

@testset "out-of-place Enzyme JVP of a matrix-valued constraint" begin
    A = [1.0 2.0 0.0 1.0; 0.0 -1.0 3.0 0.0; 2.0 0.0 1.0 -1.0; 0.0 1.0 0.0 2.0]
    cons = (x, p) -> reshape(A * vec(x), 2, 2)
    V = [4.0 3.0; 2.0 1.0]
    for X in ([1.0 0.0; 2.0 -1.0], [1.0, 2.0, 0.0, -1.0])
        optf = OptimizationFunction{false}((x, p) -> sum(abs2, x), AutoEnzyme(); cons = cons)
        optprob = OptimizationBase.instantiate_function(
            optf, X, AutoEnzyme(), nothing, 4; cons_vjp = true, cons_jvp = true
        )
        v = reshape(V, size(X))
        @test optprob.cons_jvp(X, v) ≈ reshape(A * vec(V), 2, 2)
        @test vec(optprob.cons_vjp(X, V)) ≈ A' * vec(V)
    end
end

@testset "OOP" begin
    cons = (x, p) -> [x[1]^2 + x[2]^2]
    optf = OptimizationFunction{false}(
        rosenbrock,
        OptimizationBase.AutoEnzyme();
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0, OptimizationBase.AutoEnzyme(),
        nothing, 1, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test optprob.hess(x0) == H1

    @test optprob.cons(x0) == [0.0]

    @test optprob.cons_j([5.0, 3.0]) == [10.0, 6.0]

    @test optprob.cons_h(x0) == [[2.0 0.0; 0.0 2.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]]
    optf = OptimizationFunction{false}(
        rosenbrock,
        OptimizationBase.AutoEnzyme();
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0, OptimizationBase.AutoEnzyme(),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test optprob.hess(x0) == H1
    @test optprob.cons(x0) == [0.0, 0.0]
    @test optprob.cons_j([5.0, 3.0]) ≈ [10.0 6.0; -0.149013 -0.958924] rtol = 1.0e-6
    @test optprob.cons_h(x0) == [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]

    # A user `cons_j` is used for the products instead of differentiating `cons`
    user_J = [1.0 2.0; 3.0 4.0]
    optf = OptimizationFunction{false}(
        rosenbrock,
        OptimizationBase.AutoEnzyme(),
        cons = cons, cons_j = (x, p) -> user_J
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0, OptimizationBase.AutoEnzyme(),
        nothing, 2, cons_vjp = true, cons_jvp = true
    )
    @test optprob.cons_vjp([5.0, 3.0], [1.0, 2.0]) == user_J' * [1.0, 2.0]
    @test optprob.cons_jvp([5.0, 3.0], [0.5, 0.5]) == user_J * [0.5, 0.5]

    # The user's own products still take precedence
    optf = OptimizationFunction{false}(
        rosenbrock,
        OptimizationBase.AutoEnzyme(),
        cons = cons, cons_j = (x, p) -> user_J,
        cons_vjp = (x, v, p) -> [-1.0, -1.0], cons_jvp = (x, v, p) -> [-2.0, -2.0]
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0, OptimizationBase.AutoEnzyme(),
        nothing, 2, cons_vjp = true, cons_jvp = true
    )
    @test optprob.cons_vjp([5.0, 3.0], [1.0, 2.0]) == [-1.0, -1.0]
    @test optprob.cons_jvp([5.0, 3.0], [0.5, 0.5]) == [-2.0, -2.0]

    cons = (x, p) -> [x[1]^2 + x[2]^2]
    optf = OptimizationFunction{false}(
        rosenbrock,
        OptimizationBase.AutoFiniteDiff();
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        OptimizationBase.AutoFiniteDiff(),
        nothing, 1, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) ≈ G1 rtol = 1.0e-6
    @test optprob.hess(x0) ≈ H1 rtol = 1.0e-6

    @test optprob.cons(x0) == [0.0]

    @test optprob.cons_j([5.0, 3.0]) ≈ [10.0, 6.0] rtol = 1.0e-6

    @test optprob.cons_h(x0) ≈ [[2.0 0.0; 0.0 2.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]]
    optf = OptimizationFunction{false}(
        rosenbrock,
        OptimizationBase.AutoFiniteDiff();
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        OptimizationBase.AutoFiniteDiff(),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) ≈ G1 rtol = 1.0e-6
    @test optprob.hess(x0) ≈ H1 rtol = 1.0e-6
    @test optprob.cons(x0) == [0.0, 0.0]
    @test optprob.cons_j([5.0, 3.0]) ≈ [10.0 6.0; -0.149013 -0.958924] rtol = 1.0e-6
    @test optprob.cons_h(x0) ≈ [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2]
    optf = OptimizationFunction{false}(
        rosenbrock,
        OptimizationBase.AutoForwardDiff();
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        OptimizationBase.AutoForwardDiff(),
        nothing, 1, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test optprob.hess(x0) == H1

    @test optprob.cons(x0) == [0.0]

    @test optprob.cons_j([5.0, 3.0]) == [10.0, 6.0]

    @test optprob.cons_h(x0) == [[2.0 0.0; 0.0 2.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]]
    optf = OptimizationFunction{false}(
        rosenbrock,
        OptimizationBase.AutoForwardDiff();
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        OptimizationBase.AutoForwardDiff(),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test optprob.hess(x0) == H1
    @test optprob.cons(x0) == [0.0, 0.0]
    @test optprob.cons_j([5.0, 3.0]) ≈ [10.0 6.0; -0.149013 -0.958924] rtol = 1.0e-6
    @test optprob.cons_h(x0) == [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2]
    optf = OptimizationFunction{false}(
        rosenbrock,
        OptimizationBase.AutoReverseDiff();
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        OptimizationBase.AutoReverseDiff(),
        nothing, 1, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test optprob.hess(x0) == H1

    @test optprob.cons(x0) == [0.0]

    @test optprob.cons_j([5.0, 3.0]) == [10.0, 6.0]

    @test optprob.cons_h(x0) == [[2.0 0.0; 0.0 2.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]]
    optf = OptimizationFunction{false}(
        rosenbrock,
        OptimizationBase.AutoReverseDiff();
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        OptimizationBase.AutoReverseDiff(),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test optprob.hess(x0) == H1
    @test optprob.cons(x0) == [0.0, 0.0]
    @test optprob.cons_j([5.0, 3.0]) ≈ [10.0 6.0; -0.149013 -0.958924] rtol = 1.0e-6
    @test optprob.cons_h(x0) == [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2]
    optf = OptimizationFunction{false}(
        rosenbrock,
        OptimizationBase.AutoReverseDiff(; compile = true);
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        OptimizationBase.AutoReverseDiff(; compile = true),
        nothing, 1, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test optprob.hess(x0) == H1

    @test optprob.cons(x0) == [0.0]

    @test optprob.cons_j([5.0, 3.0]) == [10.0, 6.0]

    @test optprob.cons_h(x0) == [[2.0 0.0; 0.0 2.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]]
    optf = OptimizationFunction{false}(
        rosenbrock,
        OptimizationBase.AutoReverseDiff(; compile = true);
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        OptimizationBase.AutoReverseDiff(; compile = true),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test optprob.hess(x0) == H1
    @test optprob.cons(x0) == [0.0, 0.0]
    @test optprob.cons_j([5.0, 3.0]) ≈ [10.0 6.0; -0.149013 -0.958924] rtol = 1.0e-6
    @test optprob.cons_h(x0) == [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2]
    optf = OptimizationFunction{false}(
        rosenbrock,
        AutoSparse(OptimizationBase.AutoForwardDiff());
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        AutoSparse(OptimizationBase.AutoForwardDiff()),
        nothing, 1, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test Array(optprob.hess(x0)) ≈ H1

    @test optprob.cons(x0) == [0.0]

    @test optprob.cons_j([5.0, 3.0]) == [10.0, 6.0]

    @test optprob.cons_h(x0) == [[2.0 0.0; 0.0 2.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]]
    optf = OptimizationFunction{false}(
        rosenbrock,
        AutoSparse(OptimizationBase.AutoForwardDiff());
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        AutoSparse(OptimizationBase.AutoForwardDiff()),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test Array(optprob.hess(x0)) ≈ H1
    @test optprob.cons(x0) == [0.0, 0.0]
    @test Array(optprob.cons_j([5.0, 3.0])) ≈ [10.0 6.0; -0.149013 -0.958924] rtol = 1.0e-6
    @test Array.(optprob.cons_h(x0)) ≈ [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2]
    optf = OptimizationFunction{false}(
        rosenbrock,
        AutoSparse(OptimizationBase.AutoFiniteDiff());
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        AutoSparse(OptimizationBase.AutoFiniteDiff()),
        nothing, 1, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) ≈ G1 rtol = 1.0e-4
    @test Array(optprob.hess(x0)) ≈ H1

    @test optprob.cons(x0) == [0.0]

    @test optprob.cons_j([5.0, 3.0]) ≈ [10.0, 6.0]

    @test optprob.cons_h(x0) == [[2.0 0.0; 0.0 2.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]]
    optf = OptimizationFunction{false}(
        rosenbrock,
        AutoSparse(OptimizationBase.AutoFiniteDiff());
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        AutoSparse(OptimizationBase.AutoForwardDiff()),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test Array(optprob.hess(x0)) ≈ H1
    @test optprob.cons(x0) == [0.0, 0.0]
    @test Array(optprob.cons_j([5.0, 3.0])) ≈ [10.0 6.0; -0.149013 -0.958924] rtol = 1.0e-6
    @test Array.(optprob.cons_h(x0)) ≈ [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2]
    optf = OptimizationFunction{false}(
        rosenbrock,
        AutoSparse(OptimizationBase.AutoReverseDiff());
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        AutoSparse(OptimizationBase.AutoReverseDiff()),
        nothing, 1, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test optprob.hess(x0) == H1

    @test optprob.cons(x0) == [0.0]

    @test optprob.cons_j([5.0, 3.0]) == [10.0, 6.0]

    @test optprob.cons_h(x0) == [[2.0 0.0; 0.0 2.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]]
    optf = OptimizationFunction{false}(
        rosenbrock,
        AutoSparse(OptimizationBase.AutoReverseDiff());
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        AutoSparse(OptimizationBase.AutoReverseDiff()),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test Array(optprob.hess(x0)) ≈ H1
    @test optprob.cons(x0) == [0.0, 0.0]
    @test Array(optprob.cons_j([5.0, 3.0])) ≈ [10.0 6.0; -0.149013 -0.958924] rtol = 1.0e-6
    @test Array.(optprob.cons_h(x0)) ≈ [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2]
    optf = OptimizationFunction{false}(
        rosenbrock,
        AutoSparse(OptimizationBase.AutoReverseDiff(; compile = true));
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        AutoSparse(OptimizationBase.AutoReverseDiff(; compile = true)),
        nothing, 1, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test optprob.hess(x0) == H1
    @test optprob.cons(x0) == [0.0]

    @test optprob.cons_j([5.0, 3.0]) == [10.0, 6.0]

    @test optprob.cons_h(x0) == [[2.0 0.0; 0.0 2.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]]
    optf = OptimizationFunction{false}(
        rosenbrock,
        AutoSparse(OptimizationBase.AutoReverseDiff(; compile = true));
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0,
        AutoSparse(OptimizationBase.AutoReverseDiff(; compile = true)),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test Array(optprob.hess(x0)) ≈ H1
    @test optprob.cons(x0) == [0.0, 0.0]
    @test Array(optprob.cons_j([5.0, 3.0])) ≈ [10.0 6.0; -0.149013 -0.958924] rtol = 1.0e-6
    @test Array.(optprob.cons_h(x0)) ≈ [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2]
    optf = OptimizationFunction{false}(
        rosenbrock,
        AutoZygote();
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0, AutoZygote(),
        nothing, 1, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test optprob.hess(x0) == H1
    @test optprob.cons(x0) == [0.0]

    @test optprob.cons_j([5.0, 3.0]) == [10.0, 6.0]

    @test optprob.cons_h(x0) == [[2.0 0.0; 0.0 2.0]]

    cons = (x, p) -> [x[1]^2 + x[2]^2, x[2] * sin(x[1]) - x[1]]
    optf = OptimizationFunction{false}(
        rosenbrock,
        AutoZygote();
        cons
    )
    optprob = OptimizationBase.instantiate_function(
        optf, x0, AutoZygote(),
        nothing, 2, g = true, h = true, cons_j = true, cons_h = true
    )

    @test optprob.grad(x0) == G1
    @test Array(optprob.hess(x0)) ≈ H1
    @test optprob.cons(x0) == [0.0, 0.0]
    @test optprob.cons_j([5.0, 3.0]) ≈ [10.0 6.0; -0.149013 -0.958924] rtol = 1.0e-6
    @test Array.(optprob.cons_h(x0)) ≈ [[2.0 0.0; 0.0 2.0], [-0.0 1.0; 1.0 0.0]]
end

using MLUtils

@testset "Stochastic gradient" begin
    x0 = rand(10000)
    y0 = sin.(x0)
    data = MLUtils.DataLoader((x0, y0), batchsize = 100)

    function loss(coeffs, data)
        ypred = [evalpoly(data[1][i], coeffs) for i in eachindex(data[1])]
        return sum(abs2, ypred .- data[2])
    end

    optf = OptimizationFunction(loss, AutoForwardDiff())
    optf = OptimizationBase.instantiate_function(
        optf, rand(3), AutoForwardDiff(), iterate(data)[1], g = true, fg = true
    )
    G0 = zeros(3)
    optf.grad(G0, ones(3), (x0, y0))
    stochgrads = []
    i = 0
    for (x, y) in data
        G = zeros(3)
        optf.grad(G, ones(3), (x, y))
        push!(stochgrads, copy(G))
        G1 = zeros(3)
        optf.fg(G1, ones(3), (x, y))
        @test G ≈ G1 rtol = 1.0e-6
    end
    @test G0 ≈ sum(stochgrads) rtol = 1.0e-1

    optf = OptimizationFunction(loss, AutoReverseDiff())
    optf = OptimizationBase.instantiate_function(
        optf, rand(3), AutoReverseDiff(), iterate(data)[1], g = true, fg = true
    )
    G0 = zeros(3)
    optf.grad(G0, ones(3), (x0, y0))
    stochgrads = []
    for (x, y) in data
        G = zeros(3)
        optf.grad(G, ones(3), (x, y))
        push!(stochgrads, copy(G))
        G1 = zeros(3)
        optf.fg(G1, ones(3), (x, y))
        @test G ≈ G1 rtol = 1.0e-6
    end
    @test G0 ≈ sum(stochgrads) rtol = 1.0e-1

    optf = OptimizationFunction(loss, AutoZygote())
    optf = OptimizationBase.instantiate_function(
        optf, rand(3), AutoZygote(), iterate(data)[1], g = true, fg = true
    )
    G0 = zeros(3)
    optf.grad(G0, ones(3), (x0, y0))
    stochgrads = []
    for (x, y) in data
        G = zeros(3)
        optf.grad(G, ones(3), (x, y))
        push!(stochgrads, copy(G))
        G1 = zeros(3)
        optf.fg(G1, ones(3), (x, y))
        @test G ≈ G1 rtol = 1.0e-6
    end
    @test G0 ≈ sum(stochgrads) rtol = 1.0e-1

    optf = OptimizationFunction(loss, AutoEnzyme())
    optf = OptimizationBase.instantiate_function(
        optf, rand(3), AutoEnzyme(mode = set_runtime_activity(Reverse)),
        iterate(data)[1], g = true, fg = true
    )
    G0 = zeros(3)
    optf.grad(G0, ones(3), (x0, y0))
    stochgrads = []
    for (x, y) in data
        G = zeros(3)
        optf.grad(G, ones(3), (x, y))
        push!(stochgrads, copy(G))
        G1 = zeros(3)
        optf.fg(G1, ones(3), (x, y))
        @test G ≈ G1 rtol = 1.0e-6
    end
    @test G0 ≈ sum(stochgrads) rtol = 1.0e-1
end

@testset "user-supplied grad is used by the generated fg!" begin
    # A supplied `f.grad` must drive `fg!` rather than being replaced by a fresh AD
    # preparation: rebuilding it silently discards whatever tuning the caller did
    # (SciML/Optimization.jl#1282).
    ncalls = Ref(0)
    rosen(x, p = nothing) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
    function rosen_grad!(res, x, p = nothing)
        ncalls[] += 1
        res[1] = -2 * (1 - x[1]) - 400 * x[1] * (x[2] - x[1]^2)
        res[2] = 200 * (x[2] - x[1]^2)
        return res
    end

    Gref = zeros(2)
    rosen_grad!(Gref, [0.5, 0.7])

    adtypes = (
        AutoForwardDiff(), AutoReverseDiff(), AutoZygote(), AutoEnzyme(),
        AutoSparse(AutoZygote()),
    )
    for adtype in adtypes, g in (false, true)
        optf = OptimizationBase.instantiate_function(
            OptimizationFunction(rosen, adtype; grad = rosen_grad!),
            zeros(2), adtype, nothing; g, fg = true
        )
        optf.fg === nothing && continue
        ncalls[] = 0
        G = zeros(2)
        y = optf.fg(G, [0.5, 0.7])
        @test ncalls[] == 1
        @test y ≈ rosen([0.5, 0.7])
        @test G ≈ Gref

        # Without a user gradient the AD path still has to build its own preparation,
        # including when `fg` is requested but `g` is not.
        optf_ad = OptimizationBase.instantiate_function(
            OptimizationFunction(rosen, adtype), zeros(2), adtype, nothing; g, fg = true
        )
        Gad = zeros(2)
        @test optf_ad.fg(Gad, [0.5, 0.7]) ≈ rosen([0.5, 0.7])
        @test Gad ≈ Gref
    end
end

@testset "Enzyme out-of-place grad/fg wiring" begin
    rosen(x, p = nothing) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
    rosen_grad(x, p = nothing) = [
        -2 * (1 - x[1]) - 400 * x[1] * (x[2] - x[1]^2),
        200 * (x[2] - x[1]^2),
    ]
    ad = AutoEnzyme()
    z = [0.5, 0.7]
    gref = rosen_grad(z)

    # `g` alone must honour a supplied gradient; it used to be gated on `fg`.
    optf = OptimizationBase.instantiate_function(
        OptimizationFunction{false}(rosen, ad; grad = rosen_grad),
        zeros(2), ad, nothing; g = true, fg = false
    )
    @test optf.grad !== nothing
    @test optf.grad(z) ≈ gref

    # The AD `fg!` must return the buffer it differentiated into, with or without `g`.
    for g in (false, true)
        optf = OptimizationBase.instantiate_function(
            OptimizationFunction{false}(rosen, ad), zeros(2), ad, nothing; g, fg = true
        )
        y, G = optf.fg(z)
        @test y ≈ rosen(z)
        @test G ≈ gref
    end
end

@testset "Enzyme Hessian batch cap" begin
    n = 17
    x = collect(range(0.1, 1.7; length = n))
    quartic(x, p = nothing) = sum(abs2(abs2(xi)) for xi in x)
    expected_hessian = Matrix(Diagonal(12 .* x .^ 2))

    enzyme_ext = Base.get_extension(OptimizationBase, :OptimizationEnzymeExt)
    @test enzyme_ext._hessian_batch_width(4) == 4
    @test enzyme_ext._hessian_batch_width(n) == 8

    θ = ComponentVector(; x)
    optf = OptimizationBase.instantiate_function(
        OptimizationFunction(quartic, AutoEnzyme()), θ, AutoEnzyme(), nothing;
        h = true, fgh = true
    )
    gradient = similar(θ)
    hessian = similar(expected_hessian)
    optf.hess(hessian, θ)
    @test hessian ≈ expected_hessian
    optf.fgh(gradient, hessian, θ)
    @test hessian ≈ expected_hessian

    optf_oop = OptimizationBase.instantiate_function(
        OptimizationFunction{false}(quartic, AutoEnzyme()), x, AutoEnzyme(), nothing;
        h = true, fgh = true
    )
    @test optf_oop.hess(x) ≈ expected_hessian
    _, hessian_oop = optf_oop.fgh(x)
    @test hessian_oop ≈ expected_hessian
end

# Mock solvers for the `cons_vjp`/`cons_jvp` request logic of `OptimizationCache`.
struct _AllowsConsProducts end
SciMLBase.allowsconsvjp(::_AllowsConsProducts) = true
SciMLBase.allowsconsjvp(::_AllowsConsProducts) = true
struct _RequiresConsProducts end
SciMLBase.allowsconsvjp(::_RequiresConsProducts) = true
SciMLBase.allowsconsjvp(::_RequiresConsProducts) = true
SciMLBase.requiresconsvjp(::_RequiresConsProducts) = true
SciMLBase.requiresconsjvp(::_RequiresConsProducts) = true

@testset "constraint Jacobian products" begin
    OB = OptimizationBase

    # Whether the backend has a native (matrix-free) mode for each product. `SecondOrder`
    # differentiates first-order quantities with its inner backend.
    @test !OB._native_vjp(AutoForwardDiff())
    @test !OB._native_vjp(AutoFiniteDiff())
    @test !OB._native_vjp(AutoSparse(AutoForwardDiff()))
    @test OB._native_vjp(AutoReverseDiff())
    @test OB._native_vjp(AutoZygote())
    @test OB._native_vjp(DifferentiationInterface.SecondOrder(AutoForwardDiff(), AutoZygote()))
    @test !OB._native_vjp(SciMLBase.NoAD())
    @test OB._native_jvp(AutoForwardDiff())
    @test !OB._native_jvp(AutoZygote())

    n, m = 8, 4
    calls = Ref(0)
    # banded: c_i depends on θ_{2i-1}, θ_{2i}; two colors
    function cons_ip!(res, θ, p)
        calls[] += 1
        for i in 1:m
            res[i] = θ[2i - 1]^2 * p[1] + sin(θ[2i])
        end
        return nothing
    end
    cons_oop(θ, p) = (calls[] += 1; [θ[2i - 1]^2 * p[1] + sin(θ[2i]) for i in 1:m])
    function jac_exact(θ, p)
        J = zeros(eltype(θ), m, n)
        for i in 1:m
            J[i, 2i - 1] = 2θ[2i - 1] * p[1]
            J[i, 2i] = cos(θ[2i])
        end
        return J
    end
    x = collect(range(0.1, 1.0, length = n))
    p = [2.0]
    v = randn(Xoshiro(1), m)
    w = randn(Xoshiro(2), n)
    Jref = jac_exact(x, p)
    proto = spzeros(Bool, m, n)
    for i in 1:m
        proto[i, 2i - 1] = true
        proto[i, 2i] = true
    end
    known = AutoSparse(
        AutoForwardDiff(); sparsity_detector = ADTypes.KnownJacobianSparsityDetector(proto)
    )

    @testset "forward mode: Jᵀv through one chunked Jacobian ($ad)" for ad in (
            AutoForwardDiff(), AutoSparse(AutoForwardDiff()), known,
        )
        # in-place
        f = OptimizationFunction(sum, ad; cons = cons_ip!)
        fi = OptimizationBase.instantiate_function(
            f, x, ad, p, m; cons_j = true, cons_vjp = true
        )
        J = zeros(m, n)
        fi.cons_j(J, x)
        res = zeros(n)
        calls[] = 0
        fi.cons_vjp(res, x, v)
        @test calls[] == 1
        @test res ≈ J' * v
        # a wider `θ` must not write into the `eltype(x)` buffer
        xd = ForwardDiff.Dual.(x, 1.0)
        resd = similar(xd)
        fi.cons_vjp(resd, xd, v)
        @test ForwardDiff.value.(resd) ≈ res
        # the buffer must not be corrupted by the dual call
        fi.cons_vjp(res, x, v)
        @test res ≈ J' * v

        # out-of-place
        f_oop = OptimizationFunction{false}((θ, p) -> sum(θ), ad; cons = cons_oop)
        fi_oop = OptimizationBase.instantiate_function(
            f_oop, x, ad, p, m; cons_j = true, cons_vjp = true
        )
        J_oop = fi_oop.cons_j(x)
        calls[] = 0
        r_oop = fi_oop.cons_vjp(x, v)
        @test calls[] == 1
        @test r_oop ≈ J_oop' * v
        @test ForwardDiff.value.(fi_oop.cons_vjp(xd, v)) ≈ r_oop
    end

    @testset "cons_vjp requested without cons_j" begin
        f = OptimizationFunction(sum, AutoSparse(AutoForwardDiff()); cons = cons_ip!)
        fi = OptimizationBase.instantiate_function(f, x, f.adtype, p, m; cons_vjp = true)
        @test fi.cons_j === nothing
        res = zeros(n)
        fi.cons_vjp(res, x, v)
        @test res ≈ Jref' * v
    end

    @testset "native products" begin
        # reverse mode: native pullback for Jᵀv, the Jacobian for Jv
        f = OptimizationFunction(sum, AutoReverseDiff(); cons = cons_ip!)
        fi = OptimizationBase.instantiate_function(
            f, x, f.adtype, p, m; cons_vjp = true, cons_jvp = true
        )
        res = zeros(n)
        fi.cons_vjp(res, x, v)
        @test res ≈ Jref' * v
        resm = zeros(m)
        fi.cons_jvp(resm, x, w)
        @test resm ≈ Jref * w

        # forward mode: native pushforward for Jv
        f = OptimizationFunction(sum, AutoForwardDiff(); cons = cons_ip!)
        fi = OptimizationBase.instantiate_function(f, x, f.adtype, p, m; cons_jvp = true)
        fi.cons_jvp(resm, x, w)
        @test resm ≈ Jref * w
    end

    @testset "a user cons_j takes precedence over differentiating cons" begin
        jcalls = Ref(0)
        function cons_j_ip!(J, θ, p)
            jcalls[] += 1
            J .= jac_exact(θ, p)
            return nothing
        end
        # Not differentiable by ForwardDiff/ReverseDiff/SparseConnectivityTracer: any AD of it
        # (including at instantiation) throws.
        function cons_float!(res, θ, p)
            for i in 1:m
                res[i] = Float64(θ[2i - 1])^2 * p[1] + sin(Float64(θ[2i]))
            end
            return nothing
        end
        @testset "$ad" for ad in (
                AutoForwardDiff(), AutoFiniteDiff(), AutoReverseDiff(),
                AutoSparse(AutoForwardDiff()), SciMLBase.NoAD(),
            )
            cons = ad isa AutoFiniteDiff ? cons_ip! : cons_float!
            f = OptimizationFunction(sum, ad; cons, cons_j = cons_j_ip!)
            fi = OptimizationBase.instantiate_function(
                f, x, ad, p, m; cons_j = true, cons_vjp = true, cons_jvp = true
            )
            res = zeros(n)
            jcalls[] = 0
            fi.cons_vjp(res, x, v)
            @test jcalls[] == 1
            @test res ≈ Jref' * v
            resm = zeros(m)
            fi.cons_jvp(resm, x, w)
            @test jcalls[] == 2
            @test resm ≈ Jref * w
        end

        # the buffer handed to the user's `cons_j` keeps `cons_jac_prototype`'s structure
        function cons_j_sparse!(J, θ, p)
            @assert J isa SparseMatrixCSC && nnz(J) == 2m
            for i in 1:m
                J[i, 2i - 1] = 2θ[2i - 1] * p[1]
                J[i, 2i] = cos(θ[2i])
            end
            return nothing
        end
        f = OptimizationFunction(
            sum, AutoForwardDiff(); cons = cons_float!, cons_j = cons_j_sparse!,
            cons_jac_prototype = proto
        )
        fi = OptimizationBase.instantiate_function(f, x, f.adtype, p, m; cons_vjp = true)
        res = zeros(n)
        fi.cons_vjp(res, x, v)
        @test res ≈ Jref' * v

        # out-of-place
        cons_float_oop(θ, p) = [Float64(θ[2i - 1])^2 * p[1] + sin(Float64(θ[2i])) for i in 1:m]
        f = OptimizationFunction{false}(
            (θ, p) -> sum(θ), AutoForwardDiff();
            cons = cons_float_oop, cons_j = (θ, p) -> (jcalls[] += 1; jac_exact(θ, p))
        )
        fi = OptimizationBase.instantiate_function(
            f, x, f.adtype, p, m; cons_vjp = true, cons_jvp = true
        )
        jcalls[] = 0
        @test fi.cons_vjp(x, v) ≈ Jref' * v
        @test fi.cons_jvp(x, w) ≈ Jref * w
        @test jcalls[] == 2
    end

    @testset "NoAD passes v and p to a user cons_vjp/cons_jvp" begin
        f = OptimizationFunction(
            sum; cons = cons_ip!,
            cons_vjp = (res, θ, v, p) -> mul!(res, transpose(jac_exact(θ, p)), v),
            cons_jvp = (res, θ, w, p) -> mul!(res, jac_exact(θ, p), w)
        )
        fi = OptimizationBase.instantiate_function(f, x, SciMLBase.NoAD(), p, m)
        res = zeros(n)
        fi.cons_vjp(res, x, v)
        @test res ≈ Jref' * v
        fi.cons_vjp(res, x, v, 2p)
        @test res ≈ jac_exact(x, 2p)' * v
        resm = zeros(m)
        fi.cons_jvp(resm, x, w)
        @test resm ≈ Jref * w
    end

    @testset "OptimizationCache requests a product only when it can use it" begin
        allows = _AllowsConsProducts()
        requires = _RequiresConsProducts()
        f_fwd = OptimizationFunction(sum, AutoForwardDiff(); cons = cons_ip!)
        f_rev = OptimizationFunction(sum, AutoReverseDiff(); cons = cons_ip!)
        f_rev_j = OptimizationFunction(sum, AutoReverseDiff(); cons = cons_ip!, cons_j = (J, θ, p) -> nothing)
        f_noad_j = OptimizationFunction(sum; cons = cons_ip!, cons_j = (J, θ, p) -> nothing)
        f_user = OptimizationFunction(
            sum, AutoForwardDiff(); cons = cons_ip!, cons_vjp = (res, θ, v, p) -> nothing
        )

        # A solver that only allows the product gets it only when it is matrix-free.
        @test !OB._request_cons_vjp(allows, f_fwd)
        @test OB._request_cons_jvp(allows, f_fwd)
        @test OB._request_cons_vjp(allows, f_rev)
        @test !OB._request_cons_jvp(allows, f_rev)
        @test !OB._request_cons_vjp(allows, f_rev_j)
        @test !OB._request_cons_vjp(allows, f_noad_j)
        @test OB._request_cons_vjp(allows, f_user)
        # A solver that requires it always gets it.
        for f in (f_fwd, f_rev, f_rev_j, f_noad_j, f_user)
            @test OB._request_cons_vjp(requires, f)
            @test OB._request_cons_jvp(requires, f)
        end
        # Neither: never.
        @test !OB._request_cons_vjp(nothing, f_user)
    end
end
