using OptimizationBase, Test, SciMLBase, ForwardDiff
using OptimizationBase: OptimizationCache, reinit!
using SparseConnectivityTracer, SparseMatrixColorings

# Regression tests for #1383: `reinit!` must update the instantiated closures when it
# replaces `p`.

struct ReinitAlg end
SciMLBase.requiresgradient(::ReinitAlg) = true
SciMLBase.allowsfg(::ReinitAlg) = true
SciMLBase.allowsconstraints(::ReinitAlg) = true
SciMLBase.requiresconsjac(::ReinitAlg) = true

struct ReinitHessAlg end
SciMLBase.requiresgradient(::ReinitHessAlg) = true
SciMLBase.requireshessian(::ReinitHessAlg) = true

objective(x, p) = (p[1] - x[1])^2
grad!(G, x, p) = (G[1] = -2 * (p[1] - x[1]); nothing)
cons!(res, x, p) = (res[1] = p[1] * x[1]; nothing)

@testset "derivatives use the new p" begin
    G = zeros(1)
    optf = OptimizationFunction(objective, OptimizationBase.AutoForwardDiff(); cons = cons!)
    prob = OptimizationProblem(optf, [0.0], [1.0]; lcons = [-Inf], ucons = [Inf])
    cache = OptimizationCache(prob, ReinitAlg())
    reinit!(cache; p = [2.0])
    cache.f.grad(G, [0.0])
    @test G ≈ [-4.0]
    @test cache.f.fg(G, [0.0]) ≈ 4.0
    J = zeros(1, 1)
    cache.f.cons_j(J, [1.0])
    @test J ≈ [2.0;;]

    prob = OptimizationProblem(OptimizationFunction(objective; grad = grad!), [0.0], [1.0])
    cache = OptimizationCache(prob, ReinitAlg())
    reinit!(cache; p = [2.0])
    cache.f.grad(G, [0.0])
    @test G ≈ [-4.0]
end

@testset "closures are rebuilt only when p is replaced" begin
    optf = OptimizationFunction(objective, OptimizationBase.AutoForwardDiff())
    cache = OptimizationCache(OptimizationProblem(optf, [0.0], [1.0]), ReinitAlg())
    f = cache.f
    reinit!(cache; u0 = [1.0])
    @test cache.f === f
    cache.p[1] = 3.0
    G = zeros(1)
    cache.f.grad(G, [0.0])
    @test G ≈ [-6.0]
    reinit!(cache; p = [2.0])
    @test cache.f !== f
end

@testset "p that changes the sparsity structure is rejected" begin
    obj(x, p) = p[1] > 0 ? x[1]^2 : x[2]^2
    optf = OptimizationFunction(obj, AutoSparse(OptimizationBase.AutoForwardDiff()))
    cache = OptimizationCache(OptimizationProblem(optf, [1.0, 1.0], [1.0]), ReinitHessAlg())
    reinit!(cache; p = [2.0])
    f = cache.f
    @test_throws ArgumentError reinit!(cache; u0 = [5.0, 5.0], p = [-1.0])
    @test cache.f === f
    @test cache.p == [2.0]
    @test cache.u0 == [1.0, 1.0]
end
