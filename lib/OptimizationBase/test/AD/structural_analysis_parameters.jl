using OptimizationBase, SymbolicAnalysis, Test

@testset "Structural analysis with vector parameters" begin
    f = OptimizationFunction{true}((x, p) -> exp(x[1] + p[1]) + x[1]^2)
    prob = OptimizationProblem(f, [0.4], [1.0])
    cache = OptimizationCache(prob, nothing; structural_analysis = true)
    @test cache.analysis_results.objective.curvature == SymbolicAnalysis.Convex
    @test cache.analysis_results.constraints === nothing
end
