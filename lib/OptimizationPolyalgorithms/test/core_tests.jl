using OptimizationPolyalgorithms, OptimizationBase, ForwardDiff
using Test

@testset "OptimizationPolyalgorithms.jl" begin
    rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
    x0 = zeros(2)
    _p = [1.0, 100.0]
    l1 = rosenbrock(x0, _p)

    optprob = OptimizationFunction(rosenbrock, OptimizationBase.AutoForwardDiff())
    prob = OptimizationProblem(optprob, x0, _p)
    sol = OptimizationBase.solve(prob, PolyOpt(), maxiters = 1000)
    @test 10 * sol.objective < l1
end

if isdefined(OptimizationBase.SciMLBase, :alg_spec) && isdefined(OptimizationBase.SciMLBase, :OptimizationAlgSpec)
    @testset "alg_spec" begin
        s = OptimizationBase.SciMLBase.alg_spec(PolyOpt)
        @test s isa OptimizationBase.SciMLBase.OptimizationAlgSpec
        @test s.id === :polyopt
        @test OptimizationBase.SciMLBase.alg_spec(PolyOpt()) == s
    end
end
