using ComponentArrays: ComponentArray
using ForwardDiff: ForwardDiff
using OptimizationMOI, Ipopt
using OptimizationBase: AutoForwardDiff, OptimizationFunction, OptimizationProblem, init,
    solve, successful_retcode
using MathOptInterface: MathOptInterface
using Test

@testset "Ipopt with ComponentArrays" begin
    x0 = ComponentArray(x = 0.5, y = 1.5, z = 2.5)
    lb = ComponentArray(x = 0.0, y = 0.0, z = 0.0)
    ub = ComponentArray(x = 2.0, y = 3.0, z = 4.0)
    p = ComponentArray(target = [1.0, 2.0, 3.0])
    objective(x, p) = (x.x - p.target[1])^2 + (x.y - p.target[2])^2 +
        (x.z - p.target[3])^2
    constraint!(c, x, p) = (c[1] = x.x * x.y)
    prob = OptimizationProblem(
        OptimizationFunction(objective, AutoForwardDiff(); cons = constraint!),
        x0, p; lb, ub, lcons = [2.0], ucons = [2.0]
    )
    opt = MathOptInterface.OptimizerWithAttributes(
        Ipopt.Optimizer, "print_level" => 0, "tol" => 1.0e-10
    )
    callback = function (state, _)
        @test state.u isa typeof(x0)
        return false
    end

    sol = solve(prob, opt; callback)
    @test successful_retcode(sol)
    @test sol.u ≈ p.target
    @test sol.objective < 1.0e-16

    evaluator = init(prob, opt).evaluator
    x = collect(x0)
    g = zeros(3)
    MathOptInterface.eval_objective_gradient(evaluator, g, x)
    @test g == [-1.0, -1.0, -1.0]

    j = zeros(3)
    MathOptInterface.eval_constraint_jacobian(evaluator, j, x)
    @test j == [1.5, 0.5, 0.0]

    h = zeros(6)
    MathOptInterface.eval_hessian_lagrangian(evaluator, h, x, 1.0, [3.0])
    @test h == [2.0, 3.0, 2.0, 0.0, 0.0, 2.0]

    for (evaluate, w, expected) in (
            (MathOptInterface.eval_constraint_jacobian_product, [1.0, 2.0, 3.0], [2.5]),
            (MathOptInterface.eval_constraint_jacobian_transpose_product, [2.0], [3.0, 1.0, 0.0]),
        )
        y = similar(expected)
        evaluate(evaluator, y, x, w)
        @test y == expected
    end
end
