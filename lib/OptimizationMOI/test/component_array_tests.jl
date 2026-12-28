using ComponentArrays: ComponentArray
using ForwardDiff: ForwardDiff
using OptimizationMOI, Ipopt
using OptimizationBase: AutoForwardDiff, NoAD, OptimizationFunction, OptimizationProblem, init,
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

@testset "Flat primal for analytic callbacks" begin
    opt = MathOptInterface.OptimizerWithAttributes(
        Ipopt.Optimizer, "print_level" => 0, "tol" => 1.0e-10,
        "hessian_approximation" => "limited-memory"
    )

    @testset "row-matrix u0" begin
        p = [2.0, 4.0]
        f(x, p) = sum(abs2, x .- p)
        g!(g, x, p) = (g .= 2 .* (x .- p))
        h!(h, x, p) = (
            h .= 0; for i in axes(h, 1)
                h[i, i] = 2.0
            end
        )
        prob = OptimizationProblem(
            OptimizationFunction(f, NoAD(); grad = g!, hess = h!),
            reshape([0.0, 0.0], 1, 2), p
        )
        sol = solve(prob, opt)
        @test successful_retcode(sol)
        @test vec(sol.u) ≈ p
        @test sol.objective < 1.0e-12
    end

    @testset "Matrix u0" begin
        grad!(G, x, p) = (G .= 2 .* x)
        cons!(res, x, p) = (res .= x)
        cons_j!(J, x, p) = (
            J .= 0; for i in 1:4
                J[i, i] = 1.0
            end
        )
        prob = OptimizationProblem(
            OptimizationFunction(
                (x, p) -> sum(abs2, x), NoAD(); grad = grad!, cons = cons!, cons_j = cons_j!
            ),
            [1.0 2.0; 3.0 4.0], nothing; lcons = fill(-Inf, 4), ucons = fill(Inf, 4)
        )
        evaluator = init(prob, opt).evaluator
        x = [1.0, 3.0, 2.0, 4.0]
        G = zeros(4)
        MathOptInterface.eval_objective_gradient(evaluator, G, x)
        @test G == [2.0, 6.0, 4.0, 8.0]
        res = zeros(4)
        MathOptInterface.eval_constraint(evaluator, res, x)
        @test res == x
        @test successful_retcode(solve(prob, opt))
    end

    @testset "ComponentVector u0 with Vector-typed analytic derivatives" begin
        grad!(G::Vector, x::Vector, p) = (G .= 2 .* (x .- p))
        prob = OptimizationProblem(
            OptimizationFunction(
                (x::Vector, p) -> sum(abs2, x .- p), NoAD(); grad = grad!
            ),
            ComponentArray(a = 0.0, b = 0.0), [1.0, 2.0]
        )
        sol = solve(prob, opt)
        @test successful_retcode(sol)
        @test collect(sol.u) ≈ [1.0, 2.0]
    end

    @testset "structured evaluation leaves inputs intact" begin
        x0 = ComponentArray(x = 0.5, y = 1.5)
        prob = OptimizationProblem(
            OptimizationFunction((x, p) -> x.x^2 + 3 * x.y^2, AutoForwardDiff()), x0, nothing
        )
        evaluator = init(prob, opt).evaluator
        x0_copy = copy(collect(x0))
        trials = ([1.0, 2.0], [3.0, -1.0])
        saved = map(copy, trials)
        values = (13.0, 12.0)
        gradients = ([2.0, 12.0], [6.0, -6.0])
        G = zeros(2)
        for i in (1, 2, 1)
            @test MathOptInterface.eval_objective(evaluator, trials[i]) == values[i]
            MathOptInterface.eval_objective_gradient(evaluator, G, trials[i])
            @test G == gradients[i]
        end
        @test trials == saved
        @test collect(x0) == x0_copy
        @test collect(init(prob, opt).evaluator.reinit_cache.u0) == x0_copy
    end
end
