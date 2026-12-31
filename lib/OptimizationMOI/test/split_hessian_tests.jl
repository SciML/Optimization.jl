using ADTypes: AbstractADType
using Ipopt: Ipopt
using LinearAlgebra: Symmetric
using MathOptInterface: MathOptInterface
using OptimizationBase: OptimizationBase
using OptimizationMOI: OptimizationFunction, OptimizationProblem, ReturnCode, init, solve
using SparseArrays: sparse, spdiagm
using Test: @test, @testset

struct SeparateHessianBackend <: AbstractADType end

# This backend supplies ready-to-call separate derivatives and retains the
# Lagrangian sparsity metadata even though it cannot supply a packed callback.
function OptimizationBase.instantiate_function(
        f::OptimizationFunction{true}, x, ::SeparateHessianBackend, p, num_cons; kwargs...
    )
    return f
end

@testset "Separate Hessians with a sparse Lagrangian prototype" begin
    @testset "Affine equality" begin
        affine_objective(x, p) = sum(abs2, x)
        affine_grad(g, x, p = nothing) = (g .= 2 .* x)
        affine_hess(H, x, p = nothing) = (H[1, 1] = H[2, 2] = 2)
        affine_cons(c, x, p = nothing) = (c[1] = sum(x))
        affine_cons_j(J, x, p = nothing) = fill!(J, 1)
        affine_cons_h(H, x, p = nothing) = fill!(only(H), 0)
        prototype = spdiagm(ones(2))
        f = OptimizationFunction(
            affine_objective, SeparateHessianBackend();
            grad = affine_grad, hess = affine_hess, cons = affine_cons,
            cons_j = affine_cons_j, cons_h = affine_cons_h, hess_prototype = prototype,
            lag_hess_prototype = prototype
        )
        x = [0.4, 0.6]
        prob = OptimizationProblem(f, x; lcons = [1.0], ucons = [1.0])
        @testset "Evaluator" begin
            evaluator = init(prob, Ipopt.Optimizer()).evaluator
            structure = MathOptInterface.hessian_lagrangian_structure(evaluator)
            values = fill(NaN, length(structure))
            MathOptInterface.eval_hessian_lagrangian(evaluator, values, x, 1.0, [1.0])
            upper = sparse(first.(structure), last.(structure), values, 2, 2)
            @test Symmetric(upper) == [2 0; 0 2]
        end

        @testset "Ipopt" begin
            sol = solve(prob, Ipopt.Optimizer(); print_level = 0)
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ [0.5, 0.5]
        end
    end

    objective(x, p) = x[1]^2 + 3x[1] * x[2] + 2x[2]^2
    function hess(H, x, p = nothing)
        H[1, 1] = 2
        H[1, 2] = H[2, 1] = 3
        return H[2, 2] = 4
    end
    cons(c, x, p = nothing) = (c .= (x[1]^2 + 3x[3]^2, 5x[2] * x[3]))
    function cons_j(J, x, p = nothing)
        return J .= [2x[1] 0 6x[3]; 0 5x[3] 5x[2]]
    end
    function cons_h(H, x, p = nothing)
        H[1][1, 1] = 2
        H[1][3, 3] = 6
        return H[2][2, 3] = H[2][3, 2] = 5
    end

    @testset "Sparse objective=$sparse_obj, sparse constraints=$sparse_cons" for
        (sparse_obj, sparse_cons, entries) in ((true, true, 6), (true, false, 9), (false, true, 9), (false, false, 6))
        hess_prototype = sparse_obj ? sparse([1 1 0; 1 1 0; 0 0 0]) : nothing
        cons_hess_prototype = sparse_cons ? [
                sparse([1 0 0; 0 0 0; 0 0 1]),
                sparse([0 0 0; 0 0 1; 0 1 0]),
            ] : nothing
        f = OptimizationFunction(
            objective, SeparateHessianBackend();
            hess, cons, cons_j, cons_h, hess_prototype, cons_hess_prototype,
            lag_hess_prototype = spdiagm(ones(3))
        )
        x = [1.0, 2.0, 3.0]
        prob = OptimizationProblem(f, x; lcons = zeros(2), ucons = zeros(2))
        evaluator = init(prob, Ipopt.Optimizer()).evaluator
        structure = MathOptInterface.hessian_lagrangian_structure(evaluator)
        values = fill(NaN, length(structure))
        for (σ, μ) in ((2.0, [3.0, -1.0]), (0.0, [0.0, 0.0]), (-1.0, [0.0, 2.0]))
            MathOptInterface.eval_hessian_lagrangian(evaluator, values, x, σ, μ)
            upper = sparse(first.(structure), last.(structure), values, 3, 3)
            @test Symmetric(upper) == [
                2σ + 2μ[1] 3σ 0
                3σ 4σ 5μ[2]
                0 5μ[2] 6μ[1]
            ]
        end
        @test length(structure) == entries
    end
end
