using OptimizationPRIMA, OptimizationBase, ForwardDiff, ModelingToolkit, ReverseDiff
using OptimizationBase: SciMLBase
using Test
import SciMLBase

@testset "OptimizationPRIMA.jl" begin
    rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
    x0 = zeros(2)
    _p = [1.0, 100.0]
    l1 = rosenbrock(x0, _p)

    prob = OptimizationProblem(rosenbrock, x0, _p)
    sol = OptimizationBase.solve(prob, UOBYQA(), maxiters = 1000)
    @test 10 * sol.objective < l1
    @test sol.retcode == SciMLBase.ReturnCode.Success
    sol = OptimizationBase.solve(prob, NEWUOA(), maxiters = 1000)
    @test 10 * sol.objective < l1
    @test sol.retcode == SciMLBase.ReturnCode.Success
    sol = OptimizationBase.solve(prob, BOBYQA(), maxiters = 1000)
    @test 10 * sol.objective < l1
    @test sol.retcode == SciMLBase.ReturnCode.Success
    sol = OptimizationBase.solve(prob, LINCOA(), maxiters = 1000)
    @test 10 * sol.objective < l1
    @test sol.retcode == SciMLBase.ReturnCode.Success
    @test_throws OptimizationBase.IncompatibleOptimizerError OptimizationBase.solve(
        prob, COBYLA(), maxiters = 1000
    )

    # Force MaxIters with a very small iteration budget — also exercises a
    # non-FTARGET_ACHIEVED/SMALL_TR_RADIUS return path.
    sol_maxit = OptimizationBase.solve(prob, UOBYQA(), maxiters = 3)
    @test sol_maxit.retcode == SciMLBase.ReturnCode.MaxIters

    @testset "cache_store_prob" begin
        cache = OptimizationBase.init(prob, NEWUOA(); maxiters = 1000)
        @test cache.prob === nothing
        @test OptimizationBase.solve!(cache).cache.prob === nothing
        cache = OptimizationBase.init(
            prob, NEWUOA(); maxiters = 1000, cache_store_prob = Val(true)
        )
        @test cache.prob === prob
        sol = OptimizationBase.solve!(cache)
        @test sol.cache.prob === prob
        @test 10 * sol.objective < l1
    end

    @testset "sciml_prima_retcode enum mapping" begin
        m = OptimizationPRIMA.sciml_prima_retcode
        # PRIMA treats both SMALL_TR_RADIUS and FTARGET_ACHIEVED as success.
        @test m(PRIMA.FTARGET_ACHIEVED) == SciMLBase.ReturnCode.Success
        @test m(PRIMA.SMALL_TR_RADIUS) == SciMLBase.ReturnCode.Success
        @test m(PRIMA.MAXFUN_REACHED) == SciMLBase.ReturnCode.MaxIters
        @test m(PRIMA.MAXTR_REACHED) == SciMLBase.ReturnCode.MaxIters
        @test m(PRIMA.NO_SPACE_BETWEEN_BOUNDS) == SciMLBase.ReturnCode.InitialFailure
        @test m(PRIMA.ZERO_LINEAR_CONSTRAINT) == SciMLBase.ReturnCode.InitialFailure
        @test m(PRIMA.INVALID_INPUT) == SciMLBase.ReturnCode.InitialFailure
        @test m(PRIMA.NAN_INF_X) == SciMLBase.ReturnCode.Unstable
        @test m(PRIMA.NAN_INF_F) == SciMLBase.ReturnCode.Unstable
        @test m(PRIMA.NAN_INF_MODEL) == SciMLBase.ReturnCode.Unstable
        @test m(PRIMA.DAMAGING_ROUNDING) == SciMLBase.ReturnCode.ConvergenceFailure
        @test m(PRIMA.TRSUBP_FAILED) == SciMLBase.ReturnCode.Failure
        @test m(PRIMA.ASSERTION_FAILS) == SciMLBase.ReturnCode.Failure
        @test m(PRIMA.VALIDATION_FAILS) == SciMLBase.ReturnCode.Failure
        @test m(PRIMA.MEMORY_ALLOCATION_FAILS) == SciMLBase.ReturnCode.Failure
    end

    @testset "COBYLA nonlinear upper bounds" begin
        constraints(x) = [x[1]^2 + x[2]^2, x[1] * x[2]]
        cons!(res, x, p) = (res .= constraints(x))
        initial = [0.5, 0.5]
        lb = [0.0, 0.0]
        ub = [1.0, 1.0]
        ucons = [0.8, 2.0]
        f = OptimizationFunction(rosenbrock, AutoForwardDiff(); cons = cons!)
        problem = OptimizationProblem(
            f, initial, _p; lb, ub, lcons = [-Inf, -Inf], ucons
        )
        native, info = PRIMA.cobyla(
            x -> rosenbrock(x, _p), initial; xl = lb, xu = ub,
            nonlinear_ineq = x -> constraints(x) .- ucons
        )
        wrapped = OptimizationBase.solve(problem, COBYLA())
        @test wrapped.retcode == SciMLBase.ReturnCode.Success
        @test wrapped.u ≈ native
        @test wrapped.objective ≈ info.fx
    end

    function prima_con_2c(res, x, p)
        res .= [x[1] + x[2], x[2] * sin(x[1]) - x[1]]
    end
    optprob = OptimizationFunction(rosenbrock, AutoForwardDiff(), cons = prima_con_2c)
    prob = OptimizationProblem(optprob, x0, _p, lcons = [1, -100], ucons = [1, 100])
    sol = OptimizationBase.solve(prob, COBYLA(), maxiters = 1000)
    @test sol.objective < l1

    function prima_con_1c(res, x, p)
        res .= [x[1] + x[2]]
    end
    optprob = OptimizationFunction(rosenbrock, AutoForwardDiff(), cons = prima_con_1c)
    prob = OptimizationProblem(optprob, x0, _p, lcons = [1], ucons = [1])
    sol = OptimizationBase.solve(prob, COBYLA(), maxiters = 1000)
    @test sol.objective < l1

    prob = OptimizationProblem(optprob, x0, _p, lcons = [1], ucons = [5])
    sol = OptimizationBase.solve(prob, COBYLA(), maxiters = 1000)
    @test sol.objective < l1

    function prima_con_nl(res, x, p)
        res .= [x[2] * sin(x[1]) - x[1]]
    end
    optprob = OptimizationFunction(rosenbrock, AutoSymbolics(), cons = prima_con_nl)
    prob = OptimizationProblem(optprob, x0, _p, lcons = [10], ucons = [50])
    sol = OptimizationBase.solve(prob, COBYLA(), maxiters = 1000)
    @test 10 * sol.objective < l1

    # under MaxSense PRIMA minimizes -f (apply_sense); the callback must still see f (#858)
    @testset "Callback objective is in the user's sign ($sense)" for sense in (
            OptimizationBase.MinSense, OptimizationBase.MaxSense,
        )
        f = sense === OptimizationBase.MaxSense ? (x, p) -> -rosenbrock(x, p) : rosenbrock
        seen = []
        callback = (state, l) -> (push!(seen, (copy(state.u), state.objective, l)); false)
        prob = OptimizationProblem(OptimizationFunction(f, OptimizationBase.AutoForwardDiff()), x0, _p; sense)
        sol = solve(prob, NEWUOA(); callback, maxiters = 1000)
        @test sol.u ≈ [1.0, 1.0] atol = 1.0e-3
        @test sol.objective ≈ f(sol.u, _p)
        @test !isempty(seen)
        @test all(o ≈ f(u, _p) && l == o for (u, o, l) in seen)
    end
end

if isdefined(OptimizationBase.SciMLBase, :alg_spec) && isdefined(OptimizationBase.SciMLBase, :OptimizationAlgSpec)
    @testset "alg_spec" begin
        for (T, expected_id) in (
                (UOBYQA, :prima_uobyqa),
                (NEWUOA, :prima_newuoa),
                (BOBYQA, :prima_bobyqa),
                (LINCOA, :prima_lincoa),
                (COBYLA, :prima_cobyla),
            )
            s = SciMLBase.alg_spec(T)
            @test s isa SciMLBase.OptimizationAlgSpec
            @test s.id === expected_id
            @test s.derivative_free === true
            @test SciMLBase.alg_spec(T()) == s
        end
    end
end
