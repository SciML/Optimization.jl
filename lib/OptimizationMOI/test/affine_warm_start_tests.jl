# Included by core_tests.jl, which supplies OptimizationMOI, OptimizationBase,
# HiGHS, MathOptInterface, ModelingToolkitBase, and Test.

# Isolate this specialization from the other MockOptimizer tests: this model
# stores all start attributes, but intentionally does not advertise NLPBlock.
const AffineStartMock = MathOptInterface.Utilities.MockOptimizer{
    MathOptInterface.Utilities.UniversalFallback{MathOptInterface.Utilities.Model{Float64}},
    Float32,
}
MathOptInterface.supports(::AffineStartMock, ::MathOptInterface.NLPBlock) = false

@testset "Affine MOI duals and warm starts" begin
    MOI = MathOptInterface
    getdual = OptimizationMOI.get_dual
    AF = MOI.ScalarAffineFunction{Float64}
    GT = MOI.GreaterThan{Float64}
    LT = MOI.LessThan{Float64}
    indices(model, F, S) = MOI.get(model, MOI.ListOfConstraintIndices{F, S}())
    function new_mock()
        mock = MOI.Utilities.MockOptimizer(
            MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}()), Float32
        )
        # No solution is needed to inspect the model and its start attributes.
        MOI.Utilities.set_mock_optimize!(mock, m -> MOI.Utilities.mock_optimize!(m, MOI.INFEASIBLE))
        return mock
    end

    # min x1 + 2x2 - 3x3 + 7; x1+x2+3 >= 5, x1+5 <= 8.
    # The optimum (2,0,1) has multipliers +1, 0, lower(x2)=+1,
    # upper(x3)=-3. Every bound is finite to exercise all start entries.
    f = OptimizationFunction(
        (x, p) -> x[1] + 2x[2] - 3x[3] + 7, AutoSymbolics();
        cons = (out, x, p) -> (out .= [x[1] + x[2] + 3, x[1] + 5])
    )
    prob = OptimizationProblem(
        f, [1.0, 1.0, 0.0];
        lb = [0.0, 0.0, -5.0], ub = [5.0, 5.0, 1.0],
        lcons = [5.0, -Inf], ucons = [Inf, 8.0]
    )

    @testset "LP solution and snapshots" begin
        optimizer = HiGHS.Optimizer()
        cache = init(prob, optimizer)
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [2.0, 0.0, 1.0] atol = 1.0e-7
        @test sol.objective ≈ 6.0 atol = 1.0e-7
        d = getdual(sol)
        @test keys(d) == (:constraints, :lower, :upper, :reduced_costs)
        @test d.constraints ≈ [1.0, 0.0] atol = 1.0e-7
        @test d.lower ≈ [0.0, 1.0, 0.0] atol = 1.0e-7
        @test d.upper ≈ [0.0, 0.0, -3.0] atol = 1.0e-7
        @test d.reduced_costs ≈ d.lower + d.upper atol = 1.0e-7
        # Stationarity with MOI's minimization sign convention.
        @test [1.0, 2.0, -3.0] ≈
            [d.constraints[1] + d.constraints[2], d.constraints[1], 0.0] + d.reduced_costs atol = 1.0e-7
        @test getdual(sol, 1) ≈ d.constraints[1]
        @test getdual(sol, 2) ≈ d.constraints[2]

        saved = deepcopy(d)
        OptimizationBase.reinit!(cache; u0 = [1.5, 0.5, 1.0])
        sol2 = solve!(cache)
        @test sol2.u ≈ sol.u atol = 1.0e-7
        @test getdual(sol) == saved
        # A new solve with the same live optimizer must not mutate sol's snapshot.
        other = OptimizationProblem(
            OptimizationFunction((x, p) -> 4x[1], AutoSymbolics()), [0.5];
            lb = [1.0], ub = [2.0]
        )
        sol3 = solve(other, optimizer)
        @test sol3.u ≈ [1.0] atol = 1.0e-7
        @test getdual(sol3).lower ≈ [4.0] atol = 1.0e-7
        @test getdual(sol) == saved
    end

    @testset "Maximization and equality signs" begin
        mf = OptimizationFunction(
            (x, p) -> 2x[1] + x[2] + 3, AutoSymbolics();
            cons = (out, x, p) -> (out[1] = x[1] + x[2])
        )
        mp = OptimizationProblem(
            mf, [1.0, 2.0]; sense = OptimizationBase.MaxSense,
            lb = [0.0, 0.0], ub = [2.0, Inf], lcons = [3.0], ucons = [3.0]
        )
        sol = solve(mp, HiGHS.Optimizer())
        @test sol.u ≈ [2.0, 1.0] atol = 1.0e-7
        @test sol.objective ≈ 8.0 atol = 1.0e-7
        d = getdual(sol)
        # MOI's dual cone convention is independent of objective sense.
        @test d.constraints ≈ [-1.0] atol = 1.0e-7
        @test d.lower ≈ [0.0, 0.0] atol = 1.0e-7
        @test d.upper ≈ [-1.0, 0.0] atol = 1.0e-7
        @test d.reduced_costs ≈ [-1.0, 0.0] atol = 1.0e-7
        @test getdual(sol, 1) ≈ -1.0 atol = 1.0e-7
    end

    @testset "Quadratic and ranged AutoSymbolics constraints" begin
        qf = OptimizationFunction(
            (x, p) -> (x[1] - 3)^2 + 4, AutoSymbolics();
            cons = (out, x, p) -> (out[1] = x[1] + 2)
        )
        qp = OptimizationProblem(
            qf, [0.5]; lb = [-2.0], ub = [4.0],
            lcons = [-Inf], ucons = [3.0]
        )
        sol = solve(qp, HiGHS.Optimizer())
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [1.0] atol = 1.0e-5
        @test sol.objective ≈ 8.0 atol = 1.0e-5
        d = getdual(sol)
        @test d.constraints ≈ [-4.0] atol = 1.0e-5
        @test d.reduced_costs ≈ [0.0] atol = 1.0e-5
        @test 2 * (sol.u[1] - 3) ≈ d.constraints[1] + d.reduced_costs[1] atol = 1.0e-5
        # A finite lower and upper bound generates a comparison expression.
        ranged = OptimizationProblem(
            qf, [0.5]; lb = [-2.0], ub = [4.0],
            lcons = [2.0], ucons = [3.0]
        )
        ranged_sol = solve(ranged, HiGHS.Optimizer())
        @test ranged_sol.u ≈ [1.0] atol = 1.0e-5
        @test ranged_sol.objective ≈ 8.0 atol = 1.0e-5
        @test getdual(ranged_sol).constraints ≈ [-4.0] atol = 1.0e-5
    end

    @testset "Ranged bounds keep their exact numeric values" begin
        # The lower bound of a comparison must not round-trip through text:
        # 4096.1f0 is 4096.10009765625 as a Float64, not 4096.1.
        lf = OptimizationFunction(
            (x, p) -> 2 * x[1] + 7, AutoSymbolics();
            cons = (out, x, p) -> (out[1] = x[1] + 2)
        )
        for (lo, hi) in ((4096.1f0, 5000.0f0), (1 // 2, 3 // 2))
            lp = OptimizationProblem(
                lf, [0.0]; lb = [-1.0e4], ub = [1.0e4],
                lcons = [lo], ucons = [hi]
            )
            lsol = solve(lp, HiGHS.Optimizer())
            @test lsol.retcode == ReturnCode.Success
            ci = only(indices(lsol.original, AF, MOI.Interval{Float64}))
            set = MOI.get(lsol.original, MOI.ConstraintSet(), ci)
            fn = MOI.get(lsol.original, MOI.ConstraintFunction(), ci)
            @test set.lower - fn.constant == Float64(lo) - 2
            @test lsol.u[1] + 2 >= Float64(lo) - 1.0e-7
            @test lsol.u[1] ≈ Float64(lo) - 2 atol = 1.0e-7
        end
    end

    @testset "MTK system and parameter update" begin
        @variables z
        @parameters a
        sys = complete(
            OptimizationSystem(
                a * z + 5, [z], [a];
                constraints = [z ≳ 2.0], name = :affine_dual_system
            )
        )
        p = OptimizationProblem(
            sys, [z => 0.0, a => 2.0];
            lb = [-1.0], ub = [4.0], grad = false, hess = false
        )
        sol = solve(p, HiGHS.Optimizer())
        @test sol.u ≈ [2.0] atol = 1.0e-7
        @test sol.objective ≈ 9.0 atol = 1.0e-7
        @test abs(only(getdual(sol).constraints)) ≈ 2.0 atol = 1.0e-7

        # A vector parameter avoids MTKParameters-specific reinitialization.
        pf = OptimizationFunction(
            (x, p) -> p[1] * x[1] + 5, AutoSymbolics();
            cons = (out, x, p) -> (out[1] = x[1] + p[2])
        )
        pp = OptimizationProblem(
            pf, [1.0], [2.0, 1.0];
            lb = [0.0], ub = [5.0], lcons = [3.0], ucons = [Inf]
        )
        cache = init(pp, HiGHS.Optimizer())
        before = solve!(cache)
        saved = deepcopy(getdual(before))
        OptimizationBase.reinit!(cache; p = [3.0, 0.0], u0 = [2.0])
        after = solve!(cache)
        @test before.u ≈ [2.0] atol = 1.0e-7
        @test after.u ≈ [3.0] atol = 1.0e-7
        @test after.objective ≈ 14.0 atol = 1.0e-7
        @test getdual(after).constraints ≈ [3.0] atol = 1.0e-7
        @test getdual(before) == saved
    end

    @testset "Objective constant stays out of the solver" begin
        # An additive constant would change relative tolerances such as the MIP
        # gap, so it is only added to the reported objective.
        model = solve(prob, new_mock()).original
        @test MOI.get(model, MOI.ObjectiveFunction{AF}()).constant == 0.0
        shifted = OptimizationProblem(
            OptimizationFunction(
                (x, p) -> -x[1] - 2x[2] + 1.0e8, AutoSymbolics();
                cons = (out, x, p) -> (out[1] = x[1] + x[2])
            ),
            [0.0, 0.0]; lb = [0.0, 0.0], ub = [1.0, 1.0], int = [true, true],
            lcons = [-Inf], ucons = [1.0]
        )
        sol = solve(shifted, HiGHS.Optimizer())
        @test sol.u ≈ [0.0, 1.0] atol = 1.0e-7
        @test sol.objective == 1.0e8 - 2
    end

    @testset "Unavailable duals" begin
        mip = OptimizationProblem(
            OptimizationFunction((x, p) -> x[1], AutoSymbolics()), [0.0];
            lb = [0.0], ub = [1.0], int = [true]
        )
        sol = solve(mip, HiGHS.Optimizer())
        @test sol.retcode == ReturnCode.Success
        @test getdual(sol).constraints === nothing
        @test getdual(sol).lower === nothing
        @test getdual(sol).upper === nothing
        @test getdual(sol).reduced_costs === nothing
        @test getdual(sol, 1) === nothing

        infeasible = OptimizationProblem(
            OptimizationFunction(
                (x, p) -> x[1], AutoSymbolics();
                cons = (out, x, p) -> (out[1] = x[1])
            ), [0.0];
            lb = [0.0], ub = [1.0], lcons = [2.0], ucons = [Inf]
        )
        bad = solve(infeasible, HiGHS.Optimizer())
        @test MOI.get(bad.original, MOI.TerminationStatus()) == MOI.INFEASIBLE
        # A dual infeasibility certificate is not an optimal dual solution.
        @test getdual(bad).constraints === nothing
        @test getdual(bad).reduced_costs === nothing
        # HiGHS may still return an infeasible primal point for diagnostics.

        unbounded = OptimizationProblem(
            OptimizationFunction((x, p) -> -x[1], AutoSymbolics()), [0.0];
            lb = [0.0], ub = [Inf]
        )
        unbounded_sol = solve(unbounded, HiGHS.Optimizer(); output_flag = false)
        @test MOI.get(unbounded_sol.original, MOI.DualStatus()) !== MOI.FEASIBLE_POINT
        @test getdual(unbounded_sol).constraints === nothing
        @test getdual(unbounded_sol).lower === nothing
        @test getdual(unbounded_sol).upper === nothing
        @test getdual(unbounded_sol).reduced_costs === nothing
    end

    @testset "Affine reinit may change a bound-free variable count" begin
        f = OptimizationFunction((x, p) -> x[1]^2 + x[1], AutoSymbolics())
        cache = init(OptimizationProblem(f, [0.0]), HiGHS.Optimizer(); output_flag = false)
        OptimizationBase.reinit!(cache; u0 = zeros(2))
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test length(sol.u) == 2
        @test sol.u[1] ≈ -0.5 atol = 1.0e-6
        @test sol.objective ≈ -0.25 atol = 1.0e-6

        starts = (lower = [0.1], upper = [-0.1])
        mock_cache = init(OptimizationProblem(f, [0.0]), new_mock(); dual_values = starts)
        old_u0 = copy(mock_cache.u0)
        @test_throws ArgumentError OptimizationBase.reinit!(mock_cache; u0 = zeros(2))
        @test mock_cache.u0 == old_u0
        @test mock_cache.dual_start[] == starts
        OptimizationBase.reinit!(mock_cache; u0 = zeros(2), dual_values = nothing)
        @test length(mock_cache.u0) == 2
        @test mock_cache.dual_start[] === nothing
    end

    @testset "All starts propagate through init, solve and reinit" begin
        starts = (constraints = [1.25, -0.5], lower = [0.1, 0.2, 0.3], upper = [-0.1, -0.2, -0.3])
        function check_starts(model, x0, d)
            vars = MOI.get(model, MOI.ListOfVariableIndices())
            lo = indices(model, MOI.VariableIndex, GT)
            hi = indices(model, MOI.VariableIndex, LT)
            c1 = only(indices(model, AF, GT))
            c2 = only(indices(model, AF, LT))
            @test MOI.get(model, MOI.VariablePrimalStart(), vars) ≈ x0
            @test MOI.get(model, MOI.ConstraintDualStart(), lo) ≈ d.lower
            @test MOI.get(model, MOI.ConstraintDualStart(), hi) ≈ d.upper
            @test MOI.get(model, MOI.ConstraintDualStart(), [c1, c2]) ≈ d.constraints
        end
        cache = init(prob, new_mock(); dual_values = starts)
        sol = solve!(cache)
        check_starts(sol.original, prob.u0, starts)
        newstarts = (constraints = [2.0, -1.0], lower = [0.4, 0.5, 0.6], upper = [-0.4, -0.5, -0.6])
        x0 = [2.0, 0.5, 0.8]
        OptimizationBase.reinit!(cache; u0 = x0, dual_values = newstarts)
        sol2 = solve!(cache)
        check_starts(sol2.original, x0, newstarts)
        OptimizationBase.reinit!(cache; u0 = prob.u0)
        kept = solve!(cache)
        check_starts(kept.original, prob.u0, newstarts)
        OptimizationBase.reinit!(cache; dual_values = nothing)
        cleared = solve!(cache).original
        @test MOI.get(cleared, MOI.ConstraintDualStart(), only(indices(cleared, AF, GT))) === nothing
        sol3 = solve(prob, new_mock(); dual_values = starts)
        check_starts(sol3.original, prob.u0, starts)

        # A complete result tuple can be reused as a start.
        result = getdual(solve(prob, HiGHS.Optimizer()))
        reused = solve(prob, new_mock(); dual_values = result).original
        check_starts(reused, prob.u0, result)
    end

    @testset "Start validation and unsupported attributes" begin
        for field in (:constraints, :lower, :upper)
            expected = field === :constraints ? 2 : 3
            for n in (expected - 1, expected + 1)
                bad = NamedTuple{(field,)}((zeros(n),))
                @test_throws ArgumentError init(prob, new_mock(); dual_values = bad)
                cache = init(prob, new_mock())
                @test_throws ArgumentError OptimizationBase.reinit!(cache; dual_values = bad)
            end
        end
        starts = (constraints = [1.25, -0.5], lower = [0.1, 0.2, 0.3], upper = [-0.1, -0.2, -0.3])
        cache = init(prob, new_mock(); dual_values = starts)
        old_u0 = copy(cache.u0)
        old_starts = cache.dual_start[]
        @test_throws ArgumentError OptimizationBase.reinit!(cache; u0 = [1.0])
        @test cache.u0 == old_u0
        @test length(cache.u0) == 3
        @test cache.dual_start[] == old_starts
        # A non-tuple start reaches the validator instead of the typed cache field.
        @test_throws ArgumentError init(prob, new_mock(); dual_values = [1.0])
        # Check only attributes that this HiGHS version explicitly rejects.
        h = HiGHS.Optimizer()
        for (CI, kwargs) in (
                (MOI.ConstraintIndex{AF, GT}, (dual_values = (constraints = [1.0, 0.0],),)),
                (MOI.ConstraintIndex{MOI.VariableIndex, GT}, (dual_values = (lower = zeros(3),),)),
                (MOI.ConstraintIndex{MOI.VariableIndex, LT}, (dual_values = (upper = zeros(3),),)),
            )
            if !MOI.supports(h, MOI.ConstraintDualStart(), CI)
                @test_throws MOI.UnsupportedAttribute begin
                    cache = init(prob, HiGHS.Optimizer(); kwargs...)
                    solve!(cache)
                end
            end
        end
    end
end
