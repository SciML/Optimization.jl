# This file is included by core_tests.jl, which supplies the test and solver imports.
@testset "MOI dual solutions and warm starts" begin
    MOI = MathOptInterface
    getdual = OptimizationMOI.get_dual

    # The first constraint is active, the second inactive. At the optimum the
    # third variable is at its lower bound and the fourth at its upper bound.
    objective(x, p) = sum((x[i] - p[i])^2 for i in eachindex(x))
    constraints!(res, x, p) = (res .= [x[1] + x[2], x[1]^2 + x[2]^2])
    f = OptimizationFunction(objective, AutoForwardDiff(); cons = constraints!)
    function make_problem(p)
        return OptimizationProblem(
            f, [0.5, 1.5, 0.5, 0.5], p;
            lb = [-5.0, -5.0, 0.0, -5.0], ub = [5.0, 5.0, 5.0, 1.0],
            lcons = [2.0, -Inf], ucons = [2.0, 10.0]
        )
    end
    prob = make_problem([2.0, 2.0, -1.0, 3.0])
    lower(i) = MOI.ConstraintIndex{MOI.VariableIndex, MOI.GreaterThan{Float64}}(i)
    upper(i) = MOI.ConstraintIndex{MOI.VariableIndex, MOI.LessThan{Float64}}(i)

    @testset "Ipopt results and indexed access" begin
        sol = solve(prob, Ipopt.Optimizer(); print_level = 0)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [1.0, 1.0, 0.0, 1.0] atol = 1.0e-5
        dual = getdual(sol)
        @test keys(dual) == (:constraints, :lower, :upper, :reduced_costs)
        # MOI uses a positive sign for a lower bound and negative for an upper.
        @test dual.constraints ≈ [-2.0, 0.0] atol = 1.0e-5
        @test dual.lower ≈ [0.0, 0.0, 2.0, 0.0] atol = 1.0e-5
        @test dual.upper ≈ [0.0, 0.0, 0.0, -4.0] atol = 1.0e-5
        @test dual.reduced_costs ≈ dual.lower + dual.upper atol = 1.0e-7
        for i in 1:2
            @test getdual(sol, i) ≈ dual.constraints[i] atol = 1.0e-8
        end
    end

    @testset "start propagation, kwargs and reinit" begin
        starts = (
            constraints = [-1.5, -0.25],
            lower = [0.1, 0.2, 1.5, 0.4],
            upper = [-0.1, -0.2, -0.3, -3.5],
        )
        cache = init(
            prob, Ipopt.Optimizer(); dual_values = starts,
            print_level = 0, warm_start_init_point = "yes"
        )
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [1.0, 1.0, 0.0, 1.0] atol = 1.0e-5
        # Convergence alone would not establish that the starts reached MOI.
        @test MOI.get(sol.original, MOI.RawOptimizerAttribute("warm_start_init_point")) == "yes"
        @test MOI.get(sol.original, MOI.NLPBlockDualStart()) == starts.constraints
        for i in 1:4
            @test MOI.get(sol.original, MOI.ConstraintDualStart(), lower(i)) == starts.lower[i]
            @test MOI.get(sol.original, MOI.ConstraintDualStart(), upper(i)) == starts.upper[i]
        end

        dual = getdual(sol)
        saved = deepcopy(dual)
        # The whole output tuple is reusable: `reduced_costs` is ignored.
        OptimizationBase.reinit!(cache; u0 = copy(sol.u), dual_values = dual)
        sol2 = solve!(cache)
        @test sol2.retcode == ReturnCode.Success
        @test sol2.u ≈ sol.u atol = 1.0e-5
        @test MOI.get(sol2.original, MOI.NLPBlockDualStart()) ≈ saved.constraints atol = 1.0e-8
        @test getdual(sol) == saved

        # A partial tuple must not require any of the other start fields.
        OptimizationBase.reinit!(cache; u0 = [0.8, 1.2, 0.1, 0.8], dual_values = (constraints = [-2.0, 0.0],))
        sol3 = solve!(cache)
        @test sol3.retcode == ReturnCode.Success
        @test MOI.get(sol3.original, MOI.NLPBlockDualStart()) == [-2.0, 0.0]
        @test getdual(sol) == saved

        sol5 = solve(
            prob, Ipopt.Optimizer(); dual_values = (constraints = [-2.0, 0.0],),
            print_level = 0, warm_start_init_point = "yes"
        )
        @test MOI.get(sol5.original, MOI.NLPBlockDualStart()) == [-2.0, 0.0]

        # Non-dense start vectors are materialized before reaching the solver.
        sol6 = solve(
            prob, Ipopt.Optimizer(); dual_values = (constraints = sparsevec([1], [-2.0], 2),),
            print_level = 0, warm_start_init_point = "yes"
        )
        @test sol6.retcode == ReturnCode.Success
        @test sol6.u ≈ sol5.u atol = 1.0e-6
        start = MOI.get(sol6.original, MOI.NLPBlockDualStart())
        @test start isa Vector{Float64}
        @test start == [-2.0, 0.0]
    end

    @testset "result status helper" begin
        @test OptimizationMOI._is_point(MOI.FEASIBLE_POINT)
        @test !OptimizationMOI._is_point(MOI.INFEASIBILITY_CERTIFICATE)
        @test !OptimizationMOI._is_point(MOI.NO_SOLUTION)
        @test OptimizationMOI._is_dual_point(MOI.FEASIBLE_POINT)
        @test OptimizationMOI._is_dual_point(MOI.NEARLY_FEASIBLE_POINT)
        @test !OptimizationMOI._is_dual_point(MOI.INFEASIBLE_POINT)
        @test !OptimizationMOI._is_dual_point(MOI.UNKNOWN_RESULT_STATUS)
    end

    @testset "solution snapshots survive optimizer reuse" begin
        optimizer = Ipopt.Optimizer()
        sol1 = solve(prob, optimizer; print_level = 0)
        dual1 = deepcopy(getdual(sol1))
        # Reuse empties the same optimizer but yields different multipliers.
        sol2 = solve(make_problem([1.0, 1.0, -2.0, 4.0]), optimizer; print_level = 0)
        @test sol2.retcode == ReturnCode.Success
        @test getdual(sol2).lower[3] ≈ 4.0 atol = 1.0e-5
        @test getdual(sol2).upper[4] ≈ -6.0 atol = 1.0e-5
        @test getdual(sol1) == dual1
        @test getdual(sol1, 1) ≈ dual1.constraints[1] atol = 1.0e-8
    end

    @testset "invalid starts" begin
        for field in (:constraints, :lower, :upper)
            expected = field === :constraints ? 2 : 4
            for n in (expected - 1, expected + 1)
                bad = NamedTuple{(field,)}((zeros(n),))
                @test_throws ArgumentError init(prob, Ipopt.Optimizer(); dual_values = bad, print_level = 0)
                cache = init(prob, Ipopt.Optimizer(); print_level = 0)
                @test_throws ArgumentError OptimizationBase.reinit!(cache; dual_values = bad)
            end
        end
        for bad in (
                (lower = [nothing, 0.0, 0.0, 0.0],), # starts must be all numbers
                (constraint_primal = [2.0, 2.0],), # unknown field
                [-2.0, 0.0], # not a named tuple
            )
            @test_throws ArgumentError init(prob, Ipopt.Optimizer(); dual_values = bad, print_level = 0)
        end
        # A rejected reinit! leaves the cache unchanged.
        cache = init(prob, Ipopt.Optimizer(); print_level = 0)
        old_p = cache.p
        @test_throws ArgumentError OptimizationBase.reinit!(
            cache; p = [0.0, 0.0, 0.0, 0.0], dual_values = (lower = zeros(3),)
        )
        @test cache.p === old_p
        @test cache.dual_start[] === nothing
        @test_throws ArgumentError OptimizationBase.reinit!(cache; u0 = [1.0])
        @test length(cache.u0) == 4
    end

    @testset "NLopt without dual support" begin
        opt = MOI.OptimizerWithAttributes(
            NLopt.Optimizer, "algorithm" => :LD_SLSQP, "xtol_rel" => 1.0e-8
        )
        sol = solve(prob, opt)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [1.0, 1.0, 0.0, 1.0] atol = 1.0e-4
        # NLopt supplies a primal solution but no MOI dual solution. Asking for
        # the aggregate must not accidentally query unavailable attributes.
        dual = getdual(sol)
        @test dual.constraints === nothing
        @test dual.lower === nothing
        @test dual.upper === nothing
        @test dual.reduced_costs === nothing
        @test getdual(sol, 1) === nothing

        # Explicit unsupported starts must not be silently ignored.
        cache = init(
            prob, opt; dual_values = (
                constraints = [-2.0, 0.0], lower = [0.0, 0.0, 2.0, 0.0],
                upper = [0.0, 0.0, 0.0, -4.0],
            )
        )
        @test_throws MOI.UnsupportedAttribute solve!(cache)
    end

    @testset "Failed solves omit dual snapshots" begin
        infeasible = OptimizationProblem(
            OptimizationFunction(
                (x, p) -> x[1], AutoForwardDiff();
                cons = (res, x, p) -> (res[1] = x[1]; nothing)
            ),
            [0.0]; lb = [0.0], ub = [1.0], lcons = [2.0], ucons = [Inf]
        )
        bad = solve(infeasible, Ipopt.Optimizer(); print_level = 0)
        @test MOI.get(bad.original, MOI.DualStatus()) == MOI.INFEASIBLE_POINT
        @test getdual(bad).constraints === nothing
        @test getdual(bad).lower === nothing
        @test getdual(bad).upper === nothing
        @test getdual(bad).reduced_costs === nothing
        @test getdual(bad, 1) === nothing

        unbounded = OptimizationProblem(
            OptimizationFunction((x, p) -> -x[1], AutoForwardDiff()), [1.0]
        )
        unknown = solve(unbounded, Ipopt.Optimizer(); print_level = 0, maxiters = 20)
        @test MOI.get(unknown.original, MOI.DualStatus()) == MOI.UNKNOWN_RESULT_STATUS
        @test getdual(unknown).constraints === nothing
        @test getdual(unknown).lower === nothing
        @test getdual(unknown).upper === nothing
        @test getdual(unknown).reduced_costs === nothing
    end
end
