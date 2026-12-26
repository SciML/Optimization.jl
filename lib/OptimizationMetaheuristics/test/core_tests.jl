using OptimizationMetaheuristics, OptimizationBase, Random
using Test

struct ProviderRNG <: Random.AbstractRNG
    provider::Module
    rng::Random.Xoshiro
end
Random.rng_native_52(::ProviderRNG) = UInt64
for T in (Bool, Int8, Int16, Int32, Int64, Int128, UInt8, UInt16, UInt32, UInt64, UInt128)
    @eval Random.rand(r::ProviderRNG, sp::Random.SamplerType{$T}) = rand(r.rng, sp)
end

Random.seed!(42)
@testset "OptimizationMetaheuristics.jl" begin
    rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
    x0 = zeros(2)
    _p = [1.0, 100.0]
    l1 = rosenbrock(x0, _p)
    optprob = OptimizationFunction(rosenbrock)
    prob = OptimizationBase.OptimizationProblem(
        optprob, x0, _p, lb = [-1.0, -1.0],
        ub = [1.0, 1.0]
    )
    sol = solve(prob, Metaheuristics.ECA())
    @test 10 * sol.objective < l1

    sol = solve(prob, Metaheuristics.DE())
    @test 10 * sol.objective < l1

    sol = solve(prob, Metaheuristics.PSO())
    @test 10 * sol.objective < l1

    sol = solve(prob, Metaheuristics.ABC())
    @test 10 * sol.objective < l1

    sol = solve(prob, Metaheuristics.CGSA(N = 100))
    @test 10 * sol.objective < l1

    sol = solve(prob, Metaheuristics.SA())
    @test 10 * sol.objective < l1

    sol = solve(prob, Metaheuristics.WOA())
    @test 10 * sol.objective < l1

    sol = solve(prob, Metaheuristics.ECA())
    @test 10 * sol.objective < l1

    sol = solve(prob, Metaheuristics.DE(), use_initial = true)
    @test 10 * sol.objective < l1

    sol = solve(prob, Metaheuristics.PSO(), use_initial = true)
    @test 10 * sol.objective < l1

    sol = solve(prob, Metaheuristics.ABC(), use_initial = true)
    @test 10 * sol.objective < l1

    sol = solve(prob, Metaheuristics.CGSA(N = 100), use_initial = true)
    @test 10 * sol.objective < l1

    sol = solve(prob, Metaheuristics.SA(), use_initial = true)
    @test 10 * sol.objective < l1

    sol = solve(prob, Metaheuristics.WOA(), use_initial = true)
    @test 10 * sol.objective < l1

    # Define the benchmark functions as multi-objective problems
    function sphere(x)
        f1 = sum(x .^ 2)
        f2 = sum((x .- 2.0) .^ 2)
        gx = [0.0]
        hx = [0.0]
        return [f1, f2], gx, hx
    end

    function rastrigin(x)
        f1 = sum(x .^ 2 .- 10 .* cos.(2 .* π .* x) .+ 10)
        f2 = sum((x .- 2.0) .^ 2 .- 10 .* cos.(2 .* π .* (x .- 2.0)) .+ 10)
        gx = [0.0]
        hx = [0.0]
        return [f1, f2], gx, hx
    end

    function rosenbrock(x)
        f1 = sum(100 .* (x[2:end] .- x[1:(end - 1)] .^ 2) .^ 2 .+ (x[1:(end - 1)] .- 1) .^ 2)
        f2 = sum(100 .* ((x[2:end] .- 2.0) .- (x[1:(end - 1)] .^ 2)) .^ 2 .+ ((x[1:(end - 1)] .- 1.0) .^ 2))
        gx = [0.0]
        hx = [0.0]
        return [f1, f2], gx, hx
    end

    function ackley(x)
        f1 = -20 * exp(-0.2 * sqrt(sum(x .^ 2) / length(x))) -
            exp(sum(cos.(2 * π .* x)) / length(x)) + 20 + ℯ
        f2 = -20 * exp(-0.2 * sqrt(sum((x .- 2.0) .^ 2) / length(x))) -
            exp(sum(cos.(2 * π .* (x .- 2.0))) / length(x)) + 20 + ℯ
        gx = [0.0]
        hx = [0.0]
        return [f1, f2], gx, hx
    end

    function dtlz2(x)
        g = sum((x[3:end] .- 0.5) .^ 2)
        f1 = (1 + g) * cos(x[1] * π / 2) * cos(x[2] * π / 2)
        f2 = (1 + g) * cos(x[1] * π / 2) * sin(x[2] * π / 2)
        gx = [0.0]
        hx = [0.0]
        return [f1, f2], gx, hx
    end

    function schaffer_n2(x)
        f1 = x[1]^2
        f2 = (x[1] - 2.0)^2
        gx = [0.0]
        hx = [0.0]
        return [f1, f2], gx, hx
    end
    # Define the testset
    @testset "Multi-Objective Optimization with Various Functions and Metaheuristics" begin
        # Define the problems and their bounds
        problems = [
            (sphere, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            (rastrigin, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            (rosenbrock, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            (ackley, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            (dtlz2, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            (schaffer_n2, [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
        ]

        nobjectives = 2
        npartitions = 100

        # Define the different algorithms
        algs = [
            Metaheuristics.NSGA2(),
            Metaheuristics.NSGA3(),
            Metaheuristics.SPEA2(),
            Metaheuristics.CCMO(Metaheuristics.NSGA2(N = 100, p_m = 0.001)),
            Metaheuristics.MOEAD_DE(
                Metaheuristics.gen_ref_dirs(nobjectives, npartitions),
                options = Metaheuristics.Options(debug = false, iterations = 10000)
            ),
            Metaheuristics.SMS_EMOA(),
        ]
        Random.seed!(42)
        # Run tests for each problem and algorithm
        for (prob_func, lb, ub) in problems
            prob_name = string(prob_func)
            for alg in algs
                alg_name = string(typeof(alg))
                @testset "$alg_name on $prob_name" begin
                    multi_obj_fun = MultiObjectiveOptimizationFunction(
                        (
                            x, p,
                        ) -> prob_func(x)
                    )
                    prob = OptimizationProblem(multi_obj_fun, lb; lb, ub)
                    # CCMO wraps a base algorithm and has no `N` on its own
                    # parameters, so the `use_initial` seeding path does not apply.
                    # Detect it by type rather than a stringified type name, which
                    # is fragile across Metaheuristics' type-printing changes.
                    if alg.parameters isa Metaheuristics.CCMO
                        sol = solve(prob, alg)
                    else
                        sol = solve(prob, alg; maxiters = 10000, use_initial = true)
                    end

                    # Tests
                    @test !isempty(sol.u)  # Check that a solution was found
                    @test all(lb .<= sol.u .<= ub)
                    @test all(isfinite, sol.u)
                    @test all(isfinite, sol.objective)
                    @test sol.objective ≈ prob_func(sol.u)[1]
                    front = pareto_solutions(sol)
                    @test !isempty(front)
                    @test all(
                        e -> all(lb .<= e.u .<= ub) && all(isfinite, e.u) &&
                            all(isfinite, e.objective),
                        front
                    )
                    @test all(e -> e.objective ≈ prob_func(e.u)[1], front)
                    for i in eachindex(front), j in eachindex(front)
                        i == j && continue
                        @test !(
                            all(front[j].objective .<= front[i].objective) &&
                                any(front[j].objective .< front[i].objective)
                        )
                    end
                    @test !any(
                        e -> all(e.objective .<= sol.objective) &&
                            any(e.objective .< sol.objective),
                        front
                    )
                end
            end
        end
    end

    @testset "fixed-bound Pareto entries are finite" begin
        fixed_lb = zeros(3)
        fixed_ub = [2.0, 0.0, 0.0]
        prob_fixed = OptimizationProblem(
            MultiObjectiveOptimizationFunction((x, p) -> schaffer_n2(x)), fixed_lb;
            lb = fixed_lb, ub = fixed_ub
        )
        sol_fixed = solve(
            prob_fixed,
            NSGA2(options = Metaheuristics.Options(seed = 1, iterations = 1000))
        )
        front_fixed = pareto_solutions(sol_fixed)
        @test all(fixed_lb .<= sol_fixed.u .<= fixed_ub)
        @test all(isfinite, sol_fixed.u)
        @test !isempty(front_fixed)
        @test all(
            e -> all(fixed_lb .<= e.u .<= fixed_ub) && all(isfinite, e.u) &&
                all(isfinite, e.objective),
            front_fixed
        )
    end

    @testset "pareto_solutions fallback and clash check" begin
        @test pareto_solutions === OptimizationBase.pareto_solutions
        @test isdefined(Metaheuristics, :pareto_front)
        prob_so = OptimizationProblem(
            OptimizationFunction((x, p) -> (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2),
            zeros(2), [1.0, 100.0]; lb = [-1.0, -1.0], ub = [1.0, 1.0]
        )
        sol_so = solve(prob_so, Metaheuristics.ECA())
        @test pareto_solutions(sol_so) == [(; u = sol_so.u, objective = sol_so.objective)]
    end

    @testset "Seeded bounded ZDT1 across MOO algorithms" begin
        function zdt1_mh(x, p)
            f1 = x[1]
            g = 1 + 9 * sum(x[2:end]) / (length(x) - 1)
            f2 = g * (1 - sqrt(f1 / g))
            return [f1, f2], [0.0], [0.0]
        end
        zdt_lb = zeros(3)
        zdt_ub = ones(3)
        mof_zdt = MultiObjectiveOptimizationFunction(zdt1_mh)
        prob_zdt = OptimizationProblem(mof_zdt, zdt_lb; lb = zdt_lb, ub = zdt_ub)
        zdt_algs = [
            Metaheuristics.NSGA2(),
            Metaheuristics.NSGA3(),
            Metaheuristics.SPEA2(),
            Metaheuristics.CCMO(Metaheuristics.NSGA2(N = 100, p_m = 0.001)),
            Metaheuristics.MOEAD_DE(
                Metaheuristics.gen_ref_dirs(2, 100),
                options = Metaheuristics.Options(debug = false, iterations = 1000)
            ),
            Metaheuristics.SMS_EMOA(),
        ]
        dominates(a, b) = all(a .<= b) && any(a .< b)
        Random.seed!(42)
        for alg in zdt_algs
            alg_name = string(nameof(typeof(alg.parameters)))
            @testset "$alg_name ZDT1" begin
                sol = alg.parameters isa Metaheuristics.CCMO ?
                    solve(prob_zdt, alg) : solve(prob_zdt, alg; maxiters = 1000)
                front = pareto_solutions(sol)
                @test length(front) >= 5
                @test sol.u == front[1].u
                @test sol.objective == front[1].objective
                @test all(
                    e -> all(zdt_lb .<= e.u .<= zdt_ub) && all(isfinite, e.objective),
                    front
                )
                @test all(e -> e.objective ≈ zdt1_mh(e.u, nothing)[1], front)
                # Representative is not dominated by any feasible point in population
                @test !any(
                    ind -> all(iszero, max.(0.0, Metaheuristics.gval(ind))) &&
                        all(iszero, Metaheuristics.hval(ind)) &&
                        dominates(Metaheuristics.fval(ind), sol.objective),
                    sol.original.population
                )
                for i in eachindex(front), j in eachindex(front)
                    i == j && continue
                    @test !dominates(front[j].objective, front[i].objective)
                end
                sorted_errs = sort(
                    [abs(e.objective[2] - (1 - sqrt(e.objective[1]))) for e in front]
                )
                @test sorted_errs[max(1, Int(ceil(0.5 * length(sorted_errs))))] < 0.01
                @test sorted_errs[max(1, Int(ceil(0.95 * length(sorted_errs))))] < 0.02
                @test maximum(
                    abs(e.objective[2] - (1 - sqrt(e.objective[1])))
                        for e in front if e.objective[1] > 1.0e-3
                ) < 0.05
                # MOEAD_DE's extreme (1, 0) boundary weight has zero weight on f2, so a
                # single point near f1 = 0 can remain non-dominated on ZDT1 despite g > 1.
                if !(alg.parameters isa Metaheuristics.MOEAD_DE)
                    @test maximum(sorted_errs) < 0.05
                end
                f1s = [e.objective[1] for e in front]
                @test maximum(f1s) - minimum(f1s) > 0.5
            end
        end
    end

    @testset "Constrained MOO h_tol and infeasible fallback" begin
        # Equality constraint satisfied within h_tol
        eq_moo(x, p) = ([x[1], 1 - x[1] + x[2]], [0.0], [x[2]])
        prob_eq = OptimizationProblem(
            MultiObjectiveOptimizationFunction(eq_moo), [0.5, 0.0];
            lb = [0.0, -0.5], ub = [1.0, 0.5]
        )
        Random.seed!(7)
        h_tol = 1.0e-2
        alg_eq = NSGA2(options = Metaheuristics.Options(h_tol = h_tol, iterations = 200))
        sol_eq = solve(prob_eq, alg_eq)
        front_eq = pareto_solutions(sol_eq)
        @test !isempty(front_eq)
        @test all(e -> e.objective ≈ eq_moo(e.u, nothing)[1], front_eq)
        @test all(e -> abs(e.u[2]) <= h_tol || any(ind -> abs(Metaheuristics.hval(ind)[1]) <= h_tol, sol_eq.original.population) == false, front_eq)

        # All-infeasible fallback: x[1] + 1 <= 0 cannot be satisfied on [0, 1]^2
        infeas_moo(x, p) = ([x[1], 1 - x[1] + x[2]], [x[1] + 1.0], [0.0])
        prob_infeas = OptimizationProblem(
            MultiObjectiveOptimizationFunction(infeas_moo), [0.5, 0.5];
            lb = zeros(2), ub = ones(2)
        )
        Random.seed!(7)
        sol_infeas = solve(prob_infeas, NSGA2(options = Metaheuristics.Options(iterations = 30)))
        front_infeas = pareto_solutions(sol_infeas)
        @test !isempty(front_infeas)
        @test all(e -> e.objective ≈ infeas_moo(e.u, nothing)[1], front_infeas)
        min_pop_vio = minimum(
            sum(max(0.0, gi) for gi in Metaheuristics.gval(ind))
                for ind in sol_infeas.original.population
        )
        @test all(e -> isapprox(e.u[1] + 1.0, min_pop_vio; atol = 1.0e-12), front_infeas)

        weighted_moo(x, p) = ([x[1], 1 - x[1]], [5x[1], 5x[1]], [6(1 - x[1])])
        prob_weighted = OptimizationProblem(
            MultiObjectiveOptimizationFunction(weighted_moo), [0.5];
            lb = [0.0], ub = [1.0]
        )
        sol_weighted = solve(
            prob_weighted,
            NSGA2(options = Metaheuristics.Options(seed = 1, iterations = 1))
        )
        front_weighted = pareto_solutions(sol_weighted)
        population_x = [
            Metaheuristics.get_position(ind)[1] for ind in sol_weighted.original.population
        ]
        normalized_violation(x) = 6 - x
        raw_violation(x) = 6 + 4x
        min_normalized = minimum(normalized_violation, population_x)
        min_raw = minimum(raw_violation, population_x)
        @test min_normalized < min_raw
        @test all(
            e -> isapprox(
                normalized_violation(e.u[1]), min_normalized; atol = 1.0e-12
            ),
            front_weighted
        )

        alg_snapshot = NSGA2(
            options = Metaheuristics.Options(h_tol = 0.0, iterations = 1, seed = 1)
        )
        sol_snapshot = solve(prob_eq, alg_snapshot)
        front_snapshot = pareto_solutions(sol_snapshot)
        @test length(front_snapshot) == 1
        alg_snapshot.options.h_tol = 0.1
        @test pareto_solutions(sol_snapshot) == front_snapshot
        sol_relaxed = solve(prob_eq, alg_snapshot)
        front_relaxed = pareto_solutions(sol_relaxed)
        @test length(front_relaxed) > length(front_snapshot)
        @test pareto_solutions(sol_snapshot) == front_snapshot

        sol_reuse = solve(prob_eq, alg_snapshot)
        front_reuse = pareto_solutions(sol_reuse)
        sol_reused = solve(prob_eq, sol_reuse.alg; h_tol = 0.0)
        @test pareto_solutions(sol_reuse) == front_reuse
        @test length(pareto_solutions(sol_reused)) == 1
        sol_reuse.alg.options.h_tol = 0.5
        @test pareto_solutions(sol_reuse) == front_reuse
    end

    @testset "Infinite inequality values follow the backend ordering" begin
        log_moo(x, p) = ([x[1], x[1]], [log(x[1])], [0.0])
        prob_log = OptimizationProblem(
            MultiObjectiveOptimizationFunction(log_moo), [0.0]; lb = [0.0], ub = [1.0]
        )
        sol_log = solve(
            prob_log,
            NSGA2(options = Metaheuristics.Options(seed = 1, iterations = 1));
            use_initial = true
        )
        @test sol_log.u == [0.0]
        @test [0.0] in [e.u for e in pareto_solutions(sol_log)]

        conditional_moo(x, p) = ([x[1], 1 - x[1]], [x[1] >= 0.5 ? -Inf : 1.0], [0.0])
        prob_cond = OptimizationProblem(
            MultiObjectiveOptimizationFunction(conditional_moo), [0.5];
            lb = [0.0], ub = [1.0]
        )
        sol_cond = solve(
            prob_cond,
            NSGA2(options = Metaheuristics.Options(seed = 1, iterations = 1))
        )
        pop_x = [Metaheuristics.get_position(ind)[1] for ind in sol_cond.original.population]
        @test any(>=(0.5), pop_x) && any(<(0.5), pop_x)
        front_cond = pareto_solutions(sol_cond)
        @test sol_cond.u[1] >= 0.5
        @test all(e -> e.u[1] >= 0.5, front_cond)
    end

    @testset "MOO solution keeps the solved algorithm" begin
        biobj_alg(x, p) = ([sum(abs2, x), sum(abs2, x .- 1)], [0.0], [0.0])
        prob_alg = OptimizationProblem(
            MultiObjectiveOptimizationFunction(biobj_alg), fill(0.5, 2);
            lb = zeros(2), ub = ones(2)
        )
        alg_keep = NSGA2(options = Metaheuristics.Options(seed = 1, iterations = 5))
        sol_keep = solve(prob_alg, alg_keep)
        @test sol_keep.alg === alg_keep
        @test sol_keep.alg.status === sol_keep.original
        result = Metaheuristics.get_result(sol_keep.alg)
        @test !isempty(result.population)
        @test Metaheuristics.termination_status_message(sol_keep.alg) ==
            Metaheuristics.termination_status_message(sol_keep.original)
    end

    @testset "Custom RNG" begin
        biobj_rng(x, p) = ([sum(abs2, x), sum(abs2, x .- 1)], [0.0], [0.0])
        prob_rng = OptimizationProblem(
            MultiObjectiveOptimizationFunction(biobj_rng), fill(0.5, 2);
            lb = zeros(2), ub = ones(2)
        )
        alg_rng = NSGA2(
            options = Metaheuristics.Options(
                rng = ProviderRNG(Random, Random.Xoshiro(1)), iterations = 5
            )
        )
        sol_rng = solve(prob_rng, alg_rng)
        @test all(isfinite, sol_rng.u)
        @test !isempty(pareto_solutions(sol_rng))
    end

    @testset "reused optimizer starts inside the new bounds" begin
        biobj(x, p) = ([sum(abs2, x), sum(abs2, x .- 1)], [0.0], [0.0])
        mof = MultiObjectiveOptimizationFunction(biobj)
        prob_a = OptimizationProblem(mof, fill(0.5, 3); lb = zeros(3), ub = ones(3))
        prob_b = OptimizationProblem(
            mof, fill(2.5, 3); lb = fill(2.0, 3), ub = fill(3.0, 3)
        )
        Random.seed!(1)
        alg = NSGA2()
        sol = solve(prob_a, alg; maxiters = 5, use_initial = true)
        @test !isempty(sol.u)
        sol = solve(prob_b, alg; maxiters = 5, use_initial = true)
        @test all(2.0 .<= sol.u .<= 3.0)

        alg = NSGA2()
        solve(prob_a, alg; maxiters = 5)
        sol = solve(prob_b, alg; maxiters = 5)
        @test all(2.0 .<= sol.u .<= 3.0)

        alg = CCMO(NSGA2(N = 20, p_m = 0.001))
        solve(prob_a, alg; maxiters = 5)
        sol = solve(prob_b, alg; maxiters = 5)
        @test all(2.0 .<= sol.u .<= 3.0)
    end

    @testset "Nonlinear constraints" begin
        rb(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
        p = [1.0, 100.0]
        # The unconstrained minimizer [1, 1] is outside the disk, so the constrained minimizer
        # is on its boundary.
        r = sqrt(0.5)
        f_ref = minimum(rb(r .* [cos(φ), sin(φ)], p) for φ in range(0, 2π, length = 100_000))
        disk(res, x, p) = (res .= [x[1]^2 + x[2]^2])
        optf = OptimizationFunction(rb; cons = disk)
        prob = OptimizationProblem(
            optf, zeros(2), p; lb = [-1.0, -1.0], ub = [1.0, 1.0],
            lcons = [-Inf], ucons = [0.5]
        )
        @testset "Upper bound with $(nameof(typeof(alg).parameters[1]))" for alg in (
                DE(), PSO(), SHADE(), εDE(),
            )
            Random.seed!(1)
            sol = solve(prob, alg)
            @test sol.u[1]^2 + sol.u[2]^2 <= 0.5
            @test sol.objective <= f_ref + 1.0e-2
        end
        # ECA terminates before reaching the minimizer of this problem also when called
        # through Metaheuristics.optimize directly, so only feasibility is tested.
        Random.seed!(1)
        sol = solve(prob, ECA())
        @test sol.u[1]^2 + sol.u[2]^2 <= 0.5

        # A lower bound excluding the unconstrained minimizer and an upper bound in a
        # second constraint
        Random.seed!(1)
        cons2(res, x, p) = (res .= [x[1]^2 + x[2]^2, x[1]])
        prob = OptimizationProblem(
            OptimizationFunction(rb; cons = cons2), zeros(2), p;
            lb = [-2.0, -2.0], ub = [2.0, 2.0], lcons = [2.5, -Inf], ucons = [Inf, 1.0]
        )
        sol = solve(prob, DE())
        @test sol.u[1]^2 + sol.u[2]^2 >= 2.5
        @test sol.u[1] <= 1.0

        # Equality constraint, satisfied to within the tolerance `h_tol`
        Random.seed!(1)
        line(res, x, p) = (res .= [x[1] + x[2]])
        prob = OptimizationProblem(
            OptimizationFunction(rb; cons = line), zeros(2), p;
            lb = [-2.0, -2.0], ub = [2.0, 2.0], lcons = [1.0], ucons = [1.0]
        )
        sol = solve(prob, DE(options = Metaheuristics.Options(h_tol = 1.0e-4)))
        @test abs(sol.u[1] + sol.u[2] - 1) <= 1.0e-4 + 1.0e-12
        # The minimizer of rb on the line x[2] = 1 - x[1]
        φ = range(-2, 2, length = 400_001)
        @test sol.objective <= minimum(x -> rb([x, 1 - x], p), φ) + 1.0e-2

        # Algorithms without constraint handling reject constrained problems
        prob = OptimizationProblem(
            optf, zeros(2), p; lb = [-1.0, -1.0], ub = [1.0, 1.0],
            lcons = [-Inf], ucons = [0.5]
        )
        @test_throws OptimizationBase.IncompatibleOptimizerError solve(prob, ABC())

        # Constraints of the problem are appended to those returned by a multi-objective
        # function
        Random.seed!(1)
        biobj(x, p) = ([sum(abs2, x), sum(abs2, x .- 2)], [0.0], [0.0])
        mof = MultiObjectiveOptimizationFunction(biobj; cons = (res, x, p) -> (res .= [x[1]]))
        prob = OptimizationProblem(
            mof, zeros(2), nothing; lb = [-1.0, -1.0], ub = [3.0, 3.0],
            lcons = [-Inf], ucons = [0.5]
        )
        sol = solve(prob, NSGA2())
        @test all(<=(0.5), Metaheuristics.positions(sol.original)[:, 1])
    end

    # Default callback must be a stable const so init with/without kwargs share a cache type.
    @testset "DEFAULT_CALLBACK type stability across kwargs" begin
        rb(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
        optf = OptimizationFunction(rb)
        prob = OptimizationProblem(
            optf, zeros(2), [1.0, 100.0], lb = [-1.0, -1.0], ub = [1.0, 1.0]
        )
        @test typeof(OptimizationBase.init(prob, Metaheuristics.ECA())) ==
            typeof(OptimizationBase.init(prob, Metaheuristics.ECA(); maxiters = 100))
    end
end

if isdefined(OptimizationBase.SciMLBase, :alg_spec) && isdefined(OptimizationBase.SciMLBase, :OptimizationAlgSpec)
    @testset "alg_spec" begin
        specs = OptimizationBase.SciMLBase.alg_spec(Metaheuristics.Algorithm)
        @test specs isa Tuple && length(specs) == 2
        eca = Metaheuristics.ECA()
        de = Metaheuristics.DE()
        pso = Metaheuristics.PSO()
        @test OptimizationBase.SciMLBase.alg_spec(eca).id === :metaheuristics_eca
        @test OptimizationBase.SciMLBase.alg_spec(typeof(eca)).id === :metaheuristics_eca
        @test OptimizationBase.SciMLBase.alg_spec(de).id === :metaheuristics_de
        @test OptimizationBase.SciMLBase.alg_spec(typeof(de)).id === :metaheuristics_de
        @test OptimizationBase.SciMLBase.alg_spec(pso) === nothing
        @test OptimizationBase.SciMLBase.alg_spec(typeof(pso)) === nothing
        for s in specs
            @test s.constructor() isa Metaheuristics.Algorithm
        end
    end
end
