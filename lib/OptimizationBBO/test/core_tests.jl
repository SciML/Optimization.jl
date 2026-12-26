using OptimizationBBO, OptimizationBase, BlackBoxOptim
using SciMLBase: MultiObjectiveOptimizationFunction
using Test
using Random

@testset "OptimizationBBO.jl" begin
    @testset "Issue #976 MaxSense regression" begin
        Random.seed!(1234)
        J(x, p) = x[1]
        F = OptimizationFunction(J)
        prob = OptimizationBase.OptimizationProblem(
            F, [0.0], nothing; lb = [-10.0], ub = [10.0], sense = OptimizationBase.MaxSense
        )
        sol = solve(prob, BBO_adaptive_de_rand_1_bin_radiuslimited(); maxiters = 200)
        @test sol.objective > 5.0
    end

    rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
    x0 = zeros(2)
    _p = [1.0, 100.0]
    l1 = rosenbrock(x0, _p)

    optprob = OptimizationFunction(rosenbrock)
    prob = OptimizationBase.OptimizationProblem(
        optprob, x0, _p, lb = [-1.0, -1.0],
        ub = [0.8, 0.8]
    )
    sol = solve(prob, BBO_adaptive_de_rand_1_bin_radiuslimited())
    @test 10 * sol.objective < l1

    @test (@allocated solve(prob, BBO_adaptive_de_rand_1_bin_radiuslimited())) < 1.0e7

    @testset "BBO_random_search with u0 on bounded problem" begin
        Random.seed!(1234)
        prob_rs = OptimizationBase.OptimizationProblem(
            optprob, x0, _p; lb = [-1.0, -1.0], ub = [0.8, 0.8]
        )
        sol_rs = solve(prob_rs, BBO_random_search(); maxiters = 500)
        @test sol_rs.retcode isa OptimizationBase.SciMLBase.ReturnCode.T
        @test all(isfinite, sol_rs.u)
        @test isfinite(sol_rs.objective)
        @test all(prob_rs.lb .<= sol_rs.u .<= prob_rs.ub)
    end

    @testset "Sense handling (single-objective)" begin
        Random.seed!(1234)
        obj(x, p) = x[1]
        x0_sense = [0.0]
        lb_sense = [-10.0]
        ub_sense = [10.0]

        optf_sense = OptimizationFunction(obj)

        prob_min = OptimizationBase.OptimizationProblem(
            optf_sense, x0_sense, nothing; lb = lb_sense, ub = ub_sense,
            sense = OptimizationBase.MinSense
        )
        sol_min = solve(prob_min, BBO_adaptive_de_rand_1_bin_radiuslimited(); maxiters = 200)
        @test sol_min.objective < -5.0

        prob_max = OptimizationBase.OptimizationProblem(
            optf_sense, x0_sense, nothing; lb = lb_sense, ub = ub_sense,
            sense = OptimizationBase.MaxSense
        )
        sol_max = solve(prob_max, BBO_adaptive_de_rand_1_bin_radiuslimited(); maxiters = 200)
        @test sol_max.objective > 5.0
    end

    prob = OptimizationBase.OptimizationProblem(
        optprob, nothing, _p, lb = [-1.0, -1.0],
        ub = [0.8, 0.8]
    )
    sol = solve(prob, BBO_adaptive_de_rand_1_bin_radiuslimited())
    @test 10 * sol.objective < l1

    sol = solve(
        prob, BBO_adaptive_de_rand_1_bin_radiuslimited(),
        callback = (args...) -> false
    )
    @test 10 * sol.objective < l1

    fitness_progress_history = []
    fitness_progress_history_orig = []
    loss_history = []
    function cb(state, fitness)
        push!(fitness_progress_history, state.objective)
        push!(fitness_progress_history_orig, BlackBoxOptim.best_fitness(state.original))
        push!(loss_history, fitness)
        return false
    end
    sol = solve(prob, BBO_adaptive_de_rand_1_bin_radiuslimited(), callback = cb)
    # println(fitness_progress_history)
    @test !isempty(fitness_progress_history)
    fp1 = fitness_progress_history[1]
    fp2 = fitness_progress_history_orig[1]
    @test fp2 == fp1 == loss_history[1]

    @test_logs begin
        (Base.LogLevel(-1), "loss: 0.0")
        min_level = Base.LogLevel(-1)
        solve(prob, BBO_adaptive_de_rand_1_bin_radiuslimited(), progress = true)
    end

    @test_logs begin
        (Base.LogLevel(-1), "loss: 0.0")
        min_level = Base.LogLevel(-1)
        solve(
            prob, BBO_adaptive_de_rand_1_bin_radiuslimited(),
            progress = true,
            maxtime = 5
        )
    end

    # Define the initial guess and bounds
    u0 = [0.25, 0.25]
    lb = [0.0, 0.0]
    ub = [2.0, 2.0]

    # Define the optimizer
    opt = OptimizationBBO.BBO_borg_moea()

    @testset "Multi-Objective Optimization Tests" begin

        # Test 1: Sphere and Rastrigin Functions
        @testset "Sphere and Rastrigin Functions" begin
            function multi_obj_func_1(x, p)
                f1 = sum(x .^ 2)  # Sphere function
                f2 = sum(x .^ 2 .- 10 .* cos.(2π .* x) .+ 10)  # Rastrigin function
                return (f1, f2)
            end

            mof_1 = MultiObjectiveOptimizationFunction(multi_obj_func_1)
            prob_1 = OptimizationBase.OptimizationProblem(mof_1, u0; lb, ub)
            Random.seed!(1234)
            sol_1 = solve(
                prob_1, opt, NumDimensions = 2,
                FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true)
            )

            @test sol_1 ≠ nothing
            println("Solution for Sphere and Rastrigin: ", sol_1)
            @test sol_1.objective[1] ≈ 6.9905986e-18 atol = 1.0e-3
            @test sol_1.objective[2] ≈ 1.7763568e-15 atol = 1.0e-3
        end

        @testset "Sphere and Rastrigin Functions with callback" begin
            function multi_obj_func_1(x, p)
                f1 = sum(x .^ 2)  # Sphere function
                f2 = sum(x .^ 2 .- 10 .* cos.(2π .* x) .+ 10)  # Rastrigin function
                return (f1, f2)
            end

            fitness_progress_history = []
            fitness_progress_history_orig = []
            function cb(state, fitness)
                push!(fitness_progress_history, state.objective)
                push!(
                    fitness_progress_history_orig,
                    BlackBoxOptim.best_fitness(state.original)
                )
                return false
            end

            mof_1 = MultiObjectiveOptimizationFunction(multi_obj_func_1)
            prob_1 = OptimizationBase.OptimizationProblem(mof_1, u0; lb, ub)
            Random.seed!(1234)
            sol_1 = solve(
                prob_1, opt, NumDimensions = 2,
                FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true),
                callback = cb
            )

            fp1 = fitness_progress_history[1]
            fp2 = fitness_progress_history_orig[1]
            @test fp2.orig == fp1
            @test length(fp1) == 2

            @test sol_1 ≠ nothing
            println("Solution for Sphere and Rastrigin: ", sol_1)
            @test sol_1.objective[1] ≈ 6.9905986e-18 atol = 1.0e-3
            @test sol_1.objective[2] ≈ 1.7763568e-15 atol = 1.0e-3
        end

        # Test 2: Rosenbrock and Ackley Functions
        @testset "Rosenbrock and Ackley Functions" begin
            function multi_obj_func_2(x, p)
                f1 = (1.0 - x[1])^2 + 100.0 * (x[2] - x[1]^2)^2  # Rosenbrock function
                f2 = -20.0 * exp(-0.2 * sqrt(0.5 * (x[1]^2 + x[2]^2))) -
                    exp(0.5 * (cos(2π * x[1]) + cos(2π * x[2]))) + exp(1) + 20.0  # Ackley function
                return (f1, f2)
            end

            mof_2 = MultiObjectiveOptimizationFunction(multi_obj_func_2)
            prob_2 = OptimizationBase.OptimizationProblem(mof_2, u0; lb, ub)
            Random.seed!(1234)
            sol_2 = solve(
                prob_2, opt, NumDimensions = 2,
                FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true)
            )

            @test sol_2 ≠ nothing
            println("Solution for Rosenbrock and Ackley: ", sol_2)
            @test sol_2.objective[1] ≈ 0.97438 atol = 1.0e-3
            @test sol_2.objective[2] ≈ 0.04088 atol = 1.0e-3
        end

        # Test 3: ZDT1 Function
        @testset "ZDT1 Function" begin
            function multi_obj_func_3(x, p)
                f1 = x[1]
                g = 1 + 9 * sum(x[2:end]) / (length(x) - 1)
                f2 = g * (1 - sqrt(f1 / g))
                return (f1, f2)
            end

            mof_3 = MultiObjectiveOptimizationFunction(multi_obj_func_3)
            prob_3 = OptimizationBase.OptimizationProblem(mof_3, u0; lb, ub)
            Random.seed!(1234)
            sol_3 = solve(
                prob_3, opt, NumDimensions = 2,
                FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true)
            )

            @test sol_3 ≠ nothing
            println("Solution for ZDT1: ", sol_3)
            @test sol_3.objective == multi_obj_func_3(sol_3.u, nothing)
            @test sol_3.objective[2] ≈ 1 - sqrt(sol_3.objective[1]) atol = 1.0e-3
        end

        function test_dominates(a, b, minimizing::Bool)
            strictly_better = false
            for (ai, bi) in zip(a, b)
                if minimizing
                    ai > bi && return false
                    ai < bi && (strictly_better = true)
                else
                    ai < bi && return false
                    ai > bi && (strictly_better = true)
                end
            end
            return strictly_better
        end

        function test_all_nondominated(front, minimizing::Bool)
            for i in eachindex(front), j in eachindex(front)
                i == j && continue
                test_dominates(front[j].objective, front[i].objective, minimizing) &&
                    return false
            end
            return true
        end

        @testset "pareto_solutions fallback and clash check" begin
            @test pareto_solutions === OptimizationBase.pareto_solutions
            @test isdefined(BlackBoxOptim, :pareto_frontier)

            Random.seed!(1234)
            prob_so = OptimizationBase.OptimizationProblem(
                optprob, x0, _p; lb = [-1.0, -1.0], ub = [0.8, 0.8]
            )
            sol_so = solve(prob_so, BBO_adaptive_de_rand_1_bin_radiuslimited())
            @test 10 * sol_so.objective < l1
            @test pareto_solutions(sol_so) == [(; u = sol_so.u, objective = sol_so.objective)]
        end

        @testset "Independent callback payload re-evaluation" begin
            Random.seed!(1234)
            scalar_cb_records = Tuple{Vector{Float64}, Float64, Float64}[]
            prob_so = OptimizationBase.OptimizationProblem(
                optprob, x0, _p; lb = [-1.0, -1.0], ub = [0.8, 0.8]
            )
            sol_so = solve(
                prob_so, BBO_adaptive_de_rand_1_bin_radiuslimited();
                maxiters = 200,
                callback = (state, fitness) -> begin
                    push!(scalar_cb_records, (copy(state.u), state.objective, fitness))
                    return false
                end
            )
            @test !isempty(scalar_cb_records)
            for (u_cb, obj_cb, fit_cb) in scalar_cb_records
                @test obj_cb == fit_cb
                @test obj_cb == rosenbrock(u_cb, _p)
            end

            zdt1_cb = (x, p) -> begin
                f1 = x[1]
                g = 1 + 9 * sum(x[2:end]) / (length(x) - 1)
                return (f1, g * (1 - sqrt(f1 / g)))
            end
            moo_cb_records = Tuple{Vector{Float64}, NTuple{2, Float64}, NTuple{2, Float64}}[]
            prob_moo = OptimizationBase.OptimizationProblem(
                MultiObjectiveOptimizationFunction(zdt1_cb), [0.25, 0.25];
                lb = zeros(2), ub = ones(2)
            )
            Random.seed!(1234)
            solve(
                prob_moo, opt;
                NumDimensions = 2,
                MaxSteps = 500,
                FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true),
                callback = (state, fitness) -> begin
                    push!(moo_cb_records, (copy(state.u), state.objective, fitness))
                    return false
                end
            )
            @test !isempty(moo_cb_records)
            for (u_cb, obj_cb, fit_cb) in moo_cb_records
                @test obj_cb == fit_cb
                @test obj_cb == zdt1_cb(u_cb, nothing)
            end
        end

        @testset "init/reinit!/solve! interleaving with and without callbacks" begin
            param_moo(x, p) = (x[1] + p[1], 1 - sqrt(x[1]) + p[2] * x[2])
            p1 = [0.0, 1.0]
            p2 = [1.0, 2.0]
            mof_param = MultiObjectiveOptimizationFunction(param_moo)
            prob_param = OptimizationBase.OptimizationProblem(
                mof_param, [0.25, 0.25], p1; lb = zeros(2), ub = ones(2)
            )

            # Without explicit callback (DEFAULT_CALLBACK)
            Random.seed!(1234)
            cache = init(
                prob_param, opt;
                NumDimensions = 2,
                MaxSteps = 500,
                FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true)
            )
            sol1 = solve!(cache)
            front1 = pareto_solutions(sol1)
            @test !isempty(front1)
            @test all(e -> e.objective == param_moo(e.u, p1), front1)
            @test all(e -> all(zeros(2) .<= e.u .<= ones(2)), front1)
            @test test_all_nondominated(front1, true)

            OptimizationBase.SciMLBase.reinit!(cache; p = p2, u0 = [0.5, 0.5])
            sol2 = solve!(cache)
            front2 = pareto_solutions(sol2)
            @test !isempty(front2)
            @test all(e -> e.objective == param_moo(e.u, p2), front2)
            @test all(e -> all(zeros(2) .<= e.u .<= ones(2)), front2)
            @test test_all_nondominated(front2, true)
            @test sol2.objective[1] >= 1.0
            @test sol1.objective[1] < 1.0

            # With explicit callback
            cb_records = Tuple{Vector{Float64}, Vector{Float64}, NTuple{2, Float64}}[]
            cb_reinit = (state, fitness) -> begin
                push!(cb_records, (copy(state.p), copy(state.u), state.objective))
                @test state.objective == fitness
                return false
            end
            Random.seed!(1234)
            cache_cb = init(
                prob_param, opt;
                NumDimensions = 2,
                MaxSteps = 500,
                FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true),
                callback = cb_reinit
            )
            sol1_cb = solve!(cache_cb)
            n1 = length(cb_records)
            @test n1 > 0
            @test all(r -> r[1] == p1 && r[3] == param_moo(r[2], p1), cb_records)
            @test all(e -> e.objective == param_moo(e.u, p1), pareto_solutions(sol1_cb))

            OptimizationBase.SciMLBase.reinit!(cache_cb; p = p2, u0 = [0.5, 0.5])
            sol2_cb = solve!(cache_cb)
            @test length(cb_records) > n1
            @test all(
                r -> r[1] == p2 && r[3] == param_moo(r[2], p2),
                cb_records[(n1 + 1):end]
            )
            @test all(e -> e.objective == param_moo(e.u, p2), pareto_solutions(sol2_cb))
        end

        @testset "Caller-supplied maximizing FitnessScheme preserved" begin
            max_moo(x, p) = (x[1], 1.0 - x[1]^2 - x[2])
            mof_max = MultiObjectiveOptimizationFunction(max_moo)
            prob_max = OptimizationBase.OptimizationProblem(
                mof_max, [0.25, 0.25]; lb = zeros(2), ub = ones(2)
            )
            scheme = ParetoFitnessScheme{2}(is_minimizing = false)
            Random.seed!(1234)
            sol_max = solve(
                prob_max, opt;
                NumDimensions = 2,
                MaxSteps = 3000,
                FitnessScheme = scheme
            )
            @test !BlackBoxOptim.is_minimizing(BlackBoxOptim.fitness_scheme(sol_max.original))
            front_max = pareto_solutions(sol_max)
            @test length(front_max) >= 5
            @test all(e -> all(zeros(2) .<= e.u .<= ones(2)), front_max)
            @test all(e -> all(isfinite, e.objective), front_max)
            @test all(e -> e.objective == max_moo(e.u, nothing), front_max)
            @test test_all_nondominated(front_max, false)
            max_err = maximum(
                abs(e.objective[2] - (1.0 - e.objective[1]^2)) for e in front_max
            )
            @test max_err < 0.05
            f1s = [e.objective[1] for e in front_max]
            @test maximum(f1s) - minimum(f1s) > 0.5
        end

        @testset "Seeded bounded ZDT1 Pareto front accuracy and immutability" begin
            function zdt1(x, p)
                f1 = x[1]
                g = 1 + 9 * sum(x[2:end]) / (length(x) - 1)
                f2 = g * (1 - sqrt(f1 / g))
                return (f1, f2)
            end
            zdt_lb = zeros(2)
            zdt_ub = ones(2)
            prob_zdt = OptimizationBase.OptimizationProblem(
                MultiObjectiveOptimizationFunction(zdt1), [0.25, 0.25];
                lb = zdt_lb, ub = zdt_ub
            )
            Random.seed!(1234)
            sol_zdt = solve(
                prob_zdt, opt;
                NumDimensions = 2,
                MaxSteps = 5000,
                FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true)
            )
            @test sol_zdt.u == BlackBoxOptim.best_candidate(sol_zdt.original)
            @test sol_zdt.objective == BlackBoxOptim.best_fitness(sol_zdt.original)

            front = pareto_solutions(sol_zdt)
            @test length(front) >= 5
            @test all(
                e -> all(zdt_lb .<= e.u .<= zdt_ub) && all(isfinite, e.objective),
                front
            )
            @test all(e -> e.objective == zdt1(e.u, nothing), front)
            @test test_all_nondominated(front, true)
            @test maximum(
                abs(e.objective[2] - (1 - sqrt(e.objective[1]))) for e in front
            ) < 0.05
            f1s = [e.objective[1] for e in front]
            @test maximum(f1s) - minimum(f1s) > 0.5

            # Mutating returned decision vector does not mutate sol.original archive
            orig_first = front[1].u[1]
            front[1].u[1] += 10.0
            @test pareto_solutions(sol_zdt)[1].u[1] == orig_first
        end
    end
end

if isdefined(OptimizationBase.SciMLBase, :alg_spec) && isdefined(OptimizationBase.SciMLBase, :OptimizationAlgSpec)
    @testset "alg_spec" begin
        s = OptimizationBase.SciMLBase.alg_spec(BBO_adaptive_de_rand_1_bin)
        @test s isa OptimizationBase.SciMLBase.OptimizationAlgSpec
        @test s.id === :bbo_adaptive_de_rand_1_bin
        @test s.families == (:evolutionary,)
        @test s.stochastic === true
        @test OptimizationBase.SciMLBase.alg_spec(BBO_adaptive_de_rand_1_bin()) == s

        s_gss = OptimizationBase.SciMLBase.alg_spec(BBO_generating_set_search)
        @test s_gss.families == (:direct_search,)
        @test s_gss.stochastic === true
        @test OptimizationBase.SciMLBase.alg_spec(BBO_random_search).families == (:random_search,)
        @test OptimizationBase.SciMLBase.alg_spec(BBO_probabilistic_descent).families == (:direct_search,)
        @test OptimizationBase.SciMLBase.alg_spec(BBO_simultaneous_perturbation_stochastic_approximation).families ==
            (:stochastic_approximation,)
    end
end
