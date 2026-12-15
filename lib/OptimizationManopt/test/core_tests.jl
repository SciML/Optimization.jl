using OptimizationManopt
using OptimizationBase
using Manifolds
using ForwardDiff, Zygote, Enzyme, FiniteDiff, ReverseDiff
using DifferentiationInterface: SecondOrder
using Manopt, ManifoldDiff, RipQP, QuadraticModels
using Test
using SciMLBase
using LinearAlgebra

rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2

function rosenbrock_grad!(storage, x, p)
    storage[1] = -2.0 * (p[1] - x[1]) - 4.0 * p[2] * (x[2] - x[1]^2) * x[1]
    storage[2] = 2.0 * p[2] * (x[2] - x[1]^2)
    return
end

R2 = Euclidean(2)
@testset "OptimizationManopt.jl" begin
    @testset "Error on no or mismatching manifolds" begin
        x0 = zeros(2)
        p = [1.0, 100.0]

        stepsize = Manopt.ArmijoLinesearch(R2)
        opt = OptimizationManopt.GradientDescentOptimizer()

        optprob_forwarddiff = OptimizationFunction(rosenbrock, OptimizationBase.AutoForwardDiff())
        prob_forwarddiff = OptimizationProblem(optprob_forwarddiff, x0, p)
        @test_throws ArgumentError("Manifold not specified in the problem for e.g. `OptimizationProblem(f, x, p; manifold = SymmetricPositiveDefinite(5))`.") OptimizationBase.solve(
            prob_forwarddiff, opt
        )
    end

    @testset "Gradient descent" begin
        x0 = zeros(2)
        p = [1.0, 100.0]

        stepsize = Manopt.ArmijoLinesearch(R2)
        opt = OptimizationManopt.GradientDescentOptimizer()

        optprob_forwarddiff = OptimizationFunction(rosenbrock, OptimizationBase.AutoEnzyme())
        prob_forwarddiff = OptimizationProblem(
            optprob_forwarddiff, x0, p; manifold = R2, stepsize
        )
        sol = OptimizationBase.solve(prob_forwarddiff, opt)
        @test sol.objective < 0.2

        optprob_grad = OptimizationFunction(rosenbrock; grad = rosenbrock_grad!)
        prob_grad = OptimizationProblem(optprob_grad, x0, p; manifold = R2, stepsize)
        sol = OptimizationBase.solve(prob_grad, opt)
        @test sol.objective < 0.2
    end

    @testset "Gradient descent maxiters without abstol still reports Success" begin
        # Regression test: passing only `maxiters` (no `abstol`) used to fully replace
        # Manopt's own default `stopping_criterion`, leaving `StopAfterIteration` as the
        # *only* criterion. Since that criterion never `indicates_convergence`, the run
        # was structurally guaranteed to report `ReturnCode.MaxIters`, even once it had
        # actually converged. `maxiters` here is set well above what's needed so the run
        # converges before hitting the cap.
        x0 = zeros(2)
        p = [1.0, 100.0]

        stepsize = Manopt.ArmijoLinesearch(R2)
        opt = OptimizationManopt.GradientDescentOptimizer()

        optprob = OptimizationFunction(rosenbrock, OptimizationBase.AutoForwardDiff())
        prob = OptimizationProblem(
            optprob, x0, p; manifold = R2, stepsize, maxiters = 25_000
        )
        sol = OptimizationBase.solve(prob, opt)
        @test sol.objective < 1.0e-10
        @test SciMLBase.successful_retcode(sol)
    end

    @testset "User-supplied stopping_criterion is combined, not clobbered" begin
        # Regression test: a Manopt `stopping_criterion` passed through `solve` used to be
        # silently overwritten whenever `maxiters`/`maxtime`/`abstol` was also given.
        x0 = zeros(2)
        p = [1.0, 100.0]

        stepsize = Manopt.ArmijoLinesearch(R2)
        opt = OptimizationManopt.GradientDescentOptimizer()

        optprob = OptimizationFunction(rosenbrock, OptimizationBase.AutoForwardDiff())
        prob = OptimizationProblem(
            optprob, x0, p; manifold = R2, stepsize, maxiters = 25_000
        )
        user_sc = Manopt.StopWhenGradientNormLess(1.0e-3)
        sol = OptimizationBase.solve(prob, opt; stopping_criterion = user_sc)
        sc = Manopt.get_stopping_criterion(sol.original)
        @test any(c -> c === user_sc, sc.criteria)
        # The user's criterion also suppresses the (tighter) 1e-8 default fallback.
        @test !any(c -> c isa Manopt.StopWhenGradientNormLess && c !== user_sc, sc.criteria)
        @test SciMLBase.successful_retcode(sol)
    end

    @testset "Nelder-Mead" begin
        x0 = zeros(2)
        p = [1.0, 100.0]

        opt = OptimizationManopt.NelderMeadOptimizer()

        optprob = OptimizationFunction(rosenbrock)
        prob = OptimizationProblem(optprob, x0, p; manifold = R2)

        sol = OptimizationBase.solve(prob, opt)
        @test sol.objective < 0.7
    end

    @testset "Conjugate gradient descent" begin
        x0 = zeros(2)
        p = [1.0, 100.0]

        stepsize = Manopt.ArmijoLinesearch(R2)
        opt = OptimizationManopt.ConjugateGradientDescentOptimizer()

        optprob = OptimizationFunction(rosenbrock, OptimizationBase.AutoForwardDiff())
        prob = OptimizationProblem(optprob, x0, p; manifold = R2)

        sol = OptimizationBase.solve(prob, opt; stepsize)
        @test sol.objective < 0.5
    end

    @testset "Quasi Newton" begin
        x0 = zeros(2)
        p = [1.0, 100.0]

        opt = OptimizationManopt.QuasiNewtonOptimizer()
        function callback(state, l)
            println(state.u)
            println(l)
            return false
        end
        optprob = OptimizationFunction(rosenbrock, OptimizationBase.AutoForwardDiff())
        prob = OptimizationProblem(optprob, x0, p; manifold = R2)

        sol = OptimizationBase.solve(prob, opt; callback, maxiters = 30)
        # With `maxiters` given, Manopt's default `StopWhenGradientNormLess(1e-6)` stays
        # active, so the run stops (converged) slightly earlier than the old
        # `StopAfterIteration`-only criterion, which ran the budget down to < 1e-14.
        @test sol.objective < 1.0e-12
        @test SciMLBase.successful_retcode(sol)
    end

    @testset "Particle swarm" begin
        x0 = zeros(2)
        p = [1.0, 100.0]

        opt = OptimizationManopt.ParticleSwarmOptimizer()

        optprob = OptimizationFunction(rosenbrock)
        prob = OptimizationProblem(optprob, x0, p; manifold = R2)

        sol = OptimizationBase.solve(prob, opt)
        @test sol.objective < 0.1

        # Manopt's own PSO convergence test (`StopWhenSwarmVelocityLess`) never
        # `indicates_convergence`, so no fallback criterion is injected for PSO and a
        # `maxiters`-bounded run keeps reporting `MaxIters` instead of stopping early on
        # some unrelated criterion and reporting `Failure`/spurious `Success`.
        sol = OptimizationBase.solve(prob, opt; maxiters = 100)
        @test sol.retcode == SciMLBase.ReturnCode.MaxIters
    end

    @testset "CMA-ES" begin
        x0 = zeros(2)
        p = [1.0, 100.0]

        opt = OptimizationManopt.CMAESOptimizer()

        optprob = OptimizationFunction(rosenbrock)
        prob = OptimizationProblem(optprob, x0, p; manifold = R2)

        sol = OptimizationBase.solve(prob, opt)
        @test sol.objective < 0.1
    end

    @testset "ConvexBundle" begin
        x0 = zeros(2)
        p = [1.0, 100.0]

        opt = OptimizationManopt.ConvexBundleOptimizer()

        optprob = OptimizationFunction(rosenbrock, AutoForwardDiff())
        prob = OptimizationProblem(optprob, x0, p; manifold = R2)

        sol = OptimizationBase.solve(
            prob, opt, sub_problem = Manopt.convex_bundle_method_subsolver
        )
        @test sol.objective < 0.1
    end

    # @testset "TruncatedConjugateGradientDescent" begin
    #     x0 = zeros(2)
    #     p = [1.0, 100.0]

    #     opt = OptimizationManopt.TruncatedConjugateGradientDescentOptimizer()

    #     optprob = OptimizationFunction(rosenbrock, AutoForwardDiff())
    #     prob = OptimizationProblem(optprob, x0, p; manifold = R2)

    #     sol = OptimizationBase.solve(prob, opt)
    #     @test_broken sol.objective < 0.1
    # end

    @testset "AdaptiveRegularizationCubic" begin
        x0 = zeros(2)
        p = [1.0, 100.0]

        opt = OptimizationManopt.AdaptiveRegularizationCubicOptimizer()

        optprob = OptimizationFunction(rosenbrock, SecondOrder(AutoForwardDiff(), AutoForwardDiff()))
        prob = OptimizationProblem(optprob, x0, p; manifold = R2)

        sol = OptimizationBase.solve(prob, opt)
        @test sol.objective < 0.1
        @test SciMLBase.successful_retcode(sol)
        # stopped by the default gradient tolerance
        grad = similar(sol.u)
        rosenbrock_grad!(grad, sol.u, p)
        @test norm(grad) <= 1.0e-9
        # Manopt's default criterion, without `StopWhenAllLanczosVectorsUsed`
        sc = Manopt.get_stopping_criterion(sol.original)
        @test length(sc.criteria) == 2
        @test any(c -> c isa Manopt.StopAfterIteration, sc.criteria)
        @test any(c -> c isa Manopt.StopWhenGradientNormLess, sc.criteria)

        # A user `stopping_criterion` replaces it
        user_sc = Manopt.StopAfterIteration(2)
        sol = OptimizationBase.solve(prob, opt; stopping_criterion = user_sc)
        sc = Manopt.get_stopping_criterion(sol.original)
        @test any(c -> c === user_sc, sc.criteria)
        @test !any(c -> c isa Manopt.StopWhenGradientNormLess, sc.criteria)
        @test sol.retcode == SciMLBase.ReturnCode.MaxIters

        # `maxiters` keeps the convergence test and has no Lanczos criterion either
        sol = OptimizationBase.solve(prob, opt; maxiters = 100)
        sc = Manopt.get_stopping_criterion(sol.original)
        @test !any(c -> c isa Manopt.StopWhenAllLanczosVectorsUsed, sc.criteria)
        @test SciMLBase.successful_retcode(sol)
    end

    @testset "TrustRegions" begin
        x0 = zeros(2)
        p = [1.0, 100.0]

        opt = OptimizationManopt.TrustRegionsOptimizer()

        optprob = OptimizationFunction(rosenbrock, SecondOrder(AutoForwardDiff(), AutoForwardDiff()))
        prob = OptimizationProblem(optprob, x0, p; manifold = R2)

        sol = OptimizationBase.solve(prob, opt)
        @test sol.objective < 0.1
        @test SciMLBase.successful_retcode(sol)
    end

    # Second-order solvers on a manifold with matrix-valued points.
    @testset "Hessian on matrix manifolds" begin
        A = [
            4.0 1.0 0.0 0.0 0.0
            1.0 3.0 1.0 0.0 0.0
            0.0 1.0 2.0 1.0 0.0
            0.0 0.0 1.0 1.0 1.0
            0.0 0.0 0.0 1.0 5.0
        ]
        St = Stiefel(5, 2)
        # sum of the two smallest eigenvalues of A is the minimum of tr(X'AX) on St
        target = sum(eigvals(Symmetric(A))[1:2])
        brockett(X, p) = tr(X' * p * X)
        egrad!(G, X, p) = (G .= 2 * p * X)
        ehess!(H, X, p) = (H .= kron(I(2), 2 * p))
        X0 = Matrix(qr([1.0 0.0; 0.0 1.0; 1.0 1.0; 0.0 1.0; 1.0 0.0]).Q)[:, 1:2]

        for opt in (
                OptimizationManopt.TrustRegionsOptimizer(),
                OptimizationManopt.AdaptiveRegularizationCubicOptimizer(),
            )
            @testset "$(nameof(typeof(opt)))" begin
                # Euclidean Hessian-vector product from AD
                optf = OptimizationFunction(
                    brockett, SecondOrder(AutoForwardDiff(), AutoForwardDiff())
                )
                sol = OptimizationBase.solve(
                    OptimizationProblem(optf, X0, A; manifold = St), opt
                )
                @test SciMLBase.successful_retcode(sol)
                @test sol.objective ≈ target atol = 1.0e-6
                @test is_point(St, sol.u; error = :none)

                # User-supplied dense Euclidean Hessian, no `hv`
                optf = OptimizationFunction(brockett; grad = egrad!, hess = ehess!)
                sol = OptimizationBase.solve(
                    OptimizationProblem(optf, X0, A; manifold = St), opt
                )
                @test SciMLBase.successful_retcode(sol)
                @test sol.objective ≈ target atol = 1.0e-6

                # Gradient only: Manopt falls back to its approximate Hessian
                optf = OptimizationFunction(brockett; grad = egrad!)
                sol = OptimizationBase.solve(
                    OptimizationProblem(optf, X0, A; manifold = St), opt
                )
                @test SciMLBase.successful_retcode(sol)
                @test sol.objective ≈ target atol = 1.0e-6
            end
        end

        # The converted Hessian agrees with `riemannian_Hessian` fed the exact Euclidean
        # gradient and Hessian-vector product, and is a tangent vector.
        optf = OptimizationFunction(brockett, SecondOrder(AutoForwardDiff(), AutoForwardDiff()))
        cache = OptimizationBase.init(
            OptimizationProblem(optf, X0, A; manifold = St),
            OptimizationManopt.TrustRegionsOptimizer()
        )
        hessF = OptimizationManopt.build_hessF(cache.f, X0, cache.sense)
        Xt = project(St, X0, [1.0 0.0; 0.0 -1.0; 0.5 0.5; 0.0 0.0; -1.0 1.0])
        Y = hessF(St, X0, Xt)
        Yref = ManifoldDiff.riemannian_Hessian(St, X0, 2 * A * X0, 2 * A * Xt, Xt)
        @test Y ≈ Yref
        @test is_vector(St, X0, Y; error = :none)
        Y2 = zero(X0)
        hessF(St, Y2, X0, Xt)
        @test Y2 ≈ Yref

        # No second-order information at all yields `nothing`, not a closure that throws
        optf_g = OptimizationFunction(brockett; grad = egrad!)
        cache_g = OptimizationBase.init(
            OptimizationProblem(optf_g, X0, A; manifold = St),
            OptimizationManopt.TrustRegionsOptimizer()
        )
        @test OptimizationManopt.build_hessF(cache_g.f, X0, cache_g.sense) === nothing

        # A dense Hessian that depends on the point is reassembled when the point moves or
        # is changed in place, and only then
        quartic(X, p) = sum(X .^ 4)
        quartic_grad!(G, X, p) = (G .= 4 .* X .^ 3; nothing)
        hess_calls = Ref(0)
        function quartic_hess!(H, X, p)
            hess_calls[] += 1
            H .= Diagonal(vec(12 .* X .^ 2))
            return nothing
        end
        cache_q = OptimizationBase.init(
            OptimizationProblem(
                OptimizationFunction(quartic; grad = quartic_grad!, hess = quartic_hess!),
                X0, nothing; manifold = St
            ),
            OptimizationManopt.TrustRegionsOptimizer()
        )
        hess_calls[] = 0
        hessF_q = OptimizationManopt.build_hessF(cache_q.f, X0, cache_q.sense)
        quartic_ref(X, V) = ManifoldDiff.riemannian_Hessian(
            St, X, 4 .* X .^ 3, 12 .* X .^ 2 .* V, V
        )
        V0 = project(St, X0, [1.0 0.0; 0.0 -1.0; 0.5 0.5; 0.0 0.0; -1.0 1.0])
        @test hessF_q(St, X0, V0) ≈ quartic_ref(X0, V0)
        @test hessF_q(St, X0, 2V0) ≈ quartic_ref(X0, 2V0)
        @test hess_calls[] == 1
        X1 = retract(St, X0, 0.3V0)
        V1 = project(St, X1, V0)
        @test hessF_q(St, X1, V1) ≈ quartic_ref(X1, V1)
        @test hess_calls[] == 2
        Xm = copy(X1)
        @test hessF_q(St, Xm, V1) ≈ quartic_ref(X1, V1)
        @test hess_calls[] == 2
        copyto!(Xm, X0)
        @test hessF_q(St, Xm, V0) ≈ quartic_ref(X0, V0)
        @test hess_calls[] == 3
    end

    # Only the second-order solvers build a Hessian; from a dense `hess` it is n × n.
    @testset "Hessian only for second-order solvers" begin
        sq(x, p) = sum(abs2, x)
        sq_grad!(G, x, p) = (G .= 2 .* x; nothing)
        sq_hess!(H, x, p) = (H .= 2I(length(x)); nothing)
        optf = OptimizationFunction(sq; grad = sq_grad!, hess = sq_hess!)
        opt = OptimizationManopt.GradientDescentOptimizer()
        # A start point that is already the minimizer, given as integers, returned on master;
        # it must not fail in building the Hessian buffers that gradient descent never uses.
        sol = OptimizationBase.solve(
            OptimizationProblem(optf, [0], nothing; manifold = Euclidean(1)), opt
        )
        @test sol.u == [0]
        n = 1000
        prob = OptimizationProblem(optf, ones(n), nothing; manifold = Euclidean(n))
        OptimizationBase.solve(prob, opt; maxiters = 2)
        @test (@allocated OptimizationBase.solve(prob, opt; maxiters = 2)) < 8 * n^2 ÷ 2
    end

    # Manopt minimizes the negated objective, so its derivatives are negated too.
    @testset "MaxSense" begin
        negsq(x, p) = -(x[1] - 2)^2
        negsq_grad!(G, x, p) = (G[1] = -2 * (x[1] - 2); nothing)
        negsq_hess!(H, x, p) = (H[1, 1] = -2.0; nothing)
        @testset "$(nameof(typeof(opt))), hess = $(hess !== nothing)" for opt in (
                    OptimizationManopt.GradientDescentOptimizer(),
                    OptimizationManopt.TrustRegionsOptimizer(),
                    OptimizationManopt.AdaptiveRegularizationCubicOptimizer(),
                ), hess in (negsq_hess!, nothing)
            optf = hess === nothing ? OptimizationFunction(negsq; grad = negsq_grad!) :
                OptimizationFunction(negsq; grad = negsq_grad!, hess)
            prob = OptimizationProblem(
                optf, [0.0], nothing; manifold = Euclidean(1), sense = OptimizationBase.MaxSense
            )
            sol = OptimizationBase.solve(prob, opt)
            @test SciMLBase.successful_retcode(sol)
            @test sol.u ≈ [2.0] atol = 1.0e-6
            @test sol.objective ≈ 0 atol = 1.0e-10
        end
    end

    # On a curved manifold the Riemannian Hessian has a term in the gradient, so both
    # Euclidean derivatives must change sign; user overrides are negated as well.
    @testset "MaxSense on the sphere" begin
        A = [2.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 4.0]
        λmax = maximum(eigvals(Symmetric(A)))
        rayleigh(x, p) = dot(x, A * x)
        rayleigh_grad!(G, x, p) = (G .= 2 .* A * x; nothing)
        rayleigh_hess!(H, x, p) = (H .= 2 .* A; nothing)
        S2 = Sphere(2)
        x0 = normalize([1.0, 1.0, 1.0])
        V = project(S2, x0, [1.0, -0.5, 0.2])
        optf = OptimizationFunction(rayleigh; grad = rayleigh_grad!, hess = rayleigh_hess!)
        prob = OptimizationProblem(
            optf, x0, nothing; manifold = S2, sense = OptimizationBase.MaxSense
        )
        cache = OptimizationBase.init(prob, OptimizationManopt.TrustRegionsOptimizer())
        gradF = OptimizationManopt.build_gradF(cache.f, cache.sense)
        @test gradF(S2, x0) ≈ ManifoldDiff.riemannian_gradient(S2, x0, -2A * x0)
        hessF = OptimizationManopt.build_hessF(cache.f, x0, cache.sense)
        @test hessF(S2, x0, V) ≈ ManifoldDiff.riemannian_Hessian(S2, x0, -2A * x0, -2A * V, V)
        @testset "$(nameof(typeof(opt)))" for opt in (
                OptimizationManopt.GradientDescentOptimizer(),
                OptimizationManopt.TrustRegionsOptimizer(),
                OptimizationManopt.AdaptiveRegularizationCubicOptimizer(),
            )
            sol = OptimizationBase.solve(prob, opt)
            @test SciMLBase.successful_retcode(sol)
            @test sol.objective ≈ λmax atol = 1.0e-6
        end
        # user-supplied Riemannian derivatives of the objective
        rgrad(M, x) = ManifoldDiff.riemannian_gradient(M, x, 2A * x)
        rhess(M, x, X) = ManifoldDiff.riemannian_Hessian(M, x, 2A * x, 2A * X, X)
        optf_ad = OptimizationFunction(rayleigh, AutoForwardDiff())
        prob_ad = OptimizationProblem(
            optf_ad, x0, nothing; manifold = S2, sense = OptimizationBase.MaxSense
        )
        sol = OptimizationBase.solve(
            prob_ad, OptimizationManopt.GradientDescentOptimizer(); riemannian_grad = rgrad
        )
        @test sol.objective ≈ λmax atol = 1.0e-6
        sol = OptimizationBase.solve(
            prob_ad, OptimizationManopt.TrustRegionsOptimizer();
            riemannian_grad = rgrad, riemannian_hess = rhess
        )
        @test SciMLBase.successful_retcode(sol)
        @test sol.objective ≈ λmax atol = 1.0e-6
    end

    # `riemannian_grad` and `riemannian_hess` are used and not passed on to Manopt, which
    # rejects unknown keywords in its strict keyword mode.
    @testset "Riemannian derivative overrides" begin
        rgrad_calls = Ref(0)
        rhess_calls = Ref(0)
        rgrad(M, x) = (rgrad_calls[] += 1; 2 .* (x .- 1))
        rhess(M, x, X) = (rhess_calls[] += 1; 2 .* X)
        optf = OptimizationFunction((x, p) -> sum(abs2, x .- 1), AutoForwardDiff())
        M = Euclidean(2)
        prob = OptimizationProblem(optf, [0.0, 0.0], nothing; manifold = M)
        opt = OptimizationManopt.TrustRegionsOptimizer()
        cache = OptimizationBase.init(
            prob, opt; riemannian_grad = rgrad, riemannian_hess = rhess
        )
        kw = OptimizationManopt.__map_optimizer_args!(cache, opt, M; cache.solver_args...)
        @test !haskey(kw, :riemannian_grad)
        @test !haskey(kw, :riemannian_hess)
        sol = OptimizationBase.solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [1.0, 1.0]
        @test rgrad_calls[] > 0
        @test rhess_calls[] > 0
    end

    @testset "Custom constraints" begin
        cons(res, x, p) = (res .= [x[1]^2 + x[2]^2, x[1] * x[2]])

        x0 = zeros(2)
        p = [1.0, 100.0]
        opt = OptimizationManopt.GradientDescentOptimizer()

        optprob_cons = OptimizationFunction(rosenbrock; grad = rosenbrock_grad!, cons)
        prob_cons = OptimizationProblem(optprob_cons, x0, p)
        #TODO: What is this?
        @test_throws OptimizationBase.IncompatibleOptimizerError OptimizationBase.solve(prob_cons, opt)
    end
end
