using OptimizationBase, OptimizationPETSc
using OptimizationBase: ReturnCode
using SciMLBase: SciMLBase
using PETSc: PETSc, LibPETSc
using SparseArrays: sparse, spdiagm, spzeros
using OptimizationBase.LinearAlgebra: Symmetric
using ForwardDiff
using Test

const PL = PETSc.getlib(; PetscScalar = Float64, PetscInt = Int64)
# The backend reuses an initialized library. -malloc_debug makes PETSc count its
# allocations, which the leak test compares, and check for heap corruption.
PETSc.initialize(PL; options = ["-malloc_debug"])

rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2

rosenbrock_problem(; kwargs...) = OptimizationProblem(
    OptimizationFunction(rosenbrock, AutoForwardDiff()), [-1.2, 1.0], [1.0, 100.0]; kwargs...
)

# A membrane fixed at both ends, pulled down by the load p[1] onto the obstacle x >= -0.5.
# The Hessian is tridiagonal with condition number ~ n^2.
function obstacle(x, p)
    n = length(x)
    h = 1 / (n + 1)
    s = (x[1]^2 + x[n]^2) / (2h)
    for i in 1:(n - 1)
        s += (x[i + 1] - x[i])^2 / (2h)
    end
    for i in 1:n
        s += h * p[1] * x[i]
    end
    return s
end

obstacle_problem(n) = OptimizationProblem(
    OptimizationFunction(obstacle, AutoSparse(AutoForwardDiff())), zeros(n), [10.0];
    lb = fill(-0.5, n), ub = fill(Inf, n)
)

# First-order optimality for lb <= x: zero gradient where free, nonnegative at the bound
function kkt_residual(prob, u)
    g = ForwardDiff.gradient(x -> prob.f.f(x, prob.p), u)
    return maximum(eachindex(u)) do i
        u[i] > prob.lb[i] + 1.0e-8 ? abs(g[i]) : max(-g[i], 0.0)
    end
end

@testset "traits" begin
    @test SciMLBase.requireshessian(TAOBNTR())
    @test SciMLBase.requireshessian(TAOTRON())
    @test TAOTRON().type == "tron"
    @test SciMLBase.requireshessian(PETScTao("tron"))
    @test !SciMLBase.requireshessian(TAOBQNLS())
    @test !SciMLBase.requireshessian(PETScTao("blmvm"))
    @test SciMLBase.requiresgradient(TAOBQNLS())
    @test SciMLBase.allowsbounds(TAOBNLS())
    @test SciMLBase.allowsbounds(PETScTao("tron"))
    @test !SciMLBase.allowsbounds(PETScTao("nls"))
    @test SciMLBase.allowscallback(TAOBNLS())
    @test !SciMLBase.allowsconstraints(TAOBNLS())
    @test TAOBNTR(; tao_bnk_pc_type = "jacobi").options == (; tao_bnk_pc_type = "jacobi")
    # The traits follow the constructor's type, so options cannot change it
    @test_throws ArgumentError TAOBNTR(; tao_type = "nls")
    @test_throws ArgumentError TAOBNTR(; TAO_TYPE = "nls")
    # owlqn minimizes f plus an L1 term, gpcg a quadratic model; unknown names are refused too
    @test_throws ArgumentError PETScTao("owlqn")
    @test_throws ArgumentError PETScTao("gpcg")
    @test_throws ArgumentError PETScTao("nm")  # leaks its gradient Vec in PETSc 3.25
    @test_throws ArgumentError PETScTao("ntl")  # MatSolve on a NULL matrix after a failed line search
    @test_throws ArgumentError PETScTao("bntr", (; tao_type = "nls"))
    @test_throws ArgumentError PETScTao("nosuchtype")

    cons = OptimizationFunction(
        rosenbrock, AutoForwardDiff(); cons = (res, x, p) -> (res .= x[1] + x[2])
    )
    prob = OptimizationProblem(cons, [0.0, 0.0], [1.0, 100.0]; lcons = [0.0], ucons = [1.0])
    @test_throws IncompatibleOptimizerError solve(prob, TAOBNTR())
    prob = OptimizationProblem(
        OptimizationFunction(rosenbrock, AutoForwardDiff()), Float32[0, 0], Float32[1, 100]
    )
    @test_throws ArgumentError solve(prob, TAOBNTR())
    # A Newton type without a Hessian
    nohess = OptimizationFunction((x, p) -> sum(abs2, x); grad = (g, x, p) -> (g .= 2 .* x))
    @test_throws ArgumentError solve(OptimizationProblem(nohess, [1.0]), TAOBNTR())
    @test SciMLBase.successful_retcode(solve(OptimizationProblem(nohess, [1.0]), TAOBQNLS()))
    # The derivatives are evaluated in place
    oop = OptimizationFunction{false}((x, p) -> (x[1] - p)^2 / 2, AutoForwardDiff())
    @test_throws ArgumentError solve(OptimizationProblem(oop, [0.0], 1.0), TAOBQNLS())
end

@testset "Rosenbrock, $(alg.type)" for alg in (
        TAOBNTR(), TAOBNLS(), PETScTao("bntl"), PETScTao("tron"), TAOBQNLS(),
        PETScTao("bqnktr"), PETScTao("bqnktl"), PETScTao("blmvm"), PETScTao("bncg"),
        PETScTao("nls"), PETScTao("ntr"), PETScTao("lmvm"), PETScTao("cg"),
    )
    sol = solve(rosenbrock_problem(), alg)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ [1.0, 1.0] atol = 1.0e-6
    @test sol.objective ≈ 0 atol = 1.0e-10
    @test sol.objective == rosenbrock(sol.u, [1.0, 100.0])
    @test sol.stats.fevals > 0 && sol.stats.gevals > 0
    @test (sol.stats.hevals > 0) == SciMLBase.requireshessian(alg)

    # The bound ub = 0.8 is active at the solution [0.8, 0.64]
    bounded = rosenbrock_problem(; lb = [-2.0, -2.0], ub = [0.8, 0.8])
    if SciMLBase.allowsbounds(alg)
        sol = solve(bounded, alg)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [0.8, 0.64] atol = 1.0e-6
    else
        # Unconstrained Tao types would ignore the bounds
        @test_throws IncompatibleOptimizerError solve(bounded, alg)
    end
end

@testset "maximization" begin
    # A nonzero maximum, so a sign error in the reported objective shows
    negrosen = OptimizationFunction((x, p) -> 5 - rosenbrock(x, p), AutoForwardDiff())
    prob = OptimizationProblem(negrosen, [-1.2, 1.0], [1.0, 100.0]; sense = MaxSense)
    for alg in (TAOBNTR(), TAOBQNLS())
        sol = solve(prob, alg)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [1.0, 1.0] atol = 1.0e-6
        @test sol.objective ≈ 5
    end

    # Callbacks see the user's objective, not the negated one Tao minimizes
    objectives, losses = Float64[], Float64[]
    cb = (s, l) -> (push!(objectives, s.objective); push!(losses, l); false)
    sol = solve(prob, TAOBQNLS(); callback = cb)
    @test objectives == losses
    @test first(losses) ≈ 5 - rosenbrock([-1.2, 1.0], [1.0, 100.0])
    @test last(losses) ≈ sol.objective ≈ 5
end

@testset "sparse obstacle problem, $(alg.type)" for alg in (
        TAOBNTR(), TAOBNLS(), PETScTao("tron"),
    )
    prob = obstacle_problem(1000)
    # Default settings: neither maxiters nor a preconditioner is given
    sol = solve(prob, alg)
    @test SciMLBase.successful_retcode(sol)
    @test all(prob.lb .<= sol.u)
    @test kkt_residual(prob, sol.u) < 1.0e-5
    # Contact in the middle, free near the fixed ends
    @test sol.u[500] ≈ -0.5 atol = 1.0e-8
    @test sol.u[1] > -0.5 + 1.0e-3
    @test sol.stats.hevals > 0
end

@testset "BNK preconditions with the exact Hessian" begin
    prob = obstacle_problem(1000)
    icc = solve(prob, TAOBNTR())
    lmvm = solve(prob, TAOBNTR(; tao_bnk_pc_type = "lmvm"); maxiters = 100)
    @test icc.stats.iterations < 100
    @test lmvm.retcode == ReturnCode.MaxIters
    @test icc.u ≈ solve(prob, TAOBNLS()).u atol = 1.0e-6
end

@testset "Hessian patterns" begin
    # f = x1^2 + x1 x2 has no (2, 2) Hessian entry; minimum on the box at (-0.5, 1)
    f = OptimizationFunction((x, p) -> x[1]^2 + x[1] * x[2], AutoSparse(AutoForwardDiff()))
    prob = OptimizationProblem(f, [0.5, 0.5]; lb = [-1.0, 0.0], ub = [1.0, 1.0])
    sol = solve(prob, TAOBNTR())
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ [-0.5, 1.0] atol = 1.0e-6

    # A user Hessian that fills only the lower triangle of its prototype
    n = 50
    A = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(4.0, n), 1 => fill(-1.0, n - 1))
    b = collect(1.0:n)
    L = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(4.0, n))
    quad = OptimizationFunction(
        (x, p) -> x' * A * x / 2 - b' * x;
        grad = (g, x, p) -> (g .= A * x .- b),
        hess = (H, x, p) -> (H .= L),
        hess_prototype = L,
    )
    for alg in (TAOBNTR(), TAOBNLS(), PETScTao("nls"))
        sol = solve(OptimizationProblem(quad, zeros(n)), alg)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ A \ b rtol = 1.0e-6
    end

    # A Hessian that rewrites the buffer's pattern (here: drops the off-diagonals)
    D = spdiagm(0 => fill(2.0, n))
    diagquad = OptimizationFunction(
        (x, p) -> sum(abs2, x .- b);
        grad = (g, x, p) -> (g .= 2 .* (x .- b)),
        hess = (H, x, p) -> (H .= D),
        hess_prototype = A,
    )
    sol = solve(OptimizationProblem(diagquad, zeros(n)), TAOBNTR())
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ b rtol = 1.0e-8

    # Only a fused objective-and-gradient, no separate gradient
    fused = OptimizationFunction(
        (x, p) -> (x[1] - p)^2 / 2;
        fg = (g, x, p) -> (g[1] = x[1] - p; (x[1] - p)^2 / 2),
        hess = (H, x, p) -> (H[1, 1] = 1.0),
    )
    sol = solve(OptimizationProblem(fused, [0.0], 1.0), TAOBNTR())
    @test sol.u ≈ [1.0] atol = 1.0e-8

    # A wrapped prototype would get a buffer of another type than `hess` writes into
    wrapped = OptimizationFunction(
        quad.f; grad = quad.grad, hess = (H, x, p) -> (H .= L), hess_prototype = Symmetric(L, :L),
    )
    @test_throws ArgumentError solve(OptimizationProblem(wrapped, zeros(n)), TAOBNTR())
end

@testset "bounds" begin
    f = OptimizationFunction((x, p) -> sum(abs2, x .- 1), AutoForwardDiff())
    # Bounds given as sparse vectors
    sol = solve(OptimizationProblem(f, [0.5, 0.5]; lb = spzeros(2), ub = [0.5, 2.0]), TAOBNTR())
    @test sol.u ≈ [0.5, 1.0] atol = 1.0e-8
    @test_throws ArgumentError solve(
        OptimizationProblem(f, [0.0, 0.0]; lb = [1.0, 0.0], ub = [-1.0, 1.0]), TAOBQNLS()
    )
end

@testset "common arguments" begin
    sol = solve(rosenbrock_problem(), TAOBNLS(); maxiters = 2)
    @test sol.retcode == ReturnCode.MaxIters
    @test sol.stats.iterations == 2

    sol = solve(rosenbrock_problem(), TAOBNTR(); abstol = 1.0e-2)
    @test sol.original == LibPETSc.TAO_CONVERGED_GATOL
    @test sol.stats.iterations < solve(rosenbrock_problem(), TAOBNTR()).stats.iterations

    sol = solve(rosenbrock_problem(), TAOBQNLS(); maxtime = 0.0)
    @test sol.retcode == ReturnCode.MaxTime
    @test sol.stats.iterations == 0
end

@testset "callback" begin
    seen = Int[]
    cb = (state, l) -> (push!(seen, state.iter); state.iter >= 2)
    sol = solve(rosenbrock_problem(), TAOBNTR(); callback = cb)
    @test sol.retcode == ReturnCode.Terminated
    @test issorted(seen) && seen[1] == 0 && seen[end] == 2
    @test sol.stats.iterations == 2

    # bntr's trust-region initialization can accept a better point as a second iteration 0;
    # the callback sees it and can stop there
    quad1 = OptimizationFunction(
        (x, p) -> (x[1] - 1)^2 / 2; grad = (g, x, p) -> (g[1] = x[1] - 1),
        hess = (H, x, p) -> (H[1, 1] = 1.0),
    )
    points = Float64[]
    cb = (state, l) -> (push!(points, only(state.u)); l < 0.01)
    sol = solve(OptimizationProblem(quad1, [0.0]), TAOBNTR(; tao_trust0 = 1.0); callback = cb)
    @test points == [0.0, 1.0]
    @test sol.retcode == ReturnCode.Terminated

    objectives = Float64[]
    iterates = Vector{Float64}[]
    cb = (state, l) -> (push!(objectives, l); push!(iterates, state.u); false)
    sol = solve(rosenbrock_problem(), TAOBQNLS(); callback = cb)
    @test SciMLBase.successful_retcode(sol)
    @test objectives[1] ≈ rosenbrock([-1.2, 1.0], [1.0, 100.0])
    @test iterates[end] ≈ sol.u
    @test length(unique(iterates)) == length(iterates)  # each is its own copy

    @test_throws ErrorException solve(rosenbrock_problem(), TAOBNTR(); callback = (s, l) -> 1)

    # A callback may release what the objective needs and stop: the objective is not
    # evaluated again after the solve
    closed = Ref(false)
    closing = OptimizationFunction(
        (x, p) -> closed[] ? error("closed") : sum(abs2, x); grad = (g, x, p) -> (g .= 2 .* x)
    )
    sol = solve(OptimizationProblem(closing, [1.0]), TAOBQNLS(); callback = (s, l) -> (closed[] = true))
    @test sol.retcode == ReturnCode.Terminated
    @test sol.objective == 1.0

    # Cancelling PETSc's monitors through options leaves callback and maxtime working
    for cancel in (:tao_monitor_cancel, :tao_cancelmonitors)
        alg = TAOBNTR(; (cancel => nothing,)...)
        sol = solve(rosenbrock_problem(), alg; callback = (s, l) -> s.iter >= 2)
        @test sol.retcode == ReturnCode.Terminated
        @test solve(rosenbrock_problem(), alg; maxtime = 0.0).retcode == ReturnCode.MaxTime
    end
end

@testset "options" begin
    # Options reach Tao and override the defaults set from the common arguments
    sol = solve(rosenbrock_problem(), TAOBNTR(; tao_max_it = 3))
    @test sol.retcode == ReturnCode.MaxIters
    @test sol.stats.iterations == 3
    sol = solve(rosenbrock_problem(), TAOBNTR(; tao_max_it = 3); maxiters = 100)
    @test sol.stats.iterations == 3
    # ... and stay with their solve
    sol = solve(rosenbrock_problem(), TAOBNTR())
    @test SciMLBase.successful_retcode(sol)
    @test sol.stats.iterations > 3

    # BNCG steps move x after the last monitor call; the objective is still the one at sol.u
    sq = OptimizationFunction((x, p) -> sum(abs2, x .- 1), AutoForwardDiff())
    sol = solve(OptimizationProblem(sq, [3.0, -7.0]), TAOBNLS(; tao_bnk_max_cg_its = 50))
    @test SciMLBase.successful_retcode(sol)
    @test sol.objective == sum(abs2, sol.u .- 1)
end

@testset "errors" begin
    calls = Ref(0)
    bad(x, p) = (calls[] += 1) > 1 ? error("boom") : sum(abs2, x .- 1)
    prob = OptimizationProblem(OptimizationFunction(bad, AutoForwardDiff()), [-1.0, 1.0])
    @test_throws ErrorException("boom") solve(prob, TAOBQNLS())
    @test_throws LibPETSc.PetscError solve(rosenbrock_problem(), TAOBNTR(; tao_bnk_pc_type = "bogus"))
    # Tao still works after a failed solve
    @test SciMLBase.successful_retcode(solve(rosenbrock_problem(), TAOBQNLS()))

    # PETSc prints a traceback for its own errors, but not for a Julia exception it unwinds
    function stderr_of(f)
        return mktemp() do path, io
            redirect_stderr(io) do
                try
                    f()
                catch
                end
                Libc.flush_cstdio()
            end
            flush(io)
            read(path, String)
        end
    end
    thrown = stderr_of(() -> solve(rosenbrock_problem(), TAOBNTR(); callback = (s, l) -> error("cb")))
    @test !occursin("PETSC ERROR", thrown)
    petsc = stderr_of(() -> solve(rosenbrock_problem(), TAOBQNLS(; tao_ls_type = "bogus")))
    @test occursin("PETSC ERROR", petsc)
end

@testset "init and reinit!" begin
    cache = init(rosenbrock_problem(), TAOBNTR())
    sol = solve!(cache)
    @test sol.u ≈ [1.0, 1.0] atol = 1.0e-6
    SciMLBase.reinit!(cache; u0 = [2.0, 2.0])
    sol = solve!(cache)
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ [1.0, 1.0] atol = 1.0e-6
end

@testset "reinit! with new parameters" begin
    f = OptimizationFunction((x, p) -> sum(abs2, x .- p), AutoForwardDiff())
    for alg in (TAOBNTR(), TAOBQNLS())
        cache = init(OptimizationProblem(f, zeros(2), [1.0, 2.0]), alg)
        @test solve!(cache).u ≈ [1.0, 2.0] atol = 1.0e-6
        # The gradient and Hessian must see the new p, not only the objective
        SciMLBase.reinit!(cache; p = [3.0, -1.0])
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [3.0, -1.0] atol = 1.0e-6
    end
end

@testset "overlapping solves run one at a time" begin
    # A callback that yields lets another task start a solve; each must keep its options
    prob = OptimizationProblem(
        OptimizationFunction((x, p) -> sum(abs2, x); grad = (g, x, p) -> (g .= 2 .* x)), [1.0]
    )
    inner = Ref{Task}()
    events = Symbol[]
    function outer_cb(state, l)
        push!(events, :outer)
        inner[] = @async solve(
            prob, TAOBQNLS(; tao_max_it = 22); callback = (s, l) -> (push!(events, :inner); true)
        )
        yield()
        push!(events, :outer_done)
        return true
    end
    sol = solve(prob, TAOBQNLS(; tao_max_it = 11); callback = outer_cb)
    @test sol.retcode == ReturnCode.Terminated
    @test fetch(inner[]).retcode == ReturnCode.Terminated
    @test events == [:outer, :outer_done, :inner]
end

@testset "no leaks across solves" begin
    prob = obstacle_problem(200)
    function solves()
        solve(prob, TAOBNTR())
        solve(prob, TAOBQNLS(; tao_gatol = 1.0e-6); maxiters = 5)
        solve(rosenbrock_problem(), TAOBNLS(); callback = (s, l) -> true)
        try
            solve(prob, TAOBNTR(); callback = (s, l) -> s.iter >= 2 ? error("cb") : false)
        catch
        end
        return nothing
    end
    solves()
    GC.gc()
    before = LibPETSc.PetscMallocGetCurrentUsage(PL)
    @test before > 0  # -malloc_debug is counting
    # With the GC off, PETSc.jl's finalizers cannot free a PETSc object an explicit destroy
    # missed (the options database is calloc'd, so this count does not see it)
    GC.enable(false)
    try
        for _ in 1:5
            solves()
        end
        @test LibPETSc.PetscMallocGetCurrentUsage(PL) == before
    finally
        GC.enable(true)
    end
end
