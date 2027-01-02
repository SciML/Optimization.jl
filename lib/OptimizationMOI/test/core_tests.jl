using OptimizationMOI, OptimizationBase, Ipopt, NLopt, Zygote, ModelingToolkitBase, ReverseDiff
using AmplNLWriter, Ipopt_jll, Juniper, HiGHS, MathOptInterface
using SafeTestsets, Test, SparseArrays

import MathOptInterface

include("integer_power_tests.jl")
include("split_hessian_tests.jl")

function _test_sparse_derivatives_hs071(backend, optimizer)
    function objective(x, ::Any)
        return x[1] * x[4] * (x[1] + x[2] + x[3]) + x[3]
    end
    function constraints(res, x, ::Any)
        return res .= [
            x[1] * x[2] * x[3] * x[4],
            x[1]^2 + x[2]^2 + x[3]^2 + x[4]^2,
        ]
    end
    prob = OptimizationProblem(
        OptimizationFunction(objective, backend; cons = constraints),
        [1.0, 5.0, 5.0, 1.0];
        sense = OptimizationBase.MinSense,
        lb = [1.0, 1.0, 1.0, 1.0],
        ub = [5.0, 5.0, 5.0, 5.0],
        lcons = [25.0, 40.0],
        ucons = [Inf, 40.0]
    )
    sol = solve(prob, optimizer)
    @test isapprox(sol.objective, 17.014017145179164; rtol = 1.0e-1)
    x = [1.0, 4.742999641809297, 3.8211499817883077, 1.3794082897556983]
    @test isapprox(sol.u, x; rtol = 1.0e-1)
    @test prod(sol.u) >= 25.0 - 1.0e-6
    @test isapprox(sum(sol.u .^ 2), 40.0; rtol = 1.0e-1)
    return
end

@testset "Evaluator" begin
    rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
    x0 = zeros(2)
    _p = [1.0, 100.0]
    cons_circ = (res, x, p) -> res .= [x[1]^2 + x[2]^2]
    optprob = OptimizationFunction(
        rosenbrock, AutoZygote();
        cons = cons_circ
    )
    prob = OptimizationProblem(optprob, x0, _p, ucons = [Inf], lcons = [0.0])
    evaluator = init(prob, Ipopt.Optimizer()).evaluator

    x = prob.u0
    # vector-constraint jacobian product
    @test (evaluator.f.cons_j !== nothing) || (evaluator.f.cons_jvp !== nothing)
    y = zeros(1)
    w = ones(2)
    @test MathOptInterface.eval_constraint_jacobian_product(evaluator, y, x, w) === nothing

    # constraint jacobian-vector product
    @test (evaluator.f.cons_j !== nothing) || (evaluator.f.cons_vjp !== nothing)
    y = zeros(2)
    w = ones(1)
    @test MathOptInterface.eval_constraint_jacobian_transpose_product(
        evaluator, y, x, w
    ) === nothing
end

@testset "NLP" begin
    rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
    x0 = zeros(2)
    _p = [1.0, 100.0]
    l1 = rosenbrock(x0, _p)

    optprob = OptimizationFunction((x, p) -> -rosenbrock(x, p), AutoZygote())
    prob = OptimizationProblem(optprob, x0, _p; sense = OptimizationBase.MaxSense)

    callback = function (state, l)
        display(l)
        return false
    end

    sol = solve(prob, Ipopt.Optimizer(); callback)
    @test 10 * sol.objective < l1

    # cache interface
    cache = init(prob, Ipopt.Optimizer())
    sol = solve!(cache)
    @test 10 * sol.objective < l1

    optprob = OptimizationFunction(rosenbrock, AutoZygote())
    prob = OptimizationProblem(optprob, x0, _p; sense = OptimizationBase.MinSense)

    opt = Ipopt.Optimizer()
    sol = solve(prob, opt)
    @test 10 * sol.objective < l1
    sol = solve(prob, opt) #test reuse of optimizer
    @test 10 * sol.objective < l1

    # test stats
    @test sol.stats.time > 0
    @test sol.stats.iterations > 0

    sol = solve(
        prob,
        OptimizationMOI.MOI.OptimizerWithAttributes(
            Ipopt.Optimizer,
            "max_cpu_time" => 60.0
        )
    )
    @test 10 * sol.objective < l1

    # test stats with AbstractBridgeOptimizer
    sol = solve(
        prob,
        OptimizationMOI.MOI.OptimizerWithAttributes(
            Ipopt.Optimizer,
            "max_cpu_time" => 60.0, "max_iter" => 5
        )
    )

    @test 60 > sol.stats.time > 0
    @test sol.stats.iterations == 5

    @testset "maxtime takes precedence over native time limits" begin
        time_limit = MathOptInterface.TimeLimitSec()
        opt = MathOptInterface.OptimizerWithAttributes(Ipopt.Optimizer, time_limit => 10.0)
        sol = solve(prob, opt; maxtime = 2.0, print_level = 0)
        @test MathOptInterface.get(sol.original, time_limit) == 2.0

        sol = solve(prob, Ipopt.Optimizer(); maxtime = 2.0, max_wall_time = 10.0, print_level = 0)
        @test MathOptInterface.get(sol.original, time_limit) == 2.0
    end

    sol = solve(
        prob,
        OptimizationMOI.MOI.OptimizerWithAttributes(
            NLopt.Optimizer,
            "algorithm" => :LN_BOBYQA
        )
    )
    @test 10 * sol.objective < l1

    @test sol.stats.time > 0

    sol = solve(
        prob,
        OptimizationMOI.MOI.OptimizerWithAttributes(
            NLopt.Optimizer,
            "algorithm" => :LD_LBFGS
        )
    )
    @test 10 * sol.objective < l1

    opt = OptimizationMOI.MOI.OptimizerWithAttributes(
        NLopt.Optimizer,
        "algorithm" => :LD_LBFGS
    )
    sol = solve(prob, opt)
    @test 10 * sol.objective < l1
    sol = solve(prob, opt)
    @test 10 * sol.objective < l1

    cons_circ = (res, x, p) -> res .= [x[1]^2 + x[2]^2]
    optprob = OptimizationFunction(
        rosenbrock, AutoSparse(AutoSymbolics());
        cons = cons_circ
    )
    prob = OptimizationProblem(optprob, x0, _p, ucons = [Inf], lcons = [0.0])

    sol = solve(prob, Ipopt.Optimizer())
    @test 10 * sol.objective < l1

    sol = solve(
        prob,
        OptimizationMOI.MOI.OptimizerWithAttributes(
            Ipopt.Optimizer,
            "max_cpu_time" => 60.0
        )
    )
    @test 10 * sol.objective < l1
end

@testset "backends" begin
    backends = (
        AutoSymbolics(),
        AutoSparse(AutoSymbolics()),
    )
    for backend in backends
        @testset "$backend" begin
            _test_sparse_derivatives_hs071(backend, Ipopt.Optimizer())
            # AutoSymbolics + AmplNLWriter tests temporarily skipped due to NaN results.
            # See GitHub issue for tracking.
            # _test_sparse_derivatives_hs071(
            #     backend,
            #     AmplNLWriter.Optimizer(Ipopt_jll.amplexe)
            # )
        end
    end
end

@testset "Integer Support" begin
    nl_solver = OptimizationMOI.MOI.OptimizerWithAttributes(
        Ipopt.Optimizer,
        "print_level" => 0
    )
    minlp_solver = OptimizationMOI.MOI.OptimizerWithAttributes(
        Juniper.Optimizer,
        "nl_solver" => nl_solver
    )

    @testset "Binary Domain" begin
        v = [1.0, 2.0, 4.0, 3.0]
        w = [5.0, 4.0, 3.0, 2.0]
        W = 4.0
        u0 = [0.0, 0.0, 0.0, 1.0]

        optfun = OptimizationFunction(
            (u, p) -> -v'u, cons = (res, u, p) -> res .= w'u,
            AutoForwardDiff()
        )

        optprob = OptimizationProblem(
            optfun, u0; lb = zero.(u0), ub = one.(u0),
            int = ones(Bool, length(u0)),
            lcons = [-Inf;], ucons = [W;]
        )

        res = solve(optprob, minlp_solver)
        @test res.u == [0.0, 0.0, 1.0, 0.0]
        @test res.objective == -4.0
        @test res.stats.time > 0
    end

    @testset "Integer Domain" begin
        x = [1.0, 2.0, 4.0, 3.0]
        y = [5.0, 10.0, 20.0, 15.0]
        u0 = [1.0]

        optfun = OptimizationFunction(
            (u, p) -> sum(abs2, x * u[1] .- y),
            AutoForwardDiff()
        )

        optprob = OptimizationProblem(
            optfun, u0; lb = one.(u0), ub = 6.0 .* u0,
            int = ones(Bool, length(u0))
        )

        res = solve(optprob, minlp_solver)
        @test res.u ≈ [5.0]
        @test res.objective <= 5eps()
    end
end

@testset "cache" begin
    @variables x
    @parameters a = 1.0
    @named sys = OptimizationSystem((x - a)^2, [x], [a])
    sys = complete(sys)
    prob = OptimizationProblem(sys, [x => 0.0]; grad = true, hess = true)
    cache = init(prob, Ipopt.Optimizer(); print_level = 0)
    @test cache isa OptimizationMOI.MOIOptimizationNLPCache
    sol = solve!(cache)
    @test sol.u ≈ [1.0] # ≈ [1]

    @test_broken begin # needs reinit/remake fixes
        cache = OptimizationMOI.reinit!(cache; p = [2.0])
        sol = solve!(cache)
        @test sol.u ≈ [2.0]  # ≈ [2]
    end

    prob = OptimizationProblem(sys, [x => 0.0]; grad = false, hess = false)
    cache = init(prob, HiGHS.Optimizer())
    @test cache isa OptimizationMOI.MOIOptimizationCache
    sol = solve!(cache)
    @test sol.u ≈ [1.0] rtol = 1.0e-3 # ≈ [1]

    @test_broken begin
        cache = OptimizationMOI.reinit!(cache; p = [2.0])
        sol = solve!(cache)
        @test sol.u ≈ [2.0] rtol = 1.0e-3 # ≈ [2]
    end
end

@testset "common interface through the OptimizationMOI namespace" begin
    @variables x
    @parameters a = 1.0
    @named sys = OptimizationSystem((x - a)^2, [x], [a])
    prob = OptimizationProblem(complete(sys), [x => 0.0]; grad = true, hess = true)
    @test OptimizationMOI.solve(prob, Ipopt.Optimizer(); print_level = 0).u ≈ [1.0]
    cache = OptimizationMOI.init(prob, Ipopt.Optimizer(); print_level = 0)
    @test OptimizationMOI.solve!(cache).u ≈ [1.0]
    @test isdefined(OptimizationMOI, :reinit!)
end

@testset "verbose kwarg" begin
    rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
    optprob = OptimizationFunction(rosenbrock, AutoZygote())
    prob = OptimizationProblem(optprob, zeros(2), [1.0, 100.0]; lb = [-5.0, -5.0], ub = [5.0, 5.0])

    # `verbose` must be consumed as a verbosity setting, not forwarded as a raw
    # MOI optimizer attribute.
    sol = solve(prob, Ipopt.Optimizer(); verbose = OptimizationVerbosity())
    @test sol.retcode == ReturnCode.Success

    # Passing a common tolerance triggers the `:unsupported_kwargs` message path,
    # which previously read a nonexistent `cache.verbose` field and threw.
    sol = solve(prob, Ipopt.Optimizer(); abstol = 1.0e-8, verbose = OptimizationVerbosity())
    @test sol.retcode == ReturnCode.Success

    # A `Bool` verbosity must also be accepted.
    sol = solve(prob, Ipopt.Optimizer(); abstol = 1.0e-8, verbose = true)
    @test sol.retcode == ReturnCode.Success
end

@testset "MOI" begin
    @testset "AutoSymbolics with lower-bounded linear constraints" begin
        objective(x, p) = 12 * x[1] + 20 * x[2]
        function constraints(res, x, p)
            return res .= [6 * x[1] + 8 * x[2], 7 * x[1] + 12 * x[2]]
        end
        f = OptimizationFunction(objective, AutoSymbolics(); cons = constraints)
        prob = OptimizationProblem(
            f, zeros(2); lb = [0.0, 0.0], ub = [Inf, 3.0],
            lcons = [100.0, 120.0], ucons = [Inf, Inf]
        )
        for opt in (
                HiGHS.Optimizer(), MathOptInterface.OptimizerWithAttributes(HiGHS.Optimizer),
            )
            sol = solve(prob, opt; output_flag = false)
            @test sol.retcode == ReturnCode.Success
            # Both constraints are tight and their positive dual weights are 1/4 and 3/2.
            @test sol.u ≈ [15.0, 1.25]
            @test sol.objective ≈ 205.0
        end
    end

    @parameters c = 0.0
    @variables x[1:2] = [0.0, 0.0] [bounds = ([c, c], [Inf, Inf])]
    @parameters a = 3.0
    @parameters b = 4.0
    @parameters d = 2.0
    @named sys = OptimizationSystem(
        a * x[1]^2 + b * x[2]^2 + d * x[1] * x[2] + 5 * x[1] + x[2], [x...], [a, b, c, d];
        constraints = [
            x[1] + 2 * x[2] ~ 1.0,
        ]
    )
    sys = complete(sys)
    prob = OptimizationProblem(
        sys, [x[1] => 2.0, x[2] => 0.0]; grad = true,
        hess = true
    )
    sol = solve(prob, HiGHS.Optimizer())
    sol.u

    @named sys = OptimizationSystem(
        a * x[1]^2 + b * x[2]^2 + d * x[1] * x[2] + 5 * x[1] + x[2], [x...], [a, b, c, d];
        constraints = [
            x[1] + 2 * x[2] ~ 1.0
            x[1] ≲ 1
            -1.0 ≲ x[2]
        ]
    )
    sys = complete(sys)
    prob = OptimizationProblem(
        sys, [x[1] => 2.0, x[2] => 0.0]; grad = true,
        hess = true
    )
    sol = solve(prob, HiGHS.Optimizer())
    sol.u
end

@testset "expression graph with array unknowns and parameters" begin
    @variables z[1:2] u v
    @parameters M[1:2, 1:2] c
    sys = complete(
        System(
            Equation[], [z], []; costs = [z[1]^2 + z[2]^2],
            constraints = [z[1] ~ 1.0, z[2] ~ 2.0], name = :sys
        )
    )
    prob = OptimizationProblem(sys, [z => [0.0, 0.0]])
    sol = solve(prob, AmplNLWriter.Optimizer(Ipopt_jll.amplexe))
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ [1.0, 2.0] atol = 1.0e-6

    # the array parameter `M` precedes `c`, so neither may be read by its position in
    # `parameters(sys)`
    sys = complete(
        System(
            Equation[], [u, v], [M, c]; costs = [(u - 1.0)^2 + (v - 1.0)^2],
            constraints = [v ≲ M[1, 2], u ≲ c], name = :sys
        )
    )
    prob = OptimizationProblem(
        sys, [u => 0.0, v => 0.0, M => [0.1 0.5; 0.9 0.7], c => 0.25]
    )
    sol = solve(prob, AmplNLWriter.Optimizer(Ipopt_jll.amplexe))
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ [0.25, 0.5] atol = 1.0e-6

    # array-valued constraint: one constraint equation expands to two cons_expr rows
    @variables u2 v2
    sys = complete(
        System(
            Equation[], [u2, v2], []; costs = [u2^2 + v2^2],
            constraints = [[u2, v2] ~ [1.0, 2.0]], name = :sys
        )
    )
    prob = OptimizationProblem(sys, [u2 => 0.0, v2 => 0.0])
    sol = solve(prob, AmplNLWriter.Optimizer(Ipopt_jll.amplexe))
    @test sol.retcode == ReturnCode.Success
    @test sol.u ≈ [1.0, 2.0] atol = 1.0e-6
end

@testset "non-Vector AbstractVector cons_expr through MOI NLP" begin
    # A non-Vector AbstractVector{Expr} cons_expr must remain usable through MOI NLP
    # (lazy SymbolifiedExprs is AbstractVector{Expr}, not Vector{Expr}). AmplNLWriter
    # reads cons_expr as bound-baked `:call`/`:comparison` forms (same as
    # process_system_exprs); Ipopt uses the numeric hess/grad/cons path.
    struct MyExprs <: AbstractVector{Expr}
        exprs::Vector{Expr}
    end
    Base.size(r::MyExprs) = size(r.exprs)
    Base.getindex(r::MyExprs, i::Int) = r.exprs[i]

    # AbstractVector{Any} holding Exprs must eagerly symbolify to Vector{Expr} so the
    # NLP evaluator can store them (lazy wrap would yield SymbolifiedExprs{Any,…}).
    struct AnyExprs <: AbstractVector{Any}
        exprs::Vector{Any}
    end
    Base.size(r::AnyExprs) = size(r.exprs)
    Base.getindex(r::AnyExprs, i::Int) = r.exprs[i]

    baked = Expr(:call, :(==), :(x[1] + x[2] - 1.0), 0)
    function mkf(ce)
        OptimizationFunction(
            (x, p) -> sum(abs2, x), NoAD();
            grad = (G, x, p) -> (G .= 2 .* x),
            hess = (H, x, p) -> (H[1, 1] = 2; H[2, 2] = 2; H[1, 2] = H[2, 1] = 0),
            cons = (res, x, p) -> (res[1] = x[1] + x[2] - 1),
            cons_j = (J, x, p) -> (J .= 1),
            cons_h = [(H, x, p) -> fill!(H, 0)],
            expr = :(x[1]^2 + x[2]^2),
            cons_expr = ce
        )
    end

    for ce in (MyExprs([baked]), AnyExprs(Any[baked]))
        f = mkf(ce)
        f2 = OptimizationBase.instantiate_function(f, [0.0, 0.0], NoAD(), nothing, 1)
        @test f2.cons_expr isa AbstractVector{Expr}
        prob = OptimizationProblem(f, [0.0, 0.0]; lcons = [0.0], ucons = [0.0])

        sol = solve(prob, Ipopt.Optimizer())
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [0.5, 0.5] atol = 1.0e-6

        sol = solve(prob, AmplNLWriter.Optimizer(Ipopt_jll.amplexe))
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ [0.5, 0.5] atol = 1.0e-6
    end
end

@testset "tutorial" begin
    rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
    x0 = zeros(2)
    _p = [1.0, 1.0]

    cons(res, x, p) = (res .= [x[1]^2 + x[2]^2, x[1] * x[2]])

    optprob = OptimizationFunction(
        rosenbrock, AutoSymbolics();
        cons
    )
    prob = OptimizationProblem(optprob, x0, _p, lcons = [1.0, 0.5], ucons = [1.0, 0.5])
    sol = solve(prob, AmplNLWriter.Optimizer(Ipopt_jll.amplexe))
end

@testset "tutorial" begin
    rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
    x0 = zeros(2)
    _p = [1.0, 1.0]

    cons(res, x, p) = (res .= [x[1]^2 + x[2]^2, x[1] * x[2]])

    function lagh(res, x, sigma, mu, p)
        lH = sigma * [
            2 + 8(x[1]^2) * p[2] - 4(x[2] - (x[1]^2)) * p[2] -4p[2] * x[1]
            -4p[2] * x[1] 2p[2]
        ] .+ [
            2mu[1] mu[2]
            mu[2] 2mu[1]
        ]
        res .= lH[[1, 3, 4]]
    end
    # A packed Lagrangian Hessian needs no per-constraint workspaces, even
    # without a sparsity prototype.
    dense = OptimizationFunction(rosenbrock, AutoForwardDiff(); cons, lag_h = lagh)
    dense_prob = OptimizationProblem(dense, x0, _p, lcons = [1.0, 0.5], ucons = [1.0, 0.5])
    evaluator = init(dense_prob, Ipopt.Optimizer()).evaluator
    @test isnothing(evaluator.f.lag_hess_prototype)
    @test all(isempty, evaluator.cons_H)
    h = zeros(3)
    MathOptInterface.eval_hessian_lagrangian(evaluator, h, x0, 1.0, [2.0, 3.0])
    @test h == [6.0, 3.0, 6.0]

    lag_hess_prototype = sparse([1 1; 0 1])

    optprob = OptimizationFunction(
        rosenbrock, AutoForwardDiff();
        cons, lag_h = lagh, lag_hess_prototype
    )
    prob = OptimizationProblem(optprob, x0, _p, lcons = [1.0, 0.5], ucons = [1.0, 0.5])
    sol = solve(prob, Ipopt.Optimizer())
end

@testset "Unconstrained sparse Lagrangian prototype" begin
    objective(x, p) = sum(abs2, x)
    function hess(H, x, p)
        for i in eachindex(x)
            H[i, i] = 2
        end
        return nothing
    end
    x = ones(4)
    lag_hess_prototype = spdiagm(ones(length(x)))
    f = OptimizationFunction(objective, AutoForwardDiff(); hess, lag_hess_prototype)
    evaluator = init(OptimizationProblem(f, x), Ipopt.Optimizer()).evaluator
    structure = MathOptInterface.hessian_lagrangian_structure(evaluator)
    @test structure == [(i, i) for i in eachindex(x)]

    σ = 3.0
    values = fill(NaN, length(structure))
    MathOptInterface.eval_hessian_lagrangian(evaluator, values, x, σ, Float64[])
    @test sparse(first.(structure), last.(structure), values) == spdiagm(fill(2σ, length(x)))
end

struct MockOptimizer <: MathOptInterface.AbstractOptimizer end
# Its type name contains a listed solver name, its `SolverName` is an unlisted one.
struct IpoptNamedOptimizer <: MathOptInterface.AbstractOptimizer end
MathOptInterface.get(::IpoptNamedOptimizer, ::MathOptInterface.SolverName) = "HiGHS"
for T in (MockOptimizer, IpoptNamedOptimizer)
    @eval MathOptInterface.is_empty(::$T) = true
    @eval MathOptInterface.supports_incremental_interface(::$T) = true
end

struct MockMaxIterAttr <: MathOptInterface.AbstractOptimizerAttribute end

mutable struct MockTypedLimitOptimizer <: MathOptInterface.AbstractOptimizer
    max_iter::Int
    nlp::Bool
end
MockTypedLimitOptimizer(; nlp = false) = MockTypedLimitOptimizer(4000, nlp)
MathOptInterface.is_empty(::MockTypedLimitOptimizer) = true
MathOptInterface.empty!(::MockTypedLimitOptimizer) = nothing
MathOptInterface.supports_incremental_interface(::MockTypedLimitOptimizer) = true
MathOptInterface.get(::MockTypedLimitOptimizer, ::MathOptInterface.SolverName) = "OSQP"
MathOptInterface.supports(opt::MockTypedLimitOptimizer, ::MathOptInterface.NLPBlock) = opt.nlp
function MathOptInterface.supports(
        ::MockTypedLimitOptimizer,
        ::MathOptInterface.ObjectiveFunction{MathOptInterface.ScalarAffineFunction{Float64}},
    )
    return true
end
MathOptInterface.supports(::MockTypedLimitOptimizer, ::MathOptInterface.ObjectiveSense) = true
function MathOptInterface.set(
        ::MockTypedLimitOptimizer, ::MathOptInterface.ObjectiveSense,
        ::MathOptInterface.OptimizationSense,
    )
    return nothing
end
function MathOptInterface.set(
        ::MockTypedLimitOptimizer,
        ::MathOptInterface.ObjectiveFunction{MathOptInterface.ScalarAffineFunction{Float64}},
        ::MathOptInterface.ScalarAffineFunction{Float64},
    )
    return nothing
end
function MathOptInterface.set(
        ::MockTypedLimitOptimizer, ::MathOptInterface.NLPBlock,
        ::MathOptInterface.NLPBlockData,
    )
    return nothing
end
function MathOptInterface.add_variables(::MockTypedLimitOptimizer, n::Int)
    return MathOptInterface.VariableIndex.(1:n)
end
function MathOptInterface.set(opt::MockTypedLimitOptimizer, ::MockMaxIterAttr, v)
    opt.max_iter = Int(v)
    return nothing
end
MathOptInterface.get(opt::MockTypedLimitOptimizer, ::MockMaxIterAttr) = opt.max_iter
function MathOptInterface.set(
        opt::MockTypedLimitOptimizer, attr::MathOptInterface.RawOptimizerAttribute, v,
    )
    attr.name == "max_iter" && (opt.max_iter = Int(v))
    return nothing
end
function MathOptInterface.get(
        opt::MockTypedLimitOptimizer, attr::MathOptInterface.RawOptimizerAttribute,
    )
    attr.name == "max_iter" && return opt.max_iter
    throw(MathOptInterface.GetAttributeNotAllowed(attr))
end
MathOptInterface.optimize!(::MockTypedLimitOptimizer) = nothing
MathOptInterface.get(::MockTypedLimitOptimizer, ::MathOptInterface.ResultCount) = 1
function MathOptInterface.get(
        ::MockTypedLimitOptimizer, ::MathOptInterface.VariablePrimal,
        ::MathOptInterface.VariableIndex,
    )
    return 0.0
end
MathOptInterface.get(::MockTypedLimitOptimizer, ::MathOptInterface.ObjectiveValue) = 0.0
MathOptInterface.get(::MockTypedLimitOptimizer, ::MathOptInterface.SolveTimeSec) = 0.0
function MathOptInterface.get(
        opt::MockTypedLimitOptimizer, ::MathOptInterface.TerminationStatus,
    )
    return opt.max_iter <= 1 ? MathOptInterface.ITERATION_LIMIT : MathOptInterface.OPTIMAL
end

@testset "common maxiters interface" begin
    rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
    optprob = OptimizationFunction(rosenbrock, AutoZygote())
    # Ipopt takes 14 iterations and NLopt's LD_LBFGS more than 5 evaluations here.
    prob = OptimizationProblem(optprob, zeros(2), [1.0, 100.0])

    for maxiters in (5, 5.2)
        sol = solve(prob, Ipopt.Optimizer(); maxiters, print_level = 0)
        @test sol.stats.iterations == 5
        @test sol.retcode == ReturnCode.MaxIters
    end

    cache = init(prob, Ipopt.Optimizer(); maxiters = 3, print_level = 0)
    sol = solve!(cache)
    @test sol.stats.iterations == 3

    sol = solve(prob, NLopt.Optimizer(); algorithm = :LD_LBFGS, maxiters = 5)
    @test sol.retcode == ReturnCode.MaxIters

    bridged = MathOptInterface.instantiate(Ipopt.Optimizer; with_bridge_type = Float64)
    sol = solve(prob, bridged; maxiters = 5, print_level = 0)
    @test sol.stats.iterations == 5

    @testset "positive limits are at least 1" begin
        sol = solve(prob, Ipopt.Optimizer(); maxiters = 0.25, print_level = 0)
        @test sol.stats.iterations == 1
        sol = solve(prob, NLopt.Optimizer(); algorithm = :LD_LBFGS, maxiters = 0.25)
        one_eval = solve(prob, NLopt.Optimizer(); algorithm = :LD_LBFGS, maxeval = 1)
        @test sol.retcode == ReturnCode.MaxIters
        @test sol.u == one_eval.u
    end

    @testset "the limit is scoped to one solve" begin
        max_iter = MathOptInterface.RawOptimizerAttribute("max_iter")
        opt = Ipopt.Optimizer()
        sol = solve(prob, opt; maxiters = 2, print_level = 0)
        @test sol.retcode == ReturnCode.MaxIters
        sol = solve(prob, opt)
        @test sol.stats.iterations == 14
        @test sol.retcode == ReturnCode.Success

        MathOptInterface.set(opt, max_iter, 7)
        sol = solve(prob, opt; maxiters = 2)
        @test sol.stats.iterations == 2
        @test MathOptInterface.get(opt, max_iter) == 7

        opt = NLopt.Optimizer()
        sol = solve(prob, opt; algorithm = :LD_LBFGS, maxiters = 5)
        @test sol.retcode == ReturnCode.MaxIters
        sol = solve(prob, opt; algorithm = :LD_LBFGS)
        @test sol.retcode == ReturnCode.Success
    end

    @testset "solver-specific limits take precedence" begin
        sol = solve(prob, Ipopt.Optimizer(); maxiters = 100, max_iter = 2, print_level = 0)
        @test sol.stats.iterations == 2
        opt = MathOptInterface.OptimizerWithAttributes(
            Ipopt.Optimizer, "max_iter" => 2, "print_level" => 0
        )
        sol = solve(prob, opt; maxiters = 100)
        @test sol.stats.iterations == 2

        typed_opt = MathOptInterface.OptimizerWithAttributes(
            MockTypedLimitOptimizer, MockMaxIterAttr() => 1
        )
        mapped = OptimizationMOI.__map_optimizer_args(typed_opt; maxiters = 100)
        @test MathOptInterface.get(mapped, MathOptInterface.RawOptimizerAttribute("max_iter")) == 1
        @test MathOptInterface.get(mapped, MockMaxIterAttr()) == 1

        moi_prob = OptimizationProblem(
            OptimizationFunction((x, p) -> x[1], AutoSymbolics()), [0.0]
        )
        sol_moi = solve(moi_prob, typed_opt; maxiters = 100)
        @test sol_moi.retcode == ReturnCode.MaxIters
        @test MathOptInterface.get(
            sol_moi.original, MathOptInterface.RawOptimizerAttribute("max_iter")
        ) == 1

        sol_kw = solve(moi_prob, typed_opt; maxiters = 100, max_iter = 2)
        @test sol_kw.retcode == ReturnCode.Success
        @test MathOptInterface.get(
            sol_kw.original, MathOptInterface.RawOptimizerAttribute("max_iter")
        ) == 2

        typed_nlp_opt = MathOptInterface.OptimizerWithAttributes(
            () -> MockTypedLimitOptimizer(nlp = true), MockMaxIterAttr() => 1
        )
        sol_nlp = solve(prob, typed_nlp_opt; maxiters = 100)
        @test sol_nlp.retcode == ReturnCode.MaxIters
        @test MathOptInterface.get(
            sol_nlp.original, MathOptInterface.RawOptimizerAttribute("max_iter")
        ) == 1
    end

    @testset "unmapped solver: $(nameof(T))" for T in (MockOptimizer, IpoptNamedOptimizer)
        @test_logs (:info, r"maxiters argument is currently not used") OptimizationMOI.__map_optimizer_args(
            T(); maxiters = 10
        )
        @test_logs OptimizationMOI.__map_optimizer_args(
            T(); maxiters = 10, verbose = false
        )
    end
end

@safetestset "despecialization" include("despecialize_tests.jl")

include("dynamic_coefficients_tests.jl")
