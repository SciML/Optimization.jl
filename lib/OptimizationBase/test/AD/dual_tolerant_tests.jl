# Tests for the dual-tolerant gradient/Jacobian path and the `p`-accepting
# derivative closures added on the `dual-tolerant-grad` branch.
#
# The behaviors under test (all previously uncovered):
#   1. `_prep_valid` type-match gating logic in isolation.
#   2. `grad`/`cons_j` still hit the prepared fast path for the construction types
#      and stay numerically correct.
#   3. `grad`/`cons_j` accept an explicit `p` different from the construction `p`.
#   4. Pushing `ForwardDiff.Dual`s (dual `p`, real `θ`) through `grad`/`cons_j`
#      does not throw `PreparationMismatchError` and yields the correct
#      sensitivity (∂/∂p of the derivative) — the SciMLSensitivity use case.
#   5. Any other off-construction eltype (`Float32`, `BigFloat`, …) routes through
#      the prep-free fallback instead of erroring on the prep built at the construction types.

using OptimizationBase, Test, ForwardDiff, FiniteDiff
using LinearAlgebra: Symmetric, isposdef, I
using ADTypes, Enzyme
import SciMLBase
using OptimizationBase: _prep_valid

# Parametrized objective and constraint whose derivatives genuinely depend on `p`,
# so a dual `p` produces a nonzero, checkable sensitivity.
objp(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
consp!(res, x, p) = (res[1] = p[1] * x[1]^2 + x[2]^2; return nothing)
consp(x, p) = [p[1] * x[1]^2 + x[2]^2]

x0 = zeros(2)
xt = [0.7, -0.3]          # evaluation point, distinct from x0
p0 = [2.0, 3.0]           # construction parameters
p1 = [5.0, 7.0]           # a different parameter value

∇xf(x, p) = ForwardDiff.gradient(xx -> objp(xx, p), x)
consjac(x, p) = ForwardDiff.jacobian(xx -> consp(xx, p), x)

@testset "_prep_valid type-match gating" begin
    d = ForwardDiff.Dual{Nothing}(1.0, 1.0)
    Tx0 = Vector{Float64}   # what the closures capture as the construction type

    # Exact construction type -> prepared fast path.
    @test _prep_valid(Tx0, [1.0, 2.0])
    @test _prep_valid(typeof(SciMLBase.NullParameters()), SciMLBase.NullParameters())
    @test _prep_valid(Nothing, nothing)
    @test _prep_valid(typeof((rand(2, 2), rand(2))), (rand(2, 2), rand(2)))  # structured p

    # Any deviating type -> fallback. Unlike `anyeltypedual`, non-dual types are caught too.
    @test !_prep_valid(Tx0, [d, d])                    # dual
    @test !_prep_valid(Tx0, Float32[1.0, 2.0])         # Float32 (the bug fix)
    @test !_prep_valid(Tx0, big.([1.0, 2.0]))          # BigFloat
    @test !_prep_valid(Tx0, [1, 100])                  # Int
    @test !_prep_valid(typeof((rand(2), [1.0])), ([d, d], [1.0]))  # dual nested in a tuple
end

# Runs the full matrix of assertions against an already-instantiated problem.
# `inplace` selects whether grad/cons_j are the mutating (res, θ[, p]) form.
function check_dual_tolerant(optprob; inplace::Bool, rtol = 1.0e-6)
    # --- gradient ---------------------------------------------------------
    gref = ∇xf(xt, p0)
    if inplace
        g = zeros(2)
        optprob.grad(g, xt)                       # fast path, default p
        @test g ≈ gref rtol = rtol
        optprob.grad(g, xt, p1)                    # explicit different p
        @test g ≈ ∇xf(xt, p1) rtol = rtol
    else
        @test optprob.grad(xt) ≈ gref rtol = rtol
        @test optprob.grad(xt, p1) ≈ ∇xf(xt, p1) rtol = rtol
    end

    # Dual p, real θ: sensitivity ∂/∂p ∇ₓf. Must not throw, must match FD.
    Jsens_ref = ForwardDiff.jacobian(pp -> ∇xf(xt, pp), p0)
    if inplace
        gof_p = pp -> (buf = zeros(eltype(pp), 2); optprob.grad(buf, xt, pp); buf)
    else
        gof_p = pp -> optprob.grad(xt, pp)
    end
    @test ForwardDiff.jacobian(gof_p, p0) ≈ Jsens_ref rtol = rtol

    # --- constraint Jacobian ---------------------------------------------
    Jref = vec(consjac(xt, p0))
    if inplace
        J = zeros(2)
        optprob.cons_j(J, xt)                      # fast path, default p
        @test J ≈ Jref rtol = rtol
        optprob.cons_j(J, xt, p1)                   # explicit different p
        @test J ≈ vec(consjac(xt, p1)) rtol = rtol
    else
        @test optprob.cons_j(xt) ≈ Jref rtol = rtol
        @test optprob.cons_j(xt, p1) ≈ vec(consjac(xt, p1)) rtol = rtol
    end

    # Dual p through cons_j: sensitivity ∂/∂p of the constraint Jacobian.
    Jcons_sens_ref = ForwardDiff.jacobian(pp -> vec(consjac(xt, pp)), p0)
    if inplace
        cjof_p = pp -> (J = zeros(eltype(pp), 2); optprob.cons_j(J, xt, pp); J)
    else
        cjof_p = pp -> optprob.cons_j(xt, pp)
    end
    return @test ForwardDiff.jacobian(cjof_p, p0) ≈ Jcons_sens_ref rtol = rtol
end

@testset "dual-tolerant grad / parametrized cons_j (DI)" begin
    @testset "AutoForwardDiff in-place" begin
        optf = OptimizationFunction(objp, ADTypes.AutoForwardDiff(); cons = consp!)
        optprob = OptimizationBase.instantiate_function(
            optf, x0, ADTypes.AutoForwardDiff(), p0, 1; g = true, cons_j = true
        )
        check_dual_tolerant(optprob; inplace = true)
    end

    @testset "AutoForwardDiff out-of-place" begin
        optf = OptimizationFunction{false}(objp, ADTypes.AutoForwardDiff(); cons = consp)
        optprob = OptimizationBase.instantiate_function(
            optf, x0, ADTypes.AutoForwardDiff(), p0, 1; g = true, cons_j = true
        )
        check_dual_tolerant(optprob; inplace = false)
    end
end

@testset "structured (tuple) parameters" begin
    # Regression: a tuple-valued `p` has a non-`Number` eltype. The output-buffer eltype
    # must not promote to `Union{}` (which crashed the constraint Jacobian), and such a `p`
    # must not veto the prepared fast path — it carries no scalar for the prep to match.
    losst(x, p) = sum(abs2, p[1] * x .- p[2])
    tcons!(res, x, p) = (res[1] = sum(abs2, x) - 1.0; return nothing)
    pt = ([1.0 0.5; 0.5 1.0; 0.2 0.3], [0.1, 0.2, 0.3])   # (Matrix, Vector) tuple

    optf = OptimizationFunction(losst, ADTypes.AutoForwardDiff(); cons = tcons!)
    optprob = OptimizationBase.instantiate_function(
        optf, x0, ADTypes.AutoForwardDiff(), pt, 1; g = true, cons_j = true
    )

    J = zeros(2)
    optprob.cons_j(J, xt)
    @test J ≈ [2xt[1], 2xt[2]] rtol = 1.0e-6         # ∂(‖x‖²-1)/∂x
    g = zeros(2)
    optprob.grad(g, xt)
    @test g ≈ ForwardDiff.gradient(xx -> losst(xx, pt), xt) rtol = 1.0e-6
    # A structured `p`, at its construction type, must still route through the fast path.
    @test _prep_valid(typeof(x0), xt) && _prep_valid(typeof(pt), pt)
end

@testset "foreign θ eltype routes through the fallback (no PreparationMismatchError)" begin
    # A non-dual off-construction eltype (Float32, BigFloat) used to hit the Float64 prep and
    # throw; the type-match gate routes it to the prep-free fallback instead.
    for (inplace, cons) in ((true, consp!), (false, consp))
        optf = inplace ?
            OptimizationFunction(objp, ADTypes.AutoForwardDiff(); cons) :
            OptimizationFunction{false}(objp, ADTypes.AutoForwardDiff(); cons)
        optprob = OptimizationBase.instantiate_function(
            optf, x0, ADTypes.AutoForwardDiff(), p0, 1; g = true, cons_j = true
        )

        for T in (Float32, BigFloat)
            xT = T.(xt)
            gref = ∇xf(xt, p0)         # reference in Float64; compare at loose tol
            if inplace
                gT = zeros(T, 2)
                @test_nowarn optprob.grad(gT, xT)
                @test Float64.(gT) ≈ gref rtol = 1.0e-3
                JT = zeros(T, 2)
                @test_nowarn optprob.cons_j(JT, xT)
                @test Float64.(JT) ≈ vec(consjac(xt, p0)) rtol = 1.0e-3
            else
                @test Float64.(optprob.grad(xT)) ≈ gref rtol = 1.0e-3
                @test Float64.(optprob.cons_j(xT)) ≈ vec(consjac(xt, p0)) rtol = 1.0e-3
            end
        end
    end
end

@testset "dual p through fg matches grad" begin
    fgf(x, p) = p[1] * x[1]^2 + p[2] * x[1] * x[2]
    xfg = [1.0, 2.0]
    pfg = [1.0, 1.0]
    ad = AutoForwardDiff()
    grad_sens_ref = [2.0 2.0; 0.0 1.0]
    value_sens_ref = [1.0, 2.0]

    for inplace in (true, false)
        optf = inplace ? OptimizationFunction(fgf, ad) : OptimizationFunction{false}(fgf, ad)
        optprob = OptimizationBase.instantiate_function(
            optf, xfg, ad, pfg; g = true, fg = true
        )
        if inplace
            grad_of_p = pp -> (buf = zeros(eltype(pp), 2); optprob.grad(buf, xfg, pp); buf)
            fg_of_p = pp -> (buf = zeros(eltype(pp), 2); optprob.fg(buf, xfg, pp); buf)
            fg_value_of_p = pp -> (buf = zeros(eltype(pp), 2); optprob.fg(buf, xfg, pp))
        else
            grad_of_p = pp -> optprob.grad(xfg, pp)
            fg_of_p = pp -> optprob.fg(xfg, pp)[2]
            fg_value_of_p = pp -> optprob.fg(xfg, pp)[1]
        end

        grad_sens = ForwardDiff.jacobian(grad_of_p, pfg)
        @test grad_sens ≈ grad_sens_ref
        @test ForwardDiff.jacobian(fg_of_p, pfg) ≈ grad_sens_ref
        @test ForwardDiff.jacobian(fg_of_p, pfg) ≈ grad_sens
        @test ForwardDiff.gradient(fg_value_of_p, pfg) ≈ value_sens_ref
    end
end

@testset "parametrized cons_j (Enzyme)" begin
    # The dual-through path is not exercised for Enzyme (ForwardDiff-over-Enzyme
    # nesting is out of scope); this pins the `p`-accepting closure and the
    # de-boxed fast path stay numerically correct at the default and explicit p.
    optf = OptimizationFunction(objp, ADTypes.AutoEnzyme(); cons = consp!)
    optprob = OptimizationBase.instantiate_function(
        optf, x0, ADTypes.AutoEnzyme(), p0, 1; g = true, cons_j = true
    )

    J = zeros(2)
    optprob.cons_j(J, xt)                          # default p
    @test J ≈ vec(consjac(xt, p0)) rtol = 1.0e-6
    optprob.cons_j(J, xt, p1)                       # explicit different p
    @test J ≈ vec(consjac(xt, p1)) rtol = 1.0e-6
end

# `AutoFiniteDiff` objective Hessians (issue #1482). Expected values are the analytic
# derivatives. `rtol = cbrt(eps(T))` is the accuracy of an optimally stepped one-sided second
# difference, the stencil family that one-sided domains allow.

# Calls the generated `hess` (when requested) and `fgh` at the construction parameters and at
# `p2`, a different parameter type, and applies `check(H)` / `check_grad(y, G)` to the results.
function check_fd_hessian(
        check, f, x, p, p2; ad = AutoFiniteDiff(), check_grad = (y, G) -> nothing
    )
    for iip in (true, false), with_hess in (false, true)
        fi = OptimizationBase.instantiate_function(
            OptimizationFunction{iip}(f, ad), x, ad, p; h = with_hess, fgh = true
        )
        for args in ((), (p2,))
            n = length(x)
            if iip
                G, H = similar(x), similar(x, n, n)
                y = fi.fgh(G, H, x, args...)
                if with_hess
                    H2 = similar(x, n, n)
                    fi.hess(H2, x, args...)
                end
            else
                y, G, H = fi.fgh(x, args...)
                if with_hess
                    H2 = fi.hess(x, args...)
                end
            end
            check(H)
            check_grad(y, G)
            with_hess && @test H2 == H
        end
    end
    return
end

@testset "FiniteDiff objective Hessians" begin
    rtol64, rtol32 = cbrt(eps(Float64)), cbrt(eps(Float32))
    approx(Href, rtol) = H -> @test H ≈ Href rtol = rtol

    @testset "mixed precision" begin
        f(x, p) = p[1] * x[1]^2 + p[2] * x[1] * x[2]
        check_fd_hessian(
            approx([10 7; 7 0], rtol64), f, [1.0, 2.0], [5.0, 7.0], Float32[5, 7];
            check_grad = (y, G) -> begin
                @test y == 19
                @test G ≈ [24, 7] rtol = 1.0e-6
            end
        )
    end

    @testset "truncation: quartic term" begin
        f(x, p) = 1.0f0 + x[1]^2 + 1024.0f0 * x[1]^4
        check_fd_hessian(approx(fill(2, 1, 1), rtol32), f, Float32[0], Float32[1], [1.0])
    end

    @testset "roundoff: large objective offset stays positive definite" begin
        f(x, p) = 512.0f0 + sum(t -> t * t, x)
        check = H -> begin
            @test isposdef(Symmetric(H))
            @test H ≈ [2 0; 0 2] rtol = rtol32
        end
        check_fd_hessian(check, f, Float32[0.5, 0.25], Float32[1], [1.0])
    end

    @testset "one-sided domain" begin
        function f(x, p)
            x[1] < 0 && throw(DomainError(x[1]))
            return (x[1] - 1)^2 + (x[2] - 1)^2
        end
        check_fd_hessian(approx([2 0; 0 2], rtol64), f, zeros(2), [1.0], Float32[1])
    end

    @testset "narrow domain" begin
        function f(x, p)
            0 <= x[1] <= 1.0e-5 || throw(DomainError(x[1]))
            return sum(abs2, x)
        end
        check_fd_hessian(approx([2 0; 0 2], rtol64), f, zeros(2), [1.0], Float32[1])
    end

    @testset "narrow domain with an offset second coordinate" begin
        U = 1.0e-5
        function f(x, p)
            0 <= x[1] <= U || throw(DomainError(x[1]))
            return sum(abs2, x)
        end
        check_fd_hessian(approx([2 0; 0 2], rtol64), f, [0.0, 2.0], [1.0], Float32[1])
    end

    @testset "complex-step gradient" begin
        f(x, p) = sum(t -> t * t, x)
        check_fd_hessian(
            approx([2 0; 0 2], rtol64), f, [1.0, 2.0], [1.0], Float32[1];
            ad = AutoFiniteDiff(; fdtype = Val(:complex)),
            check_grad = (y, G) -> @test(G ≈ [2, 4])
        )
    end

    @testset "explicit step and direction" begin
        x = [1.0, 2.0]
        function f(z, p)
            all(z .<= x) || throw(DomainError(z))
            return sum(abs2, z)
        end
        # A backward difference with step 0.25 of `z^2` is `2z - 0.25`, and its second
        # difference is exactly 2.
        check_fd_hessian(
            H -> @test(H == [2 0; 0 2]), f, x, [1.0], Float32[1];
            ad = AutoFiniteDiff(dir = -1, relstep = 0.0, absstep = 0.25),
            check_grad = (y, G) -> @test(G == [1.75, 3.75])
        )
    end

    @testset "work arrays and shared evaluations" begin
        evals = Ref(0)
        function f(x, p)
            evals[] += 1
            return sum(abs2, x)
        end
        # Warmed in-place and out-of-place `hess`: (evaluations, allocated bytes, result).
        function measure(n, ad)
            x = collect(range(0.1, 1.0; length = n))
            results = map((true, false)) do iip
                fi = OptimizationBase.instantiate_function(
                    OptimizationFunction{iip}(f, ad), x, ad, nothing; h = true
                )
                H = zeros(n, n)
                call = iip ? () -> fi.hess(H, x) : () -> (H = fi.hess(x))
                call()
                evals[] = 0
                bytes = @allocated call()
                (evals[], bytes, copy(H))
            end
            return results
        end
        n = 100
        # Neither the evaluations nor the allocation may grow with a copy of `x` per sample.
        for (count, bytes, H) in measure(n, AutoFiniteDiff())
            @test count < 3n^2
            @test bytes < 20_000_000
            @test H ≈ 2I rtol = rtol64 atol = rtol64
        end
        # With a fixed step one sample per entry remains once the rows are shared.
        fixed = AutoFiniteDiff(; relstep = 0.0, absstep = 1.0e-4)
        for (count, bytes, H) in measure(n, fixed)
            @test count < n^2
            @test bytes < 20_000_000
            @test H ≈ 2I rtol = rtol64 atol = rtol64
        end
        for (count, bytes, H) in measure(4n, AutoFiniteDiff())
            @test count < 3 * (4n)^2
            @test bytes < 100_000_000
            @test H ≈ 2I rtol = rtol64 atol = rtol64
        end
    end

    @testset "dual p through out-of-place fgh" begin
        f(x, p) = p[1] * x[1]^2 + p[2] * x[1] * x[2]
        x, p = [1.0, 2.0], [5.0, 7.0]
        ad = AutoFiniteDiff()
        for with_hess in (false, true)
            fi = OptimizationBase.instantiate_function(
                OptimizationFunction{false}(f, ad), x, ad, p; h = with_hess, fgh = true
            )
            J = ForwardDiff.jacobian(q -> vec(fi.fgh(x, q)[3]), p)
            @test J ≈ [2 0; 0 1; 0 1; 0 0] rtol = rtol64
            @test ForwardDiff.jacobian(q -> fi.fgh(x, q)[2], p) ≈ [2 2; 0 1] rtol = 1.0e-6
            if with_hess
                @test ForwardDiff.jacobian(q -> vec(fi.hess(x, q)), p) == J
            end
        end
    end
end
