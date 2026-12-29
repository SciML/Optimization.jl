# In-place `lag_h` built through DifferentiationInterface, against ForwardDiff. Enzyme reaches
# this path as `SecondOrder(Enzyme, Enzyme)` (reverse over reverse) and `AutoSparse(Enzyme)`;
# the ForwardDiff backends are controls.
include(joinpath(@__DIR__, "..", "despecialize_common.jl"))
using Enzyme
using ADTypes: ADTypes, AutoSparse
using DifferentiationInterface: SecondOrder
using SparseArrays: SparseMatrixCSC, nonzeros, sparse
using OffsetArrays: OffsetArray
using SparseConnectivityTracer: TracerLocalSparsityDetector

const ENZYME_REVERSE = AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))

# What `lag_h` fills into a vector: dense backends the lower triangle row by row, sparse ones
# the stored upper-triangle entries column by column. These agree when, as for the Rosenbrock
# problem below, every entry of the Hessian is stored.
packed(H) = [H[i, j] for i in axes(H, 1) for j in 1:i]

# The coordinates of `lag_h`'s vector form, as solvers read them from `lag_hess_prototype`:
# those of `lag_hess_structure` for a sparse prototype, the lower triangle row by row otherwise.
function vector_coordinates(fi, n)
    S = fi.lag_hess_prototype
    S isa SparseMatrixCSC && return collect(zip(OptimizationBase.lag_hess_structure(S)...))
    return [(i, j) for i in 1:n for j in 1:i]
end
lag_hess_output(fi, n) = fi.lag_hess_prototype isa SparseMatrixCSC ?
    similar(fi.lag_hess_prototype, Float64) : zeros(n, n)

function check_rosenbrock(ad)
    of = OptimizationFunction{true}(rosenbrock, ad; cons = rosenbrock_cons!)
    fi = OptimizationBase.instantiate_function(of, copy(X0), ad, P0, 2; lag_h = true)
    for (x, σ, μ) in ((X0, Σ, Μ), (X0, 2.5, -Μ), (X0, Σ, Μ), (zeros(2), Σ, Μ), (X0, 0.0, Μ))
        expected = reference_derivatives(; x, σ, μ).lag_h
        H = fill(NaN, 2, 2)
        fi.lag_h(H, x, σ, μ)
        @test H ≈ expected
        h = fill(NaN, 3)
        fi.lag_h(h, x, σ, μ)
        @test h ≈ packed(expected)
    end

    # The constraints see the `p` passed to `lag_h`, like the objective, also at σ = 0.
    p = RosenbrockParams(2.0, 50.0)
    for σ in (Σ, 0.0)
        expected = reference_derivatives(p; σ).lag_h
        H = fill(NaN, 2, 2)
        fi.lag_h(H, X0, σ, Μ, p)
        @test H ≈ expected
        h = fill(NaN, 3)
        fi.lag_h(h, X0, σ, Μ, p)
        @test h ≈ packed(expected)
    end
    return nothing
end

# A `p` that adds an entry to the sparse Lagrangian Hessian pattern is rejected: its coloring
# and the coordinates of the vector form are those of the pattern at the construction `p`.
function check_pattern_growth(ad)
    obj(x, p) = x[1]^2 + 2x[2]^2
    cons!(res, x, p) = (res[1] = p ? x[1] * x[2] : x[1]^2; nothing)
    of = OptimizationFunction{true}(obj, ad; cons = cons!)
    x = [0.3, 0.7]
    fi = OptimizationBase.instantiate_function(of, copy(x), ad, false, 1; lag_h = true)
    H = similar(fi.lag_hess_prototype, Float64)
    fill!(nonzeros(H), NaN)
    h = fill(NaN, length(first(OptimizationBase.lag_hess_structure(fi.lag_hess_prototype))))
    @test_throws ArgumentError fi.lag_h(H, x, 1.0, [3.0], true)
    @test_throws ArgumentError fi.lag_h(h, x, 1.0, [3.0], true)
    @test all(isnan, nonzeros(H)) && all(isnan, h)
    # a `p` with the same pattern is fine
    fi.lag_h(H, x, 1.0, [3.0], false)
    @test H ≈ [8 0; 0 4]
    # a mutable `p` is checked when a different object is passed
    cons_ref!(res, x, p) = (res[1] = p[] ? x[1] * x[2] : x[1]^2; nothing)
    of_ref = OptimizationFunction{true}(obj, ad; cons = cons_ref!)
    p_ref = Ref(false)
    fi_ref = OptimizationBase.instantiate_function(of_ref, copy(x), ad, p_ref, 1; lag_h = true)
    H_ref = similar(fi_ref.lag_hess_prototype, Float64)
    fi_ref.lag_h(H_ref, x, 1.0, [3.0], p_ref)
    @test H_ref ≈ [8 0; 0 4]
    @test_throws ArgumentError fi_ref.lag_h(H_ref, x, 1.0, [3.0], Ref(true))

    # instantiated at `p = true`, the off-diagonal entry is in the pattern
    fi = OptimizationBase.instantiate_function(of, copy(x), ad, true, 1; lag_h = true)
    S = fi.lag_hess_prototype
    H = similar(S, Float64)
    fi.lag_h(H, x, 1.0, [3.0])
    @test H ≈ [2 3; 3 4]
    h = zeros(length(first(OptimizationBase.lag_hess_structure(S))))
    fi.lag_h(h, x, 1.0, [3.0])
    @test h ≈ [[2 3; 3 4][i, j] for (i, j) in zip(OptimizationBase.lag_hess_structure(S)...)]
    return nothing
end

# A constraint with weight zero is left out of the Lagrangian rather than multiplied by zero, so
# that its infinite derivative at θ, here of √x₂ at 0, does not make the Hessian NaN with a
# forward-mode backend. (A reverse pass still multiplies the zero adjoint by it; Enzyme's rule
# for `sqrt` happens to give a finite Hessian here either way, so it would not test this.)
# The out-of-place constraints have an abstract element type, which `dot` accepted.
function check_zero_weight(ad)
    obj(x, p) = x[1]^2 + 2x[2]^2
    cons!(res, x, p) = (res[1] = p[1] * x[1]^2; res[2] = sqrt(x[2]); nothing)
    of = OptimizationFunction{true}(obj, ad; cons = cons!)
    fi = OptimizationBase.instantiate_function(of, [0.5, 0.5], ad, [1.0], 2; lag_h = true)
    x = [0.5, 0.0]
    λ = [1.0, 0.0]
    coords = vector_coordinates(fi, 2)
    for σ in (0.0, 1.0), p in (nothing, [2.0])
        expected = σ * [2 0; 0 4] + [2 * something(p, [1.0])[1] 0; 0 0]
        H = lag_hess_output(fi, 2)
        h = fill(NaN, length(coords))
        if p === nothing
            fi.lag_h(H, x, σ, λ)
            fi.lag_h(h, x, σ, λ)
        else
            fi.lag_h(H, x, σ, λ, p)
            fi.lag_h(h, x, σ, λ, p)
        end
        @test Matrix(H) ≈ expected
        @test h ≈ [expected[i, j] for (i, j) in coords]
    end
    cons_any(x, p) = Any[p[1] * x[1]^2, sqrt(x[2])]
    of_oop = OptimizationFunction{false}(obj, ad; cons = cons_any)
    fi_oop = OptimizationBase.instantiate_function(of_oop, [0.5, 0.5], ad, [1.0], 2; lag_h = true)
    for σ in (0.0, 1.0)
        @test Matrix(fi_oop.lag_h(x, σ, λ)) ≈ σ * [2 0; 0 4] + [2 0; 0 0]
    end
    return nothing
end

# The vector form of a sparse `lag_h` writes the upper triangle in CSC order, which here differs
# from row order: (1, 3) comes after (2, 2). A dense prototype, from a known pattern given as a
# dense matrix, gets the dense lower triangle row by row, with its zero (3, 2) entry. The
# Hessian entries are distinct.
function check_packing_order(ad)
    obj(x, p) = log(x[1]) + p[2] * x[3]^2
    function cons!(res, x, p)
        res[1] = p[1] * x[1]^2 + x[1] * x[2]
        res[2] = x[2]^3 + x[1] * x[3]
        return nothing
    end
    x = [0.5, 0.7, 0.3]
    p = [1.0, 1.0]
    σ = 2.0
    λ = [3.0, -0.5]
    of = OptimizationFunction{true}(obj, ad; cons = cons!)
    fi = OptimizationBase.instantiate_function(of, copy(x), ad, p, 2; lag_h = true)
    # [-8 + 6, 3, -0.5 * 6 * 0.7, -0.5, 2 * 2] at (1, 1), (1, 2), (2, 2), (1, 3), (3, 3)
    expected = if fi.lag_hess_prototype isa SparseMatrixCSC
        @test collect(zip(OptimizationBase.lag_hess_structure(fi.lag_hess_prototype)...)) ==
            [(1, 1), (1, 2), (2, 2), (1, 3), (3, 3)]
        [-2.0, 3.0, -2.1, -0.5, 4.0]
    else
        [-2.0, 3.0, -2.1, -0.5, 0.0, 4.0]
    end
    h = fill(NaN, length(expected))
    fi.lag_h(h, x, σ, λ)
    @test h ≈ expected
    h = fill(NaN, length(expected))
    fi.lag_h(h, x, σ, λ, p)
    @test h ≈ expected
    return nothing
end

# A larger problem with a sparse Lagrangian Hessian and constraints written as a loop.
function check_clnlbeam(ad, N)
    h = 1 / N
    objective(x, p) = sum(
        0.5 * h * (x[2N + 2 + i + 1]^2 + x[2N + 2 + i]^2) +
            175 * h * (cos(x[i + 1]) + cos(x[i])) for i in 1:N
    )
    function constraints!(res, x, p)
        for i in 1:N
            res[i] = x[N + 1 + i + 1] - x[N + 1 + i] - 0.5 * h * (sin(x[i + 1]) + sin(x[i]))
            res[N + i] = x[i + 1] - x[i] - 0.5 * h * (x[2N + 2 + i + 1] + x[2N + 2 + i])
        end
        return nothing
    end

    x = collect(range(0.05; step = 0.01, length = 3(N + 1)))
    μ = collect(range(0.25; step = 0.05, length = 2N))
    σ = 0.7
    function lagrangian(θ)
        c = zeros(eltype(θ), 2N)
        constraints!(c, θ, nothing)
        return σ * objective(θ, nothing) + dot(μ, c)
    end
    expected = ForwardDiff.hessian(lagrangian, x)

    of = OptimizationFunction{true}(objective, ad; cons = constraints!)
    fi = OptimizationBase.instantiate_function(of, copy(x), ad, nothing, 2N; lag_h = true)
    H = zeros(length(x), length(x))
    fi.lag_h(H, x, σ, μ)
    @test H ≈ expected
    return nothing
end

# At σ = 0 the pattern check leaves out the objective, here undefined at `p = [-1.0]`. A known
# pattern may be dense or have non-`Bool` entries.
function check_pattern_check_inputs()
    obj(x, p) = log(p[1]) * x[1]^2 + x[2]^2
    cons!(res, x, p) = (res[1] = p[1] * x[1]^2; nothing)
    x = [0.3, 0.7]
    @testset "$name" for (name, ad) in (
            ("detected", AutoSparse(AutoForwardDiff())),
            (
                "known, dense Bool", AutoSparse(
                    AutoForwardDiff();
                    sparsity_detector = ADTypes.KnownHessianSparsityDetector(Bool[1 0; 0 1])
                ),
            ),
            (
                "known, sparse Int", AutoSparse(
                    AutoForwardDiff();
                    sparsity_detector = ADTypes.KnownHessianSparsityDetector(sparse([1 0; 0 1]))
                ),
            ),
        )
        of = OptimizationFunction{true}(obj, ad; cons = cons!)
        fi = OptimizationBase.instantiate_function(of, copy(x), ad, [1.0], 1; lag_h = true)
        H = similar(fi.lag_hess_prototype, Float64)
        fi.lag_h(H, x, 0.0, [3.0], [-1.0])
        @test H ≈ [-6 0; 0 0]
        fi.lag_h(H, x, 1.0, [3.0], [2.0])
        @test H ≈ [2log(2) + 12 0; 0 2]
        # the vector form follows the prototype, which a dense known pattern makes dense
        coords = vector_coordinates(fi, 2)
        @test coords == (name == "known, dense Bool" ? [(1, 1), (2, 1), (2, 2)] : [(1, 1), (2, 2)])
        h = fill(NaN, length(coords))
        fi.lag_h(h, x, 1.0, [3.0], [2.0])
        @test h ≈ [[2log(2) + 12 0; 0 2][i, j] for (i, j) in coords]
        h = fill(NaN, length(coords))
        fi.lag_h(h, x, 1.0, [3.0])
        @test h ≈ [[6 0; 0 2][i, j] for (i, j) in coords]
    end
    # a check at σ = 0 leaves out the objective, so σ ≠ 0 with the same `p` checks again
    obj_branch(x, p) = p[] ? x[1] * x[2] : x[1]^2
    ad = AutoSparse(AutoForwardDiff())
    cons_square!(res, x, p) = (res[1] = x[1]^2; nothing)
    of = OptimizationFunction{true}(obj_branch, ad; cons = cons_square!)
    fi = OptimizationBase.instantiate_function(of, copy(x), ad, Ref(false), 1; lag_h = true)
    H = similar(fi.lag_hess_prototype, Float64)
    p_true = Ref(true)
    fi.lag_h(H, x, 0.0, [3.0], p_true)
    @test_throws ArgumentError fi.lag_h(H, x, 1.0, [3.0], p_true)
    return nothing
end

backends = Tuple{String, Any}[
    ("ForwardDiff", AutoForwardDiff()),
    ("AutoSparse(ForwardDiff)", AutoSparse(AutoForwardDiff())),
]
# On Julia 1.10, Enzyme fails to compile these reverse-over-reverse Hessians
# (`EnzymeNoShadowError`, `EnzymeInternalError`).
if VERSION >= v"1.11.0-DEV.0"
    pushfirst!(
        backends,
        ("SecondOrder(Enzyme, Enzyme)", SecondOrder(ENZYME_REVERSE, ENZYME_REVERSE)),
        ("AutoSparse(Enzyme)", AutoSparse(ENZYME_REVERSE)),
    )
end

@testset "in-place Lagrangian Hessian through DifferentiationInterface" begin
    @testset "$name" for (name, ad) in backends
        check_rosenbrock(ad)
        check_clnlbeam(ad, 5)
        forward = ad isa AutoForwardDiff || (ad isa AutoSparse && ad.dense_ad isa AutoForwardDiff)
        forward && check_zero_weight(ad)
        ad isa AutoSparse && check_pattern_growth(ad)
        ad isa AutoSparse && check_packing_order(ad)
    end
    @testset "sparse pattern check inputs" check_pattern_check_inputs()
    @testset "packing order, known dense pattern" check_packing_order(
        AutoSparse(
            AutoForwardDiff();
            sparsity_detector = ADTypes.KnownHessianSparsityDetector(
                Bool[1 1 1; 1 1 0; 1 0 1]
            )
        )
    )
end

@testset "live parameter pattern and constraint axes" begin
    obj(x, p) = x[1]^2 + 2x[2]^2
    cons!(c, x, p) = (c[1] = p ? x[1] * x[2] : x[1]^2; nothing)
    cons(x, p) = [p ? x[1] * x[2] : x[1]^2]
    x = [0.3, 0.7]
    ad = AutoSparse(AutoForwardDiff())
    @testset "weights" begin
        for inplace in (true, false)
            of = inplace ? OptimizationFunction{true}(obj, ad; cons = cons!) :
                OptimizationFunction{false}(obj, ad; cons = cons)
            fi = OptimizationBase.instantiate_function(of, x, ad, false, 1; lag_h = true)
            if inplace
                H = similar(fi.lag_hess_prototype, Float64)
                h = zeros(length(first(OptimizationBase.lag_hess_structure(fi.lag_hess_prototype))))
                fi.lag_h(H, x, 1.0, [0.0], true)
                fi.lag_h(h, x, 1.0, [0.0], true)
                @test H ≈ [2 0; 0 4]
                @test h ≈ [2, 4]
                fill!(nonzeros(H), NaN)
                fill!(h, NaN)
                @test_throws ArgumentError fi.lag_h(H, x, 1.0, [3.0], true)
                @test_throws ArgumentError fi.lag_h(h, x, 1.0, [3.0], true)
                @test all(isnan, nonzeros(H)) && all(isnan, h)
                fi.lag_h(H, x, 1.0, [0.0], true)
                @test H ≈ [2 0; 0 4]
                fresh = OptimizationBase.instantiate_function(of, x, ad, false, 1; lag_h = true)
                @test_throws ArgumentError fresh.lag_h(H, x, 1.0, [3.0], true)
                fresh.lag_h(H, x, 1.0, [0.0], true)
                @test H ≈ [2 0; 0 4]
            else
                @test Matrix(fi.lag_h(x, 1.0, [0.0], true)) ≈ [2 0; 0 4]
                @test_throws ArgumentError fi.lag_h(x, 1.0, [3.0], true)
            end
        end
        function two_cons!(c, x, p)
            c[1] = x[2]^2
            c[2] = p ? x[1] * x[2] : x[1]^2
            return nothing
        end
        of = OptimizationFunction{true}(obj, ad; cons = two_cons!)
        fi = OptimizationBase.instantiate_function(of, x, ad, false, 2; lag_h = true)
        H = similar(fi.lag_hess_prototype, Float64)
        h = zeros(length(first(OptimizationBase.lag_hess_structure(fi.lag_hess_prototype))))
        fi.lag_h(H, x, 1.0, [3.0, 0.0], true)
        fi.lag_h(h, x, 1.0, [3.0, 0.0], true)
        @test H ≈ [2 0; 0 10]
        @test h ≈ [2, 10]
        fill!(nonzeros(H), NaN)
        fill!(h, NaN)
        @test_throws ArgumentError fi.lag_h(H, x, 1.0, [3.0, 2.0], true)
        @test_throws ArgumentError fi.lag_h(h, x, 1.0, [3.0, 2.0], true)
        @test all(isnan, nonzeros(H)) && all(isnan, h)
    end
    @testset "local detector" begin
        local_ad = AutoSparse(AutoForwardDiff(); sparsity_detector = TracerLocalSparsityDetector())
        objective(x, p) = log(x[1] - p) + x[2]^2
        constraint!(c, x, p) = (c[1] = x[2]^2; nothing)
        of = OptimizationFunction{true}(objective, local_ad; cons = constraint!)
        fi = OptimizationBase.instantiate_function(of, [1.0, 0.7], local_ad, 0.0, 1; lag_h = true)
        H = similar(fi.lag_hess_prototype, Float64)
        h = zeros(length(first(OptimizationBase.lag_hess_structure(fi.lag_hess_prototype))))
        fi.lag_h(H, [3.0, 0.7], 1.0, [3.0], 2.0)
        fi.lag_h(h, [3.0, 0.7], 1.0, [3.0], 2.0)
        @test H ≈ [-1 0; 0 8]
        @test h ≈ [-1, 8]

        branch_obj(x, p) = (x[1] > 2 ? x[1] * x[2] : x[1]^2) + x[2]^2
        branch_of = OptimizationFunction{true}(branch_obj, local_ad; cons = constraint!)
        branch = OptimizationBase.instantiate_function(branch_of, [1.0, 0.7], local_ad, 0.0, 1; lag_h = true)
        B = similar(branch.lag_hess_prototype, Float64)
        b = zeros(length(first(OptimizationBase.lag_hess_structure(branch.lag_hess_prototype))))
        branch.lag_h(B, [1.0, 0.7], 1.0, [3.0], 1.0)
        fill!(nonzeros(B), NaN)
        fill!(b, NaN)
        @test_throws ArgumentError branch.lag_h(B, [3.0, 0.7], 1.0, [3.0], 1.0)
        @test_throws ArgumentError branch.lag_h(b, [3.0, 0.7], 1.0, [3.0], 1.0)
        @test all(isnan, nonzeros(B)) && all(isnan, b)
    end
    @testset "offset constraints" begin
        constraints(x, p) = OffsetArray([x[1]^2, x[2]^2], 0:1)
        for backend in (AutoForwardDiff(), AutoSparse(AutoForwardDiff()))
            of = OptimizationFunction{false}(obj, backend; cons = constraints)
            fi = OptimizationBase.instantiate_function(of, x, backend, false, 2; lag_h = true)
            @test Matrix(fi.lag_h(x, 1.0, [3.0, 2.0])) ≈ [8 0; 0 8]
            @test Matrix(fi.lag_h(x, 1.0, [3.0, 0.0])) ≈ [8 0; 0 4]
        end
        @test_throws DimensionMismatch OptimizationBase._weighted_constraints([0.0], OffsetArray([1.0, 2.0], 0:1))
    end
end
