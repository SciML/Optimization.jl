using ADTypes: AutoEnzyme, AutoForwardDiff, AutoSparse, KnownJacobianSparsityDetector
using Enzyme: Enzyme
using ForwardDiff: ForwardDiff
using OptimizationBase: OptimizationBase, OptimizationFunction, TracerSparsityDetector
using SparseArrays: findnz, sparse, SparseMatrixCSC
using Symbolics: SymbolicsSparsityDetector
using Test: @test, @testset

struct SparseEnzymeConstraint{C}
    a::C
    b::C
end

function (c::SparseEnzymeConstraint)(y, x, p)
    y[1] = p[1] * c.a[1] * x[1] + c.b[1] * x[2]^2
    if length(y) == 2
        y[2] = x[3]^2
    end
    return nothing
end

@testset "Sparse in-place constraint Jacobian" begin
    objective(x, p) = sum(abs2, x)
    cons = SparseEnzymeConstraint(Dict(1 => 2.0), Dict(1 => 3.0))
    x = [0.5, 0.75, 0.25]
    p = [5.0]
    @testset "$m constraint rows" for m in (1, 2)
        pattern = m == 1 ? sparse([true true false]) : sparse([true true false; false false true])
        expected_jac(x, p) = m == 1 ?
            [2 * p[1] 6 * x[2] 0] : [2 * p[1] 6 * x[2] 0; 0 0 2 * x[3]]
        @testset "$backend with $detector" for (backend, detector) in (
                (AutoEnzyme(), TracerSparsityDetector()),
                (AutoEnzyme(), KnownJacobianSparsityDetector(pattern)),
                (AutoEnzyme(), SymbolicsSparsityDetector()),
                (AutoEnzyme(; mode = Enzyme.Reverse), TracerSparsityDetector()),
                (AutoEnzyme(; function_annotation = Enzyme.Const), TracerSparsityDetector()),
                (AutoForwardDiff(), TracerSparsityDetector()),
            )
            ad = AutoSparse(backend; sparsity_detector = detector)
            f = OptimizationFunction(objective, ad; cons)
            instantiated = OptimizationBase.instantiate_function(f, x, ad, p, m; cons_j = true)
            proto = instantiated.cons_jac_prototype
            @test proto isa SparseMatrixCSC
            @test size(proto) == size(pattern)
            @test findnz(proto)[1:2] == findnz(pattern)[1:2]

            J = similar(proto, eltype(x))
            returned = instantiated.cons_j(J, x)
            @test Matrix(J) ≈ expected_jac(x, p)
            @test m == 1 ? returned == vec(J) : returned === J

            for (point, params) in ((x, [3.0]), (Float32.(x), Float32[4]), (x, Float32[2]), (x, p))
                buf = similar(proto, promote_type(eltype(point), eltype(params)))
                instantiated.cons_j(buf, point, params)
                @test Matrix(buf) ≈ expected_jac(point, params)
            end

            y = zeros(m)
            instantiated.cons(y, x, [3.0])
            @test y ≈ (m == 1 ? [4.6875] : [4.6875, 0.0625])
        end
    end
end

@testset "Accumulating in-place constraint" begin
    function cons!(y, x, p)
        y[1] += p[1] * x[1] + x[2]^2
        y[2] += x[3]^2
        return nothing
    end

    pattern = sparse([true true false; false false true])
    for detector in (TracerSparsityDetector(), KnownJacobianSparsityDetector(pattern))
        x = [0.5, 0.75, 0.25]
        p = [5.0]
        ad = AutoSparse(AutoEnzyme(; mode = Enzyme.Forward); sparsity_detector = detector)
        f = OptimizationFunction((x, p) -> sum(abs2, x), ad; cons = cons!)
        jac = OptimizationBase.instantiate_function(f, x, ad, p, 2; cons_j = true)
        product_only = OptimizationBase.instantiate_function(f, x, ad, p, 2; cons_vjp = true)
        for iteration in 1:2
            if iteration == 2
                x[2] = 2.0
                p[1] = 3.0
            end
            expected = [p[1] 2x[2] 0.0; 0.0 0.0 2x[3]]
            J = similar(jac.cons_jac_prototype, eltype(x))
            jac.cons_j(J, x, p)
            @test Matrix(J) ≈ expected

            vjp = zeros(3)
            product_only.cons_vjp(vjp, x, [2.0, 1.0])
            @test vjp ≈ expected' * [2.0, 1.0]
        end
    end
end
