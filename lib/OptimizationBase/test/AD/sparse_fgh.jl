using ADTypes: AutoForwardDiff, AutoSparse
using OptimizationBase: OptimizationFunction, instantiate_function
using SparseArrays: SparseMatrixCSC, spdiagm
using Test
import ForwardDiff

@testset "Generated sparse fgh" begin
    ad = AutoSparse(AutoForwardDiff())
    objective(x, p) = only(p) * sum(abs2, x)

    for n in (1, 3), h in (false, true), iip in (true, false)
        x = Float64.(1:n)
        f = OptimizationFunction{iip}(objective, ad)
        instantiated = instantiate_function(f, x, ad, [2.0], 0; h, fgh = true)
        @test (instantiated.hess !== nothing) == h
        @test instantiated.hess_prototype isa SparseMatrixCSC
        @test size(instantiated.hess_prototype) == (n, n)

        for (params, scale) in (((), 2.0), (([3.0],), 3.0))
            if iip
                gradient = fill(NaN, n)
                hessian = spdiagm(0 => fill(NaN, n))
                value = instantiated.fgh(gradient, hessian, x, params...)
            else
                value, gradient, hessian = instantiated.fgh(x, params...)
            end
            @test value ≈ scale * sum(abs2, x)
            @test gradient ≈ (2 * scale) .* x
            @test hessian isa SparseMatrixCSC
            @test hessian ≈ spdiagm(0 => fill(2 * scale, n))
        end
    end
end
