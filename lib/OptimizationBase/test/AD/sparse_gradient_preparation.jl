using OptimizationBase, ForwardDiff, Test
import OptimizationBase.DifferentiationInterface as DI
import OptimizationBase.ADTypes: AbstractADType

struct CountedSparseGradientObjective <: Function
    preparations::Base.RefValue{Int}
end
(f::CountedSparseGradientObjective)(x, p) = sum(abs2, x .- p)

function DI.prepare_gradient(
        f::CountedSparseGradientObjective, backend::AbstractADType, x,
        contexts::Vararg{DI.Context, N}; kwargs...
    ) where {N}
    f.preparations[] += 1
    return invoke(
        DI.prepare_gradient, Tuple{Any, AbstractADType, Any, Vararg{DI.Context}},
        f, backend, x, contexts...; kwargs...
    )
end

@testset "Sparse gradient preparation reuse" begin
    x = [1.0, 2.0]
    p = [3.0, 4.0]
    ad = AutoSparse(AutoForwardDiff())
    for g in (false, true)
        objective = CountedSparseGradientObjective(Ref(0))
        f = OptimizationFunction{true}(objective, ad)
        inst = OptimizationBase.instantiate_function(f, x, ad, p, 0; g, fg = true)
        @test objective.preparations[] == 1
        G = similar(x)
        @test inst.fg(G, x) ≈ 8.0
        @test G ≈ [-4.0, -4.0]
        @test inst.fg(G, x, [2.0, 3.0]) ≈ 2.0
        @test G ≈ [-2.0, -2.0]
        if g
            inst.grad(G, x)
            @test G ≈ [-4.0, -4.0]
        end
    end
end
