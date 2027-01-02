using SafeTestsets, Test

@testset "OptimizationBase AD" begin
    include("enzyme_lagrangian_hessian.jl")
    include("enzyme_oop_hessian_products.jl")
    @safetestset "Enzyme objective annotation" include("enzyme_objective_annotation.jl")
    @safetestset "Lagrangian Hessian of the Zygote and Enzyme extensions" include(
        "extension_lagrangian_hessian.jl"
    )
    @safetestset "despecialize: Enzyme" include("despecialize_enzyme.jl")
    @safetestset "despecialize: fallbacks" include("despecialize_fallbacks.jl")
    @safetestset "unused preparations" include("unused_preparations.jl")
    @safetestset "sparse gradient preparation reuse" include("sparse_gradient_preparation.jl")
    include("adtests.jl")
    include("dual_tolerant_tests.jl")
    @safetestset "Structural analysis with parameters" include("structural_analysis_parameters.jl")
    include("cvxtest.jl")
end
