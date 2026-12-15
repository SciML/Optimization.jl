using OptimizationBase
using SafeTestsets, Test

@testset "OptimizationBase.jl" begin
    include("matrixvalued.jl")
    include("solver_missing_error_messages.jl")
    include("lag_h_sigma_zero_test.jl")
    include("second_order_warning_test.jl")
    include("solve_internals_test.jl")
    include("cons_bounds_safety_test.jl")
    include("lazy_cons_expr_test.jl")
    @safetestset "state saving" include("state_saving_test.jl")
    @safetestset "despecialize" include("despecialize_tests.jl")
end
