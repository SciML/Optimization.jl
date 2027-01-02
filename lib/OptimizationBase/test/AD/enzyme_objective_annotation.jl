using ChainRulesCore, Enzyme, OptimizationBase, Test
using OptimizationLBFGSB: LBFGSB
using SciMLBase: AutoDespecialize, FullSpecialize, solve

struct WeightedObjective
    weights::Vector{Float64}
end
(f::WeightedObjective)(x, p) = sum(f.weights .* abs2.(x))

function aliased_workspace(input, output)
    return function (x, p)
        input .= p .* x
        return sum(abs2, output)
    end
end

@testset "Enzyme objective annotation" begin
    @test Base.get_extension(OptimizationBase, :OptimizationEnzymeExt) !== nothing
    x = [2.0, -3.0]
    backend = AutoEnzyme(; function_annotation = Enzyme.Duplicated)

    @testset "$annotation, $spec, $op" for annotation in (
                Enzyme.Duplicated, Enzyme.DuplicatedNoNeed, Enzyme.BatchDuplicated,
                Enzyme.BatchDuplicatedNoNeed,
            ), spec in (FullSpecialize, AutoDespecialize), op in (:grad, :fg)
        ad = AutoEnzyme(; function_annotation = annotation)
        state = Ref([1.0, -1.0])
        function objective(x, p)
            state[] .+= p .* x
            return sum(abs2, state[])
        end
        f = OptimizationFunction{true, spec}(objective, ad)
        f, p = OptimizationBase.despecialize(f, 2.0)
        fi = OptimizationBase.instantiate_function(
            f, x, ad, p; g = op === :grad, fg = op === :fg
        )
        grad = fill(NaN, length(x))
        for (params, expected_state) in ((2.0, [5.0, -7.0]), (3.0, [11.0, -16.0]))
            result = getproperty(fi, op)(grad, x, params)
            @test state[] == expected_state
            @test grad == 2 * params .* expected_state
            if op === :fg
                @test result == sum(abs2, expected_state)
            end
        end
    end

    @testset "Replacing captured storage" begin
        state = Ref((buffer = zeros(2),))
        function objective(x, p)
            state[] = p > 0 ? (buffer = p .* x,) : state[]
            return sum(abs2, state[].buffer)
        end
        f = OptimizationFunction{true}(objective, backend)
        fi = OptimizationBase.instantiate_function(f, x, backend, 2.0; g = true, fg = true)
        grad = fill(NaN, length(x))
        fi.grad(grad, x)
        @test grad == [16.0, -24.0]
        @test state[].buffer == [4.0, -6.0]
        @test fi.fg(grad, x, -1.0) == 52.0
        @test grad == zeros(2)
        @test state[].buffer == [4.0, -6.0]
    end

    @testset "Aliased objective workspace" begin
        x32 = Float32[2, -3]
        workspace = zeros(Float32, 2)
        f = OptimizationFunction{true}(aliased_workspace(workspace, workspace), backend)
        fi = OptimizationBase.instantiate_function(f, x32, backend, 2.0f0; g = true, fg = true)
        grad = zeros(Float32, 2)
        for p in (2.0f0, -3.0f0)
            fi.grad(grad, x32, p)
            @test grad == 2p^2 .* x32
            @test workspace == p .* x32
            @test fi.fg(grad, x32, p) == 13 * p^2
            @test grad == 2p^2 .* x32
            @test workspace == p .* x32
            @test x32 == Float32[2, -3]
        end
    end

    @testset "Read-only targets, $spec" for spec in (FullSpecialize, AutoDespecialize)
        captured_target = [7.0, -2.0]
        reads = Ref(0)
        function objective(x, p)
            reads[] += 1
            target = p.captured ? captured_target : p.target
            return sum(abs2, x .- target)
        end
        of = OptimizationFunction{true, spec}(objective, backend)
        for captured in (false, true)
            p = (; captured, target = [-2.0, 1.0])
            target = captured ? captured_target : p.target
            f, params = OptimizationBase.despecialize(of, p)
            fi = OptimizationBase.instantiate_function(f, x, backend, params; g = true, fg = true)
            grad = zeros(2)
            reads[] = 0
            @test fi.fg(grad, x) == sum(abs2, x .- target)
            @test grad == 2 .* (x .- target)
            @test reads[] == 1
            fi.grad(grad, x)
            @test grad == 2 .* (x .- target)
            @test reads[] == 2
            sol = solve(OptimizationProblem(of, copy(x), p), LBFGSB(); maxiters = 20)
            @test sol.u ≈ target
            @test abs(sol.objective) < 1.0e-16
        end
    end

    @testset "Concrete batch annotation: $annotation, $spec" for annotation in (
                BatchDuplicated{WeightedObjective, 2}, BatchDuplicatedNoNeed{WeightedObjective, 2},
            ), spec in (FullSpecialize, AutoDespecialize)
        ad = AutoEnzyme(; function_annotation = annotation)
        of = OptimizationFunction{true, spec}(WeightedObjective([2.0, 3.0]), ad)
        f, p = OptimizationBase.despecialize(of, nothing)
        fi = OptimizationBase.instantiate_function(f, x, ad, p; g = true, fg = true)
        grad = zeros(2)
        fi.grad(grad, x)
        @test grad == [8.0, -18.0]
        @test fi.fg(grad, x) == 35.0
        @test grad == [8.0, -18.0]
    end

    @testset "Stateless objective" begin
        objective(x, p) = (p * sum(abs2, x), x)
        for ad in (AutoEnzyme(), AutoEnzyme(; function_annotation = Enzyme.Const), backend)
            f = OptimizationFunction{true}(objective, ad)
            fi = OptimizationBase.instantiate_function(f, x, ad, 2.0; g = true, fg = true)
            grad = fill(NaN, length(x))
            fi.grad(grad, x)
            @test grad == 4 .* x
            @test fi.fg(grad, x) == 26.0
            @test grad == 4 .* x
        end
    end

    @testset "Supplied derivatives" begin
        objective(x, p) = p * sum(abs2, x)
        supplied_grad!(G, x, p) = fill!(G, p)
        supplied_fg!(G, x, p) = (fill!(G, -p); objective(x, p))
        for fg in (nothing, supplied_fg!)
            f = OptimizationFunction{true}(objective, backend; grad = supplied_grad!, fg)
            fi = OptimizationBase.instantiate_function(f, x, backend, 2.0; g = true, fg = true)
            grad = fill(NaN, length(x))
            fi.grad(grad, x, 3.0)
            @test grad == [3.0, 3.0]
            @test fi.fg(grad, x, 3.0) == 39.0
            @test grad == (fg === nothing ? [3.0, 3.0] : [-3.0, -3.0])
        end
    end
end
