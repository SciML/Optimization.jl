using ChainRulesCore, Enzyme, OptimizationBase, Test
using SciMLBase: AutoDespecialize, FullSpecialize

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
