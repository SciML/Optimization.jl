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

function overwrite_workspace(x, p, buffer)
    if p.params_last
        buffer[1] = x[1]
        p.buffer[1] = p.target
        selected = p.select_capture ? buffer : p.buffer
        return abs2(x[1] - selected[1]) + abs2(x[2])
    else
        p.buffer[1] = p.target
        buffer[1] = x[1]
        selected = p.select_capture ? buffer : p.buffer
        return abs2(p.target - selected[1]) + abs2(x[2])
    end
end

function sampled_objective(table, workspace)
    return EnzymeWorkspace(workspace) do x, p, scratch
        residual = x[1] - table[p.index]
        if scratch !== nothing
            scratch[1] = residual
            residual = p.use_workspace ? scratch[1] : x[1] - table[p.index]
        end
        return abs2(residual) + abs2(x[2])
    end
end

function sampled_bytes(derivative, gradient, x, p)
    derivative(gradient, x, p)
    return @allocated derivative(gradient, x, p)
end

struct SampledParameters{D}
    data::D
    buffer::Vector{Float64}
    reset::Bool

    function SampledParameters(data::D, buffer; reset = false) where {D}
        length(buffer) == 1 || throw(ArgumentError("expected a one-entry buffer"))
        return new{D}(data, buffer, reset)
    end
end

sampled_table(data::Vector) = data
sampled_table(data::NamedTuple) = only(data.tables)

function sampled_parameter_loss(x, p, scratch)
    scratch[1] = x[1] - sampled_table(p.data)[end]
    if p.reset
        p.buffer[1] = 0.5
    end
    return abs2(p.buffer[1]) + abs2(x[2])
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

    @testset "Read-only targets, $spec, $mode" for spec in (FullSpecialize, AutoDespecialize),
            mode in (nothing, Enzyme.Reverse, Enzyme.set_runtime_activity(Enzyme.Reverse))
        selector_ad = AutoEnzyme(; function_annotation = Enzyme.Duplicated, mode)
        captured_target = [7.0, -2.0]
        reads = Ref(0)
        function objective(x, p)
            reads[] += 1
            target = p.captured ? captured_target : p.target
            return sum(abs2, x .- target)
        end
        of = OptimizationFunction{true, spec}(objective, selector_ad)
        for captured in (false, true)
            p = (; captured, target = [-2.0, 1.0])
            target = captured ? captured_target : p.target
            f, params = OptimizationBase.despecialize(of, p)
            fi = OptimizationBase.instantiate_function(f, x, selector_ad, params; g = true, fg = true)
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

    @testset "Objective and parameter aliases, $mode, declared=$declared" for mode in (
                nothing, Enzyme.Reverse, Enzyme.set_runtime_activity(Enzyme.Reverse),
            ), declared in (false, true)
        ad = declared ? AutoEnzyme(; mode) : AutoEnzyme(; function_annotation = Enzyme.Duplicated, mode)
        workspace = zeros(1)
        objective = if declared
            EnzymeWorkspace(overwrite_workspace, workspace)
        else
            (x, p) -> overwrite_workspace(x, p, workspace)
        end
        f = OptimizationFunction{true}(objective, ad)
        grad = similar(x)
        for params_last in (false, true), select_capture in (false, true), shared in (false, true)
            p = (; params_last, select_capture, target = 7.0, buffer = shared ? workspace : zeros(1))
            fi = OptimizationBase.instantiate_function(f, x, ad, p; g = true, fg = true)
            uses_x_and_target = shared || (select_capture != params_last)
            expected_grad = uses_x_and_target ? [-10.0, -6.0] : [0.0, -6.0]
            expected_value = uses_x_and_target ? 34.0 : 9.0
            fi.grad(grad, x)
            @test grad == expected_grad
            @test fi.fg(grad, x) == expected_value
            @test grad == expected_grad
            @test workspace[1] == (shared && params_last ? 7.0 : 2.0)
            @test p.buffer[1] == (shared && !params_last ? 2.0 : 7.0)
            if shared
                sol = solve(OptimizationProblem(f, copy(x), p), LBFGSB(); maxiters = 20)
                @test sol.u ≈ [7.0, 0.0]
                @test abs(sol.objective) < 1.0e-16
            end
        end
    end

    @testset "Declared workspace with replaced storage and read-only selection" begin
        state = Ref((buffer = zeros(2),))
        table = [7.0, -2.0]
        visits = Ref(0)
        objective = EnzymeWorkspace(state) do x, p, state
            visits[] += 1
            if p.replace
                state[] = (; buffer = 2 .* x)
            end
            target = p.use_workspace ? state[].buffer : table
            return sum(abs2, x .- target)
        end
        p = (; replace = true, use_workspace = true)
        ad = AutoEnzyme(; function_annotation = Duplicated)
        f = OptimizationFunction{true}(objective, ad)
        fi = OptimizationBase.instantiate_function(f, x, ad, p; g = true, fg = true)
        grad = similar(x)
        @test fi.fg(grad, x) == 13.0
        @test grad == [4.0, -6.0]
        @test state[].buffer == [4.0, -6.0]
        @test visits[] == 1
        fi.grad(grad, x, (; replace = false, use_workspace = true))
        @test grad == [-4.0, 6.0]
        @test visits[] == 2
        @test fi.fg(grad, x, (; replace = false, use_workspace = false)) == 26.0
        @test grad == [-10.0, -2.0]
        @test table == [7.0, -2.0]
        @test visits[] == 3
    end

    @testset "Sampled read-only data, workspace=$writable" for writable in (false, true)
        ad = AutoEnzyme(; function_annotation = Duplicated)
        grad = similar(x)
        weights = [2.0, 1.0]
        cons!(out, x, p) = (out[1] = sum(weights .* abs2.(x)); nothing)
        allocations = Int[]
        for n in (512, 65_536, 4_194_304)
            p = (; index = n, use_workspace = writable)
            objective = sampled_objective(fill(1.5, n), writable ? zeros(1) : nothing)
            f = OptimizationFunction{true}(objective, ad; cons = cons!)
            fi = OptimizationBase.instantiate_function(f, x, ad, p, 1; g = true, fg = true, cons_j = true)
            @test (@inferred fi.fg(grad, x, p)) == 9.25
            @test grad == [1.0, -6.0]
            @test (@inferred fi.grad(grad, x, p)) === nothing
            @test grad == [1.0, -6.0]
            jac = zeros(1, 2)
            fi.cons_j(jac, x, p)
            @test jac == [8.0 -6.0]
            push!(allocations, sampled_bytes(fi.fg, grad, x, p))
        end
        @test maximum(allocations) <= 8192
    end

    @testset "Concurrent calls with shared read-only captures" begin
        objective = sampled_objective([1.5, 3.5], nothing)
        ad = AutoEnzyme(; mode = Enzyme.Reverse)
        p = (; index = 1, use_workspace = false)
        f = OptimizationFunction{true}(objective, ad)
        fi = OptimizationBase.instantiate_function(f, x, ad, p; fg = true)
        tasks = map((1, 2)) do index
            Threads.@spawn begin
                grad = similar(x)
                value = fi.fg(grad, x, (; index, use_workspace = false))
                return value, grad
            end
        end
        @test fetch.(tasks) == ((9.25, [1.0, -6.0]), (11.25, [-3.0, -6.0]))
    end

    @testset "Read-only parameters, nested=$nested" for nested in (false, true)
        ad = AutoEnzyme(; function_annotation = Duplicated)
        weight = [2.0]
        objective = if nested
            (x, p) -> abs2(weight[1] * x[1] - p.data[1][end]) + abs2(x[2])
        else
            (x, p) -> abs2(weight[1] * x[1] - p[end]) + abs2(x[2])
        end
        f = OptimizationFunction{true}(objective, ad)
        grad = similar(x)
        for n in (512, 4_194_304)
            table = fill(1.5, n)
            p = nested ? (; data = (table,)) : table
            fi = OptimizationBase.instantiate_function(f, x, ad, p; g = true, fg = true)
            @test fi.fg(grad, x, p) == 15.25
            @test grad == [10.0, -6.0]
            fi.grad(grad, x, p)
            @test grad == [10.0, -6.0]
            @test sampled_bytes(fi.fg, grad, x, p) <= 8192
        end
    end

    @testset "Custom parameters, mode=$mode, declared=$declared, nested=$nested" for mode in (
                nothing, Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Reverse,
            ), declared in (false, true), nested in (false, true)
        ad = declared ? AutoEnzyme(; mode) : AutoEnzyme(; mode, function_annotation = Duplicated)
        workspace = zeros(1)
        objective = if declared
            EnzymeWorkspace(sampled_parameter_loss, workspace)
        else
            (x, p) -> sampled_parameter_loss(x, p, workspace)
        end
        f = OptimizationFunction{true}(objective, ad)
        gradient = similar(x)
        for n in (mode === Enzyme.Reverse ? (512,) : (512, 4_194_304))
            table = fill(1.5, n)
            data = nested ? (; tables = (table,), label = :sample) : table
            detached = [0.5]
            p = SampledParameters(data, workspace)
            fi = OptimizationBase.instantiate_function(f, x, ad, p; g = true, fg = true)
            for (buffer, reset) in ((workspace, false), (detached, false), (workspace, true), (workspace, false))
                params = SampledParameters(data, buffer; reset)
                expected = buffer === workspace && !reset ? [1.0, -6.0] : [0.0, -6.0]
                fi.grad(gradient, x, params)
                @test gradient == expected
                @test fi.fg(gradient, x, params) == 9.25
                @test gradient == expected
                @test workspace == detached == [0.5]
                if mode !== Enzyme.Reverse
                    @test sampled_bytes(fi.grad, gradient, x, params) <= 8192
                    @test sampled_bytes(fi.fg, gradient, x, params) <= 8192
                end
            end
            @test all(==(1.5), table)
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
