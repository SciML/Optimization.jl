using OptimizationPRIMA, OptimizationBase, SciMLBase, Test

@noinline function solve_with_overridden_callback(live_callback)
    payload = zeros(1 << 20)
    weak_payload = WeakRef(payload)
    superseded = (state, loss) -> (push!(payload, loss); error("superseded callback ran"))
    f = OptimizationFunction((x, p) -> (x[1] - p[1])^2 + (x[2] + 1)^2)
    prob = OptimizationProblem(f, zeros(2), [2.0]; callback = superseded, maxiters = 1000)
    cache = OptimizationBase.init(prob, UOBYQA(); callback = live_callback)
    @test cache.callback === live_callback
    return OptimizationBase.solve!(cache), weak_payload
end

@testset "PRIMA retains the problem with the active callback" begin
    calls = Ref(0)
    live_callback = (state, loss) -> (calls[] += 1; false)
    sol, weak_payload = solve_with_overridden_callback(live_callback)
    @test calls[] > 0
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ [2.0, -1.0] atol = 1.0e-6
    @test sol.objective ≈ 0.0 atol = 1.0e-12

    GC.gc(true)
    @test weak_payload.value === nothing
    @test sol.cache.prob.kwargs[:callback] === live_callback
    @test sol.cache.prob.kwargs[:maxiters] == 1000
    @test sol.cache.prob.p == [2.0]
    @test sol.cache.prob.u0 == zeros(2)

    SciMLBase.reinit!(sol.cache; p = [4.0])
    reinitialized = OptimizationBase.solve!(sol.cache)
    @test reinitialized.u ≈ [4.0, -1.0] atol = 1.0e-6
    @test reinitialized.cache.p == [4.0]
    @test reinitialized.cache.prob.p == [2.0]
end
