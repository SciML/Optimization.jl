using OptimizationBase, OptimizationBase
using SciMLBase: solve, OptimizationFunction, OptimizationProblem
using OptimizationSophia
using Lux, MLUtils, Random, ComponentArrays
using SciMLSensitivity
using Test
using Zygote
using OrdinaryDiffEqTsit5
import SciMLBase

function dudt_(u, p, t)
    return ann(u, p, st)[1] .* u
end

function newtons_cooling(du, u, p, t)
    temp = u[1]
    k, temp_m = p
    du[1] = dT = -k * (temp - temp_m)
    return dT
end

function true_sol(du, u, p, t)
    true_p = [log(2) / 8.0, 100.0]
    return newtons_cooling(du, u, true_p, t)
end

function callback(state, l) #callback function to observe training
    display(l)
    return l < 1.0e-2
end

function predict_adjoint(fullp, time_batch)
    return Array(solve(prob, Tsit5(), p = fullp, saveat = time_batch))
end

function loss_adjoint(fullp, p)
    (batch, time_batch) = p
    pred = predict_adjoint(fullp, time_batch)
    return sum(abs2, batch .- pred)
end

u0 = Float32[200.0]
datasize = 30
tspan = (0.0f0, 1.5f0)
Random.seed!(0)
rng = Random.default_rng()

ann = Lux.Chain(Lux.Dense(1, 8, tanh), Lux.Dense(8, 1, tanh))
pp, st = Lux.setup(rng, ann)
pp = ComponentArray(pp)

prob = ODEProblem{false}(dudt_, u0, tspan, pp)

t = range(tspan[1], tspan[2], length = datasize)
true_prob = ODEProblem(true_sol, u0, tspan)
ode_data = Array(solve(true_prob, Tsit5(), saveat = t))

k = 10
train_loader = MLUtils.DataLoader((ode_data, t), batchsize = k)

l1 = loss_adjoint(pp, (train_loader.data[1], train_loader.data[2]))[1]

optfun = OptimizationFunction(
    loss_adjoint,
    OptimizationBase.AutoZygote()
)
optprob = OptimizationProblem(optfun, pp, train_loader)

res1 = solve(
    optprob,
    OptimizationSophia.Sophia(); callback,
    maxiters = 2000
)
@test 10res1.objective < l1

# Test Sophia with ComponentArrays + Enzyme (shadow generation fix)
using ComponentArrays
x0_comp = ComponentVector(a = 0.0, b = 0.0)
rosenbrock_comp(x, p = nothing) = (1 - x.a)^2 + 100 * (x.b - x.a^2)^2

optf_sophia = OptimizationFunction(rosenbrock_comp, AutoEnzyme())
prob_sophia = OptimizationProblem(optf_sophia, x0_comp)
res_sophia = solve(prob_sophia, OptimizationSophia.Sophia(η = 0.01, k = 5), maxiters = 50)
@test res_sophia.objective < rosenbrock_comp(x0_comp)  # Test optimization progress
@test res_sophia.retcode == SciMLBase.ReturnCode.Success

# Default callback must be a stable const so init with/without kwargs share a cache type.
@testset "DEFAULT_CALLBACK type stability across kwargs" begin
    rb(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
    optf = OptimizationFunction(rb, OptimizationBase.AutoForwardDiff())
    prob = OptimizationProblem(optf, zeros(2), [1.0, 100.0])
    @test typeof(OptimizationBase.init(prob, Sophia())) ==
        typeof(OptimizationBase.init(prob, Sophia(); maxiters = 100))
end

@testset "Callback returning true halts the solve" begin
    rb(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
    optf = OptimizationFunction(rb, OptimizationBase.AutoForwardDiff())
    prob = OptimizationProblem(optf, zeros(2), [1.0, 100.0])
    counter = Ref(0)
    halting_callback = (st, l...) -> (counter[] += 1; counter[] >= 5)
    sol = solve(
        prob, Sophia(η = 0.01, k = 5);
        callback = halting_callback, maxiters = 50
    )
    @test counter[] == 5
    @test sol.retcode == SciMLBase.ReturnCode.Terminated
    counter2 = Ref(0)
    keep_going = (st, l...) -> (counter2[] += 1; false)
    sol2 = solve(
        prob, Sophia(η = 0.01, k = 5);
        callback = keep_going, maxiters = 10
    )
    @test counter2[] == 10
    @test sol2.retcode == SciMLBase.ReturnCode.Success
end

@testset "User-supplied derivatives without AD" begin
    # With no AD backend and no `fg`, the solver evaluates the objective itself and must
    # pass the parameters to it.
    loss(u, p) = sum(abs2, u .- p)
    grad!(G, u, p) = (G .= 2 .* (u .- p))
    hv!(H, u, v, p) = (H .= 2 .* v)
    x0, p = zeros(2), [1.0, 2.0]
    optf = OptimizationFunction(loss; grad = grad!, hv = hv!)
    sol = solve(OptimizationProblem(optf, x0, p), OptimizationSophia.Sophia(η = 0.1), maxiters = 100)
    @test sol.retcode == SciMLBase.ReturnCode.Success
    @test sol.objective < loss(x0, p)
end
