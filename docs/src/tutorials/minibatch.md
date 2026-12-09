# Data Iterators and Minibatching

With a minibatch-aware solver such as `Optimisers.Adam`, pass an
`MLUtils.DataLoader` as the third argument to `OptimizationProblem`. This is
normally the problem parameter `p`; when it is a data loader, the objective
`loss(u, batch)` receives one batch at a time instead of the full loader.
The first argument `u` still contains the parameters being optimized.

The objective's second argument has the same structure as an element yielded by
the loader. For example, a loader over one array yields a batch array, and a
loader over `(inputs, targets)` yields a tuple `(input_batch, target_batch)`.
`DataLoader` batches arrays along their last dimension, so each column of an
input matrix represents one observation.

## A simple minibatch fit

The example below takes one optimization step per batch and visits the loader
`epochs` times. With four observations and a batch size of two,
`length(loader)` is two. For Optimisers.jl, `maxiters = epochs * length(loader)`
is equivalent to specifying `epochs`; if you provide both, they must agree.
See the [Optimisers.jl page](@ref optimisers) for installation and usage.

```@example minibatch_fit
using OptimizationBase, OptimizationOptimisers, MLUtils, ForwardDiff, ADTypes

inputs = [1.0, 2.0, 3.0, 4.0]
targets = 2 .* inputs
loader = DataLoader((inputs, targets); batchsize = 2)

function loss(u, batch)
    input_batch, target_batch = batch
    return sum(abs2, only(u) .* input_batch .- target_batch) / length(target_batch)
end

optfun = OptimizationFunction(loss, AutoForwardDiff())
prob = OptimizationProblem(optfun, [0.0], loader)
sol = solve(prob, Optimisers.Adam(0.05); epochs = 100, save_best = false)
sol.u
```

Here `save_best = false` keeps the final iterate, rather than selecting an
earlier iterate based on a loss measured on just one batch.

## Minibatching an ODE fit

The same pattern applies when the objective solves an ODE. Here each batch
contains observed temperatures and their corresponding time points.

```@example minibatch

using Lux, OptimizationBase, OptimizationOptimisers, OrdinaryDiffEq, SciMLSensitivity, MLUtils,
    Random, ComponentArrays, ADTypes, Zygote

function newtons_cooling(du, u, p, t)
    temp = u[1]
    k, temp_m = p
    du[1] = dT = -k * (temp - temp_m)
    return
end

function true_sol(du, u, p, t)
    true_p = [log(2) / 8.0, 100.0]
    return newtons_cooling(du, u, true_p, t)
end

model = Chain(Dense(1, 32, tanh), Dense(32, 1))
ps, st = Lux.setup(Random.default_rng(), model)
ps_ca = ComponentArray(ps)
smodel = StatefulLuxLayer{true}(model, nothing, st)

dudt_(u, p, t) = smodel(u, p) .* u

function callback(state, l) #callback function to observe training
    display(l)
    return false
end

u0 = Float32[200.0]
datasize = 30
tspan = (0.0f0, 1.5f0)

t = range(tspan[1], tspan[2], length = datasize)
true_prob = ODEProblem(true_sol, u0, tspan)
ode_data = Array(solve(true_prob, Tsit5(), saveat = t))

prob = ODEProblem{false}(dudt_, u0, tspan, ps_ca)

function predict_adjoint(fullp, time_batch)
    return Array(solve(prob, Tsit5(), p = fullp, saveat = time_batch))
end

function loss_adjoint(fullp, data)
    batch, time_batch = data
    pred = predict_adjoint(fullp, time_batch)
    return sum(abs2, batch .- pred)
end

k = 10
# Pass the data for the batches as separate vectors wrapped in a tuple
train_loader = MLUtils.DataLoader((ode_data, t), batchsize = k)

optfun = OptimizationFunction(loss_adjoint, ADTypes.AutoZygote())
optprob = OptimizationProblem(optfun, ps_ca, train_loader)
res1 = solve(optprob, Optimisers.Adam(0.05); callback, epochs = 1000)
```
