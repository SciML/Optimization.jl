"""
    StateSavingCallback(callback, save_state, save_every)

Wraps `callback` and saves `save_state(state)` every `save_every`-th call. Created by
[`OptimizationCache`](@ref) when `save_state` is given; see [`state_trajectory`](@ref).
"""
mutable struct StateSavingCallback{C, F}
    callback::C
    save_state::F
    save_every::Int
    trajectory::Vector{Any}
    ncalls::Int
end

function StateSavingCallback(callback, save_state, save_every::Integer)
    save_every >= 1 ||
        throw(ArgumentError("`save_every` must be a positive integer, got $save_every."))
    return StateSavingCallback(callback, save_state, Int(save_every), Any[], 0)
end

function (c::StateSavingCallback)(state, args...)
    c.ncalls += 1
    if (c.ncalls - 1) % c.save_every == 0
        push!(c.trajectory, _saved_copy(c.save_state(state)))
    end
    return c.callback(state, args...)
end

# Solvers mutate the arrays they pass in the state.
_saved_copy(x::AbstractArray) = copy(x)
_saved_copy(x) = x

_state_saving_callback(callback, ::Nothing, save_every) = callback
function _state_saving_callback(callback, save_state, save_every)
    return StateSavingCallback(callback, save_state, save_every)
end

_state_saver(callback::StateSavingCallback) = callback
_state_saver(callback::DespecializedCallback) = _state_saver(callback.callback)
_state_saver(callback) = nothing

_requests_state_saving(kwargs) = get(kwargs, :save_state, nothing) !== nothing

_saves_state(cache::OptimizationCache) = _state_saver(cache.callback) !== nothing
_saves_state(cache) = false

function _throw_state_saving_unsupported(alg)
    throw(IncompatibleOptimizerError("The algorithm $(typeof(alg)) does not support `save_state`. Remove the `save_state` keyword argument from the `solve` call, or save states in a `callback`."))
end

_reset_state_saving!(cache::SciMLBase.AbstractOptimizationCache) = nothing
function _reset_state_saving!(cache::OptimizationCache)
    saver = _state_saver(cache.callback)
    if saver !== nothing
        empty!(saver.trajectory)
        saver.ncalls = 0
    end
    return nothing
end

"""
    state_trajectory(sol::OptimizationSolution)
    state_trajectory(cache::AbstractOptimizationCache)

The values saved by `save_state` during the latest solve, or `nothing` if `save_state`
was not given.

```julia
sol = solve(prob, alg; save_state = state -> state.objective)
losses = state_trajectory(sol)
```
"""
state_trajectory(sol::SciMLBase.OptimizationSolution) = state_trajectory(sol.cache)
state_trajectory(cache::SciMLBase.AbstractOptimizationCache) = nothing
function state_trajectory(cache::OptimizationCache)
    saver = _state_saver(cache.callback)
    saver === nothing && return nothing
    return map(identity, saver.trajectory)
end
