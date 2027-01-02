module OptimizationEnzymeExt

import OptimizationBase, OptimizationBase.ArrayInterface
using OptimizationBase: EnzymeWorkspace, _despecialized_value
import SciMLBase: OptimizationFunction, unwrapped_f, unwrap_parameters
import SciMLBase
import OptimizationBase.LinearAlgebra: I
import OptimizationBase.ADTypes: AutoEnzyme
using Enzyme
using Core: Vararg
using ChainRulesCore

@inline function firstapply(f::F, θ, p, args...) where {F}
    res = f(θ, p, args...)
    return if isa(res, AbstractFloat)
        res
    else
        first(res)
    end
end

const DuplicatedObjective = Union{
    Duplicated, DuplicatedNoNeed, BatchDuplicated, BatchDuplicatedNoNeed,
}

parameter_shadow(::Val, seen, p) = Enzyme.make_zero(typeof(p), seen, p)
function parameter_shadow(::Val{true}, seen, p::Array{T}) where {T}
    isbitstype(T) || return Enzyme.make_zero(typeof(p), seen, p)
    # At runtime, a shadow equal to its primal marks the array as inactive.
    return get!(seen, p, p)::typeof(p)
end
function parameter_shadow(runtime::Val{true}, seen, p::Union{Tuple, NamedTuple})
    return map(value -> parameter_shadow(runtime, seen, value), p)
end
function parameter_shadow(::Val{true}, seen, p::T) where {T}
    if !isbitstype(T) && !ismutabletype(T)
        preserve_passive_arrays!(seen, IdDict{Any, Nothing}(), p)
    end
    return Enzyme.make_zero(T, seen, p)
end

# Seed Enzyme's identity map through immutable parameter fields. Enzyme still
# constructs the shadow, including any fields that already share a workspace shadow.
function preserve_passive_arrays!(seen, visited, p::T) where {T}
    (isbitstype(T) || ismutabletype(T) || haskey(seen, p) || haskey(visited, p)) &&
        return nothing
    visited[p] = nothing
    for i in 1:fieldcount(T)
        isdefined(p, i) && preserve_passive_arrays!(seen, visited, getfield(p, i))
    end
    return nothing
end
function preserve_passive_arrays!(seen, visited, p::Array{T}) where {T}
    isbitstype(T) && get!(seen, p, p)
    return nothing
end

annotate_objective(::Val, mode, f, p) = (Const(f), Const(p))
function annotate_objective(::Val{A}, mode, f::F, p::P) where {A <: DuplicatedObjective, F, P}
    # Use the same identity map for every argument that can share writable storage.
    seen = IdDict()
    df = Enzyme.make_zero(F, seen, f)
    df === f && return Const(f), Const(p)
    # Bits parameters cannot share mutable storage. Both derivatives use one lane.
    isbitstype(P) && return Duplicated(f, df), Const(p)
    dp = parameter_shadow(Val(Enzyme.runtime_activity(mode)), seen, p)
    return Duplicated(f, df), dp === p ? Const(p) : Duplicated(p, dp)
end

function objective_autodiff(mode, θ, bθ, f, p, annot)
    af, ap = annotate_objective(annot, mode, f, p)
    return Enzyme.autodiff(mode, Const(firstapply), Active, af, Duplicated(θ, bθ), ap)
end

workspace_annotation(annot) = annot
workspace_annotation(::Val{Nothing}) = Val(Duplicated)

function objective_autodiff(mode, θ, bθ, f::EnzymeWorkspace, p, annot)
    aw, ap = annotate_objective(workspace_annotation(annot), mode, f.workspace, p)
    return Enzyme.autodiff(
        mode, Const(firstapply), Active, Const(f.f), Duplicated(θ, bθ), ap, aw
    )
end

function inner_grad(mode::Mode, θ, bθ, f, p) where {Mode}
    Enzyme.autodiff(mode, Const(firstapply), Active, Const(f), Duplicated(θ, bθ), Const(p))
    return nothing
end

function inner_cons(x, fcons, p, num_cons::Int, i::Int)
    res = zeros(eltype(x), num_cons)
    fcons(res, x, p)
    return res[i]
end

function cons_f2(mode, x, dx, fcons, p, num_cons, i)
    Enzyme.autodiff_deferred(
        mode, Const(inner_cons), Active, Enzyme.Duplicated(x, dx),
        Const(fcons), Const(p), Const(num_cons), Const(i)
    )
    return nothing
end

function inner_cons_oop(x::Vector{T}, fcons, p, i::Int) where {T}
    return fcons(x, p)[i]
end

function cons_f2_oop(mode, x, dx, fcons, p, i)
    Enzyme.autodiff_deferred(
        mode, Const(inner_cons_oop), Active, Enzyme.Duplicated(x, dx),
        Const(fcons), Const(p), Const(i)
    )
    return nothing
end

# σ f(x, p) + Σᵢ λᵢ cᵢ(x, p), and Σᵢ λᵢ cᵢ(x, p) for σ = 0, where the objective is not
# evaluated, as it may be undefined at x. Enzyme needs one concrete return type, and the
# objective's may differ from the constraints', for example with a Float32 x and a Float64 p.
# In place, the caller picks one function before differentiating; out of place, the return
# type is fixed instead (see `lagrangian_oop`).
# The objective and constraints may be any callable. The type parameters make Julia
# specialize on them, so that Enzyme sees static calls.
function lagrangian(x, _f::F, cons::C, p, λ, σ) where {F, C}
    return σ * _f(x, p) + lagrangian_cons(x, cons, p, λ)
end

function lagrangian_cons(x, cons::C, p, λ) where {C}
    res = zeros(eltype(x), length(λ))
    cons(res, x, p)
    return lagrangian_constraints(λ, res)
end

# Out of place, one closure for both branches, with its return type fixed to `T`: a closure
# with only the constraint term, built from a vector the constraints return, trips Enzyme's
# static activity analysis on Julia 1.13 (`EnzymeRuntimeActivityError` on the returned array).
function lagrangian_oop(x, _f::F, cons::C, p, λ, σ, ::Type{T}) where {F, C, T}
    value = convert(T, lagrangian_constraints(λ, cons(x, p)))
    return iszero(σ) ? value : value + convert(T, σ * _f(x, p))
end

# Keep the constraint contraction in Julia for nested Enzyme differentiation.
function lagrangian_constraints(λ, res)
    value = zero(promote_type(eltype(λ), eltype(res)))
    for i in eachindex(λ, res)
        value += conj(λ[i]) * res[i]
    end
    return value
end

function lag_grad(mode, x, dx, f)
    Enzyme.make_zero!(dx)
    Enzyme.autodiff(mode, Const(f), Active, Enzyme.Duplicated(x, dx))
    return nothing
end

function set_runtime_activity2(
        a::Mode1, ::Enzyme.Mode{ABI, Err, RTA}
    ) where {Mode1, ABI, Err, RTA}
    return Enzyme.set_runtime_activity(a, RTA)
end
function_annotation(::Nothing) = Nothing
function_annotation(::AutoEnzyme{<:Any, A}) where {A} = A

const _HESSIAN_BATCH_CAP = 8

_hessian_batch_width(n) = min(max(n, 1), _HESSIAN_BATCH_CAP)

function lag_hessian!(θ, lag, fmode, rmode, vdθ, bθ, vdbθ, batch_width)
    for first_index in _batch_starts(vdθ, batch_width)
        vdθ_batch = _cache_batch(vdθ, first_index, batch_width)
        vdbθ_batch = _cache_batch(vdbθ, first_index, batch_width)
        Enzyme.make_zero!(bθ)
        Enzyme.make_zero!.(vdbθ_batch)
        Enzyme.autodiff(
            fmode,
            lag_grad,
            Const(rmode),
            Enzyme.BatchDuplicated(θ, vdθ_batch),
            Enzyme.BatchDuplicated(bθ, vdbθ_batch),
            Const(lag)
        )
    end
    return nothing
end

function _onehot_cache(x, batch_width)
    n = length(x)
    cache_length = cld(n, batch_width) * batch_width
    if ArrayInterface.fast_scalar_indexing(x)
        onehot = Enzyme.onehot(x)
        return ntuple(i -> i <= n ? onehot[i] : zero(x), cache_length)
    end
    indices = eachindex(x)
    return ntuple(cache_length) do i
        dx = zero(x)
        if i <= n
            ArrayInterface.allowed_setindex!(dx, one(eltype(dx)), indices[i])
        end
        dx
    end
end

_cache_batch(cache, first_index, ::Val{W}) where {W} =
    ntuple(i -> cache[first_index + i - 1], Val(W))

_batch_starts(cache, ::Val{W}) where {W} = firstindex(cache):W:lastindex(cache)

_valid_batch_width(n, first_index, ::Val{W}) where {W} = min(W, n - first_index + 1)

function _zero_cache!(x)
    fill!(x, zero(eltype(x)))
    return x
end

function _copy_hessian_row!(dest, src, transfer_cache)
    if transfer_cache === nothing
        copyto!(dest, src)
    else
        copyto!(transfer_cache, src)
        copyto!(dest, transfer_cache)
    end
    return nothing
end

# Function barriers: the closures in `instantiate_function` capture only the despecialized
# `f` and `p` and pass the unwrapped ones here, so Enzyme differentiates the concrete
# functions while the closure types stay problem-independent.

function grad_with_primal!(mode::Mode, θ, bθ, f, p, annot) where {Mode}
    return objective_autodiff(WithPrimal(mode), θ, bθ, f, p, annot)[2]
end

# Forward over reverse (`inner_grad`, `cons_f2`) for Hessians and Hessian-vector products.
function forward_over!(fmode, inner, rmode, x, dx, f, p, args...)
    Enzyme.autodiff(
        fmode, inner, Const(rmode), x, dx, Const(f), Const(p), map(Const, args)...
    )
    return nothing
end

# The `function_annotation` of the concrete constraint function, built behind the barrier.
annotate_cons(::Val{A}, fcons, shadows) where {A <: Enzyme.Const} = Enzyme.Const(fcons)
function annotate_cons(
        ::Val{A}, fcons, shadows
    ) where {A <: Union{Enzyme.Duplicated, Enzyme.BatchDuplicated}}
    foreach(Enzyme.make_zero!, shadows)
    return Enzyme.BatchDuplicated(fcons, shadows)
end
function annotate_cons(
        ::Val{A}, fcons, shadows
    ) where {A <: Union{Enzyme.DuplicatedNoNeed, Enzyme.BatchDuplicatedNoNeed}}
    foreach(Enzyme.make_zero!, shadows)
    return Enzyme.BatchDuplicatedNoNeed(fcons, shadows)
end
annotate_cons(::Val, fcons, shadows) = fcons

function cons_jacobian!(fmode, annot, fcons, shadows, y, Jaccache, θ, seeds, p)
    Enzyme.autodiff(
        fmode, annotate_cons(annot, fcons, shadows), BatchDuplicated(y, Jaccache),
        BatchDuplicated(θ, seeds), Const(p)
    )
    return nothing
end

# `dθ .= J' * dy` (reverse mode) and `dy .= J * dθ` (forward mode) of the constraints.
function cons_pullback!(rmode, fcons, y, dy, θ, dθ, p)
    Enzyme.autodiff(rmode, fcons, Const, Duplicated(y, dy), Duplicated(θ, dθ), Const(p))
    return nothing
end

function cons_pushforward!(fmode, fcons, y, dy, θ, dθ, p)
    Enzyme.autodiff(fmode, fcons, Duplicated(y, dy), Duplicated(θ, dθ), Const(p))
    return nothing
end

# At σ = 0 with every λᵢ = 0 the Lagrangian is identically zero. Differentiating the
# constraints would still multiply the zero adjoints by their derivatives, which gives NaN
# where a derivative is infinite, such as that of √x₂ at x₂ = 0, so write zeros instead.
function zero_lag_hessian!(vdbθ)
    foreach(Enzyme.make_zero!, vdbθ)
    return nothing
end

# The Lagrangian closure over the concrete functions is built behind the barrier, one closure
# per branch, so that each has a concrete return type.
function lagrangian_hessian!(θ, f, cons, p, μ, σ, fmode, rmode, vdθ, bθ, vdbθ, batch_width)
    iszero(σ) && all(iszero, μ) && return zero_lag_hessian!(vdbθ)
    if iszero(σ)
        lag_cons = x -> lagrangian_cons(x, cons, p, μ)
        return lag_hessian!(θ, lag_cons, fmode, rmode, vdθ, bθ, vdbθ, batch_width)
    end
    lag = x -> lagrangian(x, f, cons, p, μ, σ)
    return lag_hessian!(θ, lag, fmode, rmode, vdθ, bθ, vdbθ, batch_width)
end

function lagrangian_hessian_oop!(θ, f, cons, p, μ, σ, fmode, rmode, vdθ, bθ, vdbθ, batch_width)
    iszero(σ) && all(iszero, μ) && return zero_lag_hessian!(vdbθ)
    T = promote_type(eltype(θ), eltype(μ), typeof(σ))
    return lagrangian_hessian_oop!(
        θ, f, cons, p, μ, σ, T, fmode, rmode, vdθ, bθ, vdbθ, batch_width
    )
end

# `T` as a static parameter, so that the closure calls `lagrangian_oop` with a constant type.
function lagrangian_hessian_oop!(
        θ, f, cons, p, μ, σ, ::Type{T}, fmode, rmode, vdθ, bθ, vdbθ, batch_width
    ) where {T}
    lag = x -> lagrangian_oop(x, f, cons, p, μ, σ, T)
    return lag_hessian!(θ, lag, fmode, rmode, vdθ, bθ, vdbθ, batch_width)
end

_shadow_storage(::Nothing) = nothing
_shadow_storage(r::Base.RefValue) = r[]

function OptimizationBase.instantiate_function(
        f::OptimizationFunction{true}, x,
        adtype::AutoEnzyme, p, num_cons = 0;
        g = false, h = false, hv = false, fg = false, fgh = false,
        cons_j = false, cons_vjp = false, cons_jvp = false, cons_h = false,
        lag_h = false
    )
    rmode = if adtype.mode isa Nothing
        Enzyme.Reverse
    else
        set_runtime_activity2(Enzyme.Reverse, adtype.mode)
    end

    fmode = if adtype.mode isa Nothing
        Enzyme.Forward
    else
        set_runtime_activity2(Enzyme.Forward, adtype.mode)
    end

    func_annot = function_annotation(adtype)
    # A `Val` avoids a type-valued closure field during nested differentiation.
    annot = Val(func_annot)
    objective_rmode = if adtype.mode isa Nothing && (
            func_annot <: DuplicatedObjective ||
                (func_annot === Nothing && unwrapped_f(f.f) isa EnzymeWorkspace)
        )
        Enzyme.set_runtime_activity(rmode)
    else
        rmode
    end

    if g == true && f.grad === nothing
        function grad(res, θ, p = p)
            Enzyme.make_zero!(res)
            # Function barrier so that we don't capture f.f and Enzyme compiles against the underlying objective
            objective_autodiff(
                objective_rmode, θ, res, unwrapped_f(f.f), unwrap_parameters(p), annot
            )
            return nothing
        end
    elseif g == true
        grad = (G, θ, p = p) -> f.grad(G, θ, p)
    else
        grad = nothing
    end

    if fg == true && f.fg === nothing && f.grad !== nothing
        # A user-supplied gradient is authoritative; building an AD `fg!` off `f.f` would
        # silently discard it for every value+gradient evaluation.
        fg! = (res, θ, p = p) -> (f.grad(res, θ, p); f.f(θ, p))
    elseif fg == true && f.fg === nothing
        function fg!(res, θ, p = p)
            Enzyme.make_zero!(res)
            primal = grad_with_primal!(
                objective_rmode, θ, res, unwrapped_f(f.f), unwrap_parameters(p), annot
            )
            # The value comes back from a dynamic call when `f` is despecialized
            return OptimizationBase.despecializes(f) ? _despecialized_value(primal, θ) : primal
        end
    elseif fg == true
        fg! = (res, θ, p = p) -> f.fg(res, θ, p)
    else
        fg! = nothing
    end

    second_order_vdθ = if (h == true && f.hess === nothing) ||
            (fgh == true && f.fgh === nothing)
        _onehot_cache(x, _hessian_batch_width(length(x)))
    else
        nothing
    end
    second_order_vdbθ = if (fgh == true && f.fgh === nothing) ||
            (h == true && f.hess === nothing && f.hess_prototype === nothing)
        ntuple(_ -> zero(x), length(second_order_vdθ))
    else
        nothing
    end
    second_order_batch_width = Val(_hessian_batch_width(length(x)))

    if h == true && f.hess === nothing
        bθ = zero(x)
        vdbθ = if f.hess_prototype === nothing
            second_order_vdbθ
        else
            prototype_rows = eachrow(f.hess_prototype)
            ntuple(length(second_order_vdθ)) do i
                i <= length(x) ?
                    ArrayInterface.restructure(x, copy(prototype_rows[i])) : zero(x)
            end
        end
        hess_transfer_cache = ArrayInterface.fast_scalar_indexing(x) ? nothing : Vector{
                eltype(x),
            }(undef, length(x))

        function hess(res, θ, p = p)
            for first_index in _batch_starts(second_order_vdθ, second_order_batch_width)
                vdθ_batch = _cache_batch(
                    second_order_vdθ, first_index, second_order_batch_width
                )
                vdbθ_batch = _cache_batch(vdbθ, first_index, second_order_batch_width)
                _zero_cache!(bθ)
                for dbθ in vdbθ_batch
                    _zero_cache!(dbθ)
                end

                forward_over!(
                    fmode, inner_grad, rmode,
                    Enzyme.BatchDuplicated(θ, vdθ_batch),
                    Enzyme.BatchDuplicatedNoNeed(bθ, vdbθ_batch),
                    unwrapped_f(f.f), unwrap_parameters(p)
                )

                for lane in 1:_valid_batch_width(
                        length(θ), first_index, second_order_batch_width
                    )
                    i = first_index + lane - 1
                    _copy_hessian_row!(
                        @view(res[i, :]), vdbθ_batch[lane], hess_transfer_cache
                    )
                end
            end
            return
        end
    elseif h == true
        hess = (H, θ, p = p) -> f.hess(H, θ, p)
    else
        hess = nothing
    end

    if fgh == true && f.fgh === nothing
        fgh_transfer_cache = ArrayInterface.fast_scalar_indexing(x) ? nothing : Vector{
                eltype(x),
            }(undef, length(x))

        function fgh!(G, H, θ, p = p)
            for first_index in _batch_starts(second_order_vdθ, second_order_batch_width)
                vdθ_batch = _cache_batch(
                    second_order_vdθ, first_index, second_order_batch_width
                )
                vdbθ_batch = _cache_batch(
                    second_order_vdbθ, first_index, second_order_batch_width
                )
                _zero_cache!(G)
                for dbθ in vdbθ_batch
                    _zero_cache!(dbθ)
                end

                forward_over!(
                    fmode, inner_grad, rmode,
                    Enzyme.BatchDuplicated(θ, vdθ_batch),
                    Enzyme.BatchDuplicatedNoNeed(G, vdbθ_batch),
                    unwrapped_f(f.f), unwrap_parameters(p)
                )

                for lane in 1:_valid_batch_width(
                        length(θ), first_index, second_order_batch_width
                    )
                    i = first_index + lane - 1
                    _copy_hessian_row!(
                        @view(H[i, :]), vdbθ_batch[lane], fgh_transfer_cache
                    )
                end
            end
            return
        end
    elseif fgh == true
        fgh! = (G, H, θ, p = p) -> f.fgh(G, H, θ, p)
    else
        fgh! = nothing
    end

    if hv == true && f.hv === nothing
        function hv!(H, θ, v, p = p)
            dθ = zero(θ)
            Enzyme.make_zero!(H)
            return forward_over!(
                fmode, inner_grad, rmode, Duplicated(θ, v), Duplicated(dθ, H),
                unwrapped_f(f.f), unwrap_parameters(p)
            )
        end
    elseif hv == true
        hv! = (H, θ, v, p = p) -> f.hv(H, θ, v, p)
    else
        hv! = nothing
    end

    if f.cons === nothing
        cons = nothing
    else
        cons = (res, θ, p = p) -> f.cons(res, θ, p)
    end

    if cons !== nothing && cons_j == true && f.cons_j === nothing
        # if num_cons > length(x)
        seeds = Enzyme.onehot(x)
        Jaccache = Tuple(zeros(eltype(x), num_cons) for i in 1:length(x))
        y = zeros(eltype(x), num_cons)
        dup_annot = func_annot <: Union{
            Enzyme.Duplicated, Enzyme.BatchDuplicated,
            Enzyme.DuplicatedNoNeed, Enzyme.BatchDuplicatedNoNeed,
        }
        shadows = if !dup_annot
            nothing
        elseif OptimizationBase.despecializes(f)
            Ref{Any}(ntuple(_ -> make_zero(unwrapped_f(f.cons)), length(x)))
        else
            Ref(ntuple(_ -> make_zero(f.cons), length(x)))
        end

        # `let` to avoid capturing `Core.Box`es.
        cons_j! = let y = y, Jaccache = Jaccache, seeds = seeds, annot = annot,
                fmode = fmode, p = p
            function (J, θ, p = p)
                for jc in Jaccache
                    Enzyme.make_zero!(jc)
                end
                Enzyme.make_zero!(y)
                cons_jacobian!(
                    fmode, annot, unwrapped_f(f.cons), _shadow_storage(shadows), y, Jaccache, θ, seeds,
                    unwrap_parameters(p)
                )
                for i in eachindex(θ)
                    if J isa Vector
                        J[i] = Jaccache[i][1]
                    else
                        copyto!(@view(J[:, i]), Jaccache[i])
                    end
                end
                return
            end
        end
    elseif cons_j == true && cons !== nothing
        cons_j! = (J, θ, p = p) -> f.cons_j(J, θ, p)
    else
        cons_j! = nothing
    end

    # A requested product comes from the user's product, then the user's `cons_j`, then Enzyme
    # (see cons_products.jl in OptimizationBase).
    if cons_vjp == true && cons !== nothing && f.cons_vjp !== nothing
        cons_vjp! = (Jv, θ, σ) -> f.cons_vjp(Jv, θ, σ, p)
    elseif cons_vjp == true && cons !== nothing && f.cons_j !== nothing
        cons_vjp! = OptimizationBase._user_cons_vjp(f, x, p, num_cons)
    elseif cons_vjp == true && cons !== nothing
        cons_vjp_res = zeros(eltype(x), num_cons)
        # The reverse pass consumes the seed of the output, so `v` is copied first.
        cons_vjp_seed = zeros(eltype(x), num_cons)

        function cons_vjp!(res, θ, v)
            _check_cons_seed(cons_vjp_seed, v)
            Enzyme.make_zero!(res)
            Enzyme.make_zero!(cons_vjp_res)
            copyto!(cons_vjp_seed, v)

            cons_pullback!(
                rmode, unwrapped_f(f.cons), cons_vjp_res, cons_vjp_seed, θ, res,
                unwrap_parameters(p)
            )
            return
        end
    else
        cons_vjp! = nothing
    end

    if cons_jvp == true && cons !== nothing && f.cons_jvp !== nothing
        cons_jvp! = (Jv, θ, v) -> f.cons_jvp(Jv, θ, v, p)
    elseif cons_jvp == true && cons !== nothing && f.cons_j !== nothing
        cons_jvp! = OptimizationBase._user_cons_jvp(f, x, p, num_cons)
    elseif cons_jvp == true && cons !== nothing
        cons_jvp_res = zeros(eltype(x), num_cons)

        function cons_jvp!(res, θ, v)
            Enzyme.make_zero!(res)
            Enzyme.make_zero!(cons_jvp_res)

            cons_pushforward!(
                fmode, unwrapped_f(f.cons), cons_jvp_res, res, θ, v, unwrap_parameters(p)
            )
            return
        end
    else
        cons_jvp! = nothing
    end

    if cons !== nothing && cons_h == true && f.cons_h === nothing
        cons_vdθ = Tuple((Array(r) for r in eachrow(I(length(x)) * one(eltype(x)))))
        cons_bθ = zeros(eltype(x), length(x))
        cons_vdbθ = Tuple(zeros(eltype(x), length(x)) for i in eachindex(x))

        function cons_h!(res, θ)
            for i in 1:num_cons
                Enzyme.make_zero!(cons_bθ)
                Enzyme.make_zero!.(cons_vdbθ)
                forward_over!(
                    fmode, cons_f2, rmode,
                    Enzyme.BatchDuplicated(θ, cons_vdθ),
                    Enzyme.BatchDuplicated(cons_bθ, cons_vdbθ),
                    unwrapped_f(f.cons), unwrap_parameters(p), num_cons, i
                )

                for j in eachindex(θ)
                    res[i][j, :] .= cons_vdbθ[j]
                end
            end
            return
        end
    elseif cons !== nothing && cons_h == true
        cons_h! = (res, θ) -> f.cons_h(res, θ, p)
    else
        cons_h! = nothing
    end

    if lag_h == true && f.lag_h === nothing && cons !== nothing
        lag_batch_width = _hessian_batch_width(length(x))
        lag_vdθ = _onehot_cache(x, lag_batch_width)
        lag_bθ = zeros(eltype(x), length(x))
        lag_batch_width_value = Val(lag_batch_width)

        if f.hess_prototype === nothing
            lag_vdbθ = ntuple(_ -> zeros(eltype(x), length(x)), length(lag_vdθ))
        else
            #useless right now, looks like there is no way to tell Enzyme the sparsity pattern?
            prototype_rows = eachrow(f.hess_prototype)
            lag_vdbθ = ntuple(length(lag_vdθ)) do i
                i <= length(x) ? copy(prototype_rows[i]) : zeros(eltype(x), length(x))
            end
        end

        function fill_lag_hessian!(θ, σ, μ, p)
            lagrangian_hessian!(
                θ, unwrapped_f(f.f), unwrapped_f(f.cons), unwrap_parameters(p), μ, σ,
                fmode, rmode, lag_vdθ, lag_bθ, lag_vdbθ, lag_batch_width_value
            )
            return nothing
        end

        function lag_h!(h, θ, σ, μ, p = p)
            fill_lag_hessian!(θ, σ, μ, p)
            k = 0

            for i in eachindex(θ)
                vec_lagv = lag_vdbθ[i]
                h[(k + 1):(k + i)] .= @view(vec_lagv[1:i])
                k += i
            end
            return
        end

        function lag_h!(H::AbstractMatrix, θ, σ, μ, p = p)
            Enzyme.make_zero!(H)
            fill_lag_hessian!(θ, σ, μ, p)

            for i in eachindex(θ)
                vec_lagv = lag_vdbθ[i]
                H[i, 1:i] .= @view(vec_lagv[1:i])
                H[1:i, i] .= @view(vec_lagv[1:i])
            end
            return
        end
    elseif lag_h == true && cons !== nothing
        lag_h! = (res, θ, σ, μ, p = p) -> f.lag_h(res, θ, σ, μ, p)
    else
        lag_h! = nothing
    end

    return OptimizationFunction{true}(
        f.f, adtype;
        grad, fg = fg!, fgh = fgh!,
        hess, hv = hv!,
        cons, cons_j = cons_j!,
        cons_jvp = cons_jvp!, cons_vjp = cons_vjp!,
        cons_h = cons_h!,
        f.hess_prototype,
        f.cons_jac_prototype,
        f.cons_hess_prototype,
        lag_h = lag_h!,
        f.lag_hess_prototype,
        f.sys,
        f.expr,
        f.cons_expr
    )
end

function OptimizationBase.instantiate_function(
        f::OptimizationFunction{true},
        cache::OptimizationBase.ReInitCache,
        adtype::AutoEnzyme,
        num_cons = 0; kwargs...
    )
    p = cache.p
    x = cache.u0

    return OptimizationBase.instantiate_function(f, x, adtype, p, num_cons; kwargs...)
end

# A constraint VJP takes one seed entry per constraint.
function _check_cons_seed(seed, v)
    length(v) == length(seed) || throw(
        DimensionMismatch(
            lazy"the constraint VJP seed has length $(length(v)), expected one entry per constraint ($(length(seed)))"
        )
    )
    return nothing
end

# In-place form of an out-of-place constraint function, so that Enzyme differentiates into an
# output buffer: reverse mode seeds it, and forward mode gives its tangent. A constraint that
# returns a constant, such as `p`, then has a zero tangent instead of an alias of the constant.
function _oop_cons!(res, cons, θ, p)
    copyto!(res, cons(θ, p))
    return nothing
end

function OptimizationBase.instantiate_function(
        f::OptimizationFunction{false}, x,
        adtype::AutoEnzyme, p, num_cons = 0;
        g = false, h = false, hv = false, fg = false, fgh = false,
        cons_j = false, cons_vjp = false, cons_jvp = false, cons_h = false,
        lag_h = false
    )
    rmode = if adtype.mode isa Nothing
        Enzyme.Reverse
    else
        set_runtime_activity2(Enzyme.Reverse, adtype.mode)
    end

    fmode = if adtype.mode isa Nothing
        Enzyme.Forward
    else
        set_runtime_activity2(Enzyme.Forward, adtype.mode)
    end

    if g == true && f.grad === nothing
        res = zeros(eltype(x), size(x))
        function grad(θ, p = p)
            Enzyme.make_zero!(res)
            Enzyme.autodiff(
                rmode,
                Const(firstapply),
                Active,
                Const(f.f),
                Enzyme.Duplicated(θ, res),
                Const(p)
            )
            return res
        end
    elseif g == true
        grad = (θ, p = p) -> f.grad(θ, p)
    else
        grad = nothing
    end

    if fg == true && f.fg === nothing && f.grad !== nothing
        # A user-supplied gradient is authoritative; see the in-place path above.
        fg! = (θ, p = p) -> (f.f(θ, p), f.grad(θ, p))
    elseif fg == true && f.fg === nothing
        res_fg = zeros(eltype(x), size(x))
        function fg!(θ, p = p)
            Enzyme.make_zero!(res_fg)
            y = Enzyme.autodiff(
                WithPrimal(rmode),
                Const(firstapply),
                Active,
                Const(f.f),
                Enzyme.Duplicated(θ, res_fg),
                Const(p)
            )[2]
            return y, res_fg
        end
    elseif fg == true
        fg! = (θ, p = p) -> f.fg(θ, p)
    else
        fg! = nothing
    end

    if h == true && f.hess === nothing
        batch_width = _hessian_batch_width(length(x))
        vdθ = _onehot_cache(x, batch_width)
        bθ = zeros(eltype(x), length(x))
        vdbθ = ntuple(_ -> zeros(eltype(x), length(x)), length(vdθ))
        batch_width_value = Val(batch_width)

        function hess(θ, p = p)
            local H = Matrix{eltype(θ)}(undef, length(θ), length(θ))
            for first_index in _batch_starts(vdθ, batch_width_value)
                vdθ_batch = _cache_batch(vdθ, first_index, batch_width_value)
                vdbθ_batch = _cache_batch(vdbθ, first_index, batch_width_value)
                Enzyme.make_zero!(bθ)
                Enzyme.make_zero!.(vdbθ_batch)

                Enzyme.autodiff(
                    fmode,
                    inner_grad,
                    Const(rmode),
                    Enzyme.BatchDuplicated(θ, vdθ_batch),
                    Enzyme.BatchDuplicated(bθ, vdbθ_batch),
                    Const(f.f),
                    Const(p)
                )

                for lane in 1:_valid_batch_width(
                        length(θ), first_index, batch_width_value
                    )
                    H[first_index + lane - 1, :] .= vdbθ_batch[lane]
                end
            end
            return H
        end
    elseif h == true
        hess = (θ, p = p) -> f.hess(θ, p)
    else
        hess = nothing
    end

    if fgh == true && f.fgh === nothing
        batch_width_fgh = _hessian_batch_width(length(x))
        vdθ_fgh = _onehot_cache(x, batch_width_fgh)
        vdbθ_fgh = ntuple(_ -> zeros(eltype(x), length(x)), length(vdθ_fgh))
        G_fgh = zeros(eltype(x), length(x))
        H_fgh = zeros(eltype(x), length(x), length(x))
        batch_width_value_fgh = Val(batch_width_fgh)

        function fgh!(θ, p = p)
            Enzyme.make_zero!(H_fgh)
            for first_index in _batch_starts(vdθ_fgh, batch_width_value_fgh)
                vdθ_batch = _cache_batch(vdθ_fgh, first_index, batch_width_value_fgh)
                vdbθ_batch = _cache_batch(
                    vdbθ_fgh, first_index, batch_width_value_fgh
                )
                Enzyme.make_zero!(G_fgh)
                Enzyme.make_zero!.(vdbθ_batch)

                Enzyme.autodiff(
                    fmode,
                    inner_grad,
                    Const(rmode),
                    Enzyme.BatchDuplicated(θ, vdθ_batch),
                    Enzyme.BatchDuplicatedNoNeed(G_fgh, vdbθ_batch),
                    Const(f.f),
                    Const(p)
                )

                for lane in 1:_valid_batch_width(
                        length(θ), first_index, batch_width_value_fgh
                    )
                    H_fgh[first_index + lane - 1, :] .= vdbθ_batch[lane]
                end
            end
            return G_fgh, H_fgh
        end
    elseif fgh == true
        fgh! = (θ, p = p) -> f.fgh(θ, p)
    else
        fgh! = nothing
    end

    if hv == true && f.hv === nothing
        H = zero(x)
        function hv!(θ, v, p = p)
            dθ = zero(θ)
            Enzyme.make_zero!(H)
            Enzyme.autodiff(
                fmode,
                inner_grad,
                Const(rmode),
                Duplicated(θ, v),
                Duplicated(dθ, H),
                Const(f.f),
                Const(p)
            )
            return H
        end
    elseif hv == true
        hv! = (θ, v, p = p) -> f.hv(θ, v, p)
    else
        hv! = f.hv
    end

    if f.cons === nothing
        cons = nothing
    else
        function cons(θ)
            return f.cons(θ, p)
        end
    end

    if cons_j == true && cons !== nothing && f.cons_j === nothing
        seeds = Enzyme.onehot(x)
        Jaccache = Tuple(zeros(eltype(x), num_cons) for i in 1:length(x))

        function cons_j!(θ)
            for i in eachindex(Jaccache)
                Enzyme.make_zero!(Jaccache[i])
            end
            Jaccache,
                y = Enzyme.autodiff(
                WithPrimal(fmode), f.cons, Duplicated,
                BatchDuplicated(θ, seeds), Const(p)
            )
            if size(y, 1) == 1
                return reduce(vcat, Jaccache)
            else
                return reduce(hcat, Jaccache)
            end
        end
    elseif cons_j == true && cons !== nothing
        cons_j! = (θ) -> f.cons_j(θ, p)
    else
        cons_j! = nothing
    end

    # A requested product comes from the user's product, then the user's `cons_j`, then Enzyme
    # (see cons_products.jl in OptimizationBase).
    if cons_vjp == true && cons !== nothing && f.cons_vjp !== nothing
        cons_vjp! = (θ, v) -> f.cons_vjp(θ, v, p)
    elseif cons_vjp == true && cons !== nothing && f.cons_j !== nothing
        cons_vjp! = OptimizationBase._user_cons_vjp(f, x, p, num_cons)
    elseif cons_vjp == true && cons !== nothing
        # The shadow of `θ` matches its type, which `Duplicated` requires (e.g. a `ComponentVector`).
        res_vjp = Enzyme.make_zero(x)
        cons_vjp_res = zeros(eltype(x), num_cons)
        # Reverse mode consumes (zeroes) the output seed, so seed a copy of `v`.
        cons_vjp_seed = zeros(eltype(x), num_cons)

        function cons_vjp!(θ, v)
            _check_cons_seed(cons_vjp_seed, v)
            Enzyme.make_zero!(res_vjp)
            Enzyme.make_zero!(cons_vjp_res)
            copyto!(cons_vjp_seed, v)

            Enzyme.autodiff(
                rmode,
                Const(_oop_cons!),
                Const,
                Duplicated(cons_vjp_res, cons_vjp_seed),
                Const(f.cons),
                Duplicated(θ, res_vjp),
                Const(p)
            )
            return copy(res_vjp)
        end
    else
        cons_vjp! = nothing
    end

    if cons_jvp == true && cons !== nothing && f.cons_jvp !== nothing
        cons_jvp! = (θ, v) -> f.cons_jvp(θ, v, p)
    elseif cons_jvp == true && cons !== nothing && f.cons_j !== nothing
        cons_jvp! = OptimizationBase._user_cons_jvp(f, x, p, num_cons)
    elseif cons_jvp == true && cons !== nothing
        cons_jvp_res = zeros(eltype(x), num_cons)
        cons_jvp_tangent = zeros(eltype(x), num_cons)

        function cons_jvp!(θ, v)
            Enzyme.make_zero!(cons_jvp_tangent)
            Enzyme.autodiff(
                fmode,
                Const(_oop_cons!),
                Const,
                Duplicated(cons_jvp_res, cons_jvp_tangent),
                Const(f.cons),
                Duplicated(θ, v),
                Const(p)
            )
            return copy(cons_jvp_tangent)
        end
    else
        cons_jvp! = nothing
    end

    if cons_h == true && cons !== nothing && f.cons_h === nothing
        cons_vdθ = Tuple((Array(r) for r in eachrow(I(length(x)) * one(eltype(x)))))
        cons_bθ = zeros(eltype(x), length(x))
        cons_vdbθ = Tuple(zeros(eltype(x), length(x)) for i in eachindex(x))

        function cons_h!(θ)
            return map(1:num_cons) do i
                Enzyme.make_zero!(cons_bθ)
                Enzyme.make_zero!.(cons_vdbθ)
                Enzyme.autodiff(
                    fmode,
                    cons_f2_oop,
                    Const(rmode),
                    Enzyme.BatchDuplicated(θ, cons_vdθ),
                    Enzyme.BatchDuplicated(cons_bθ, cons_vdbθ),
                    Const(f.cons),
                    Const(p),
                    Const(i)
                )

                return reduce(hcat, cons_vdbθ)
            end
        end
    elseif cons_h == true && cons !== nothing
        cons_h! = (θ) -> f.cons_h(θ, p)
    else
        cons_h! = nothing
    end

    if lag_h == true && f.lag_h === nothing && cons !== nothing
        lag_batch_width = _hessian_batch_width(length(x))
        lag_vdθ = _onehot_cache(x, lag_batch_width)
        lag_bθ = zeros(eltype(x), length(x))
        lag_batch_width_value = Val(lag_batch_width)
        if f.hess_prototype === nothing
            lag_vdbθ = ntuple(_ -> zeros(eltype(x), length(x)), length(lag_vdθ))
        else
            prototype_rows = eachrow(f.hess_prototype)
            lag_vdbθ = ntuple(length(lag_vdθ)) do i
                i <= length(x) ? copy(prototype_rows[i]) : zeros(eltype(x), length(x))
            end
        end

        function lag_h!(θ, σ, μ, p = p)
            lagrangian_hessian_oop!(
                θ, f.f, f.cons, p, μ, σ, fmode, rmode, lag_vdθ, lag_bθ, lag_vdbθ,
                lag_batch_width_value
            )

            H = Matrix{eltype(θ)}(undef, length(θ), length(θ))
            fill!(H, zero(eltype(θ)))
            for i in eachindex(θ)
                vec_lagv = lag_vdbθ[i]
                H[i, 1:i] .= @view(vec_lagv[1:i])
                H[1:i, i] .= @view(vec_lagv[1:i])
            end
            return H
        end
    elseif lag_h == true && cons !== nothing
        lag_h! = (θ, σ, μ, p = p) -> f.lag_h(θ, σ, μ, p)
    else
        lag_h! = nothing
    end

    return OptimizationFunction{false}(
        f.f, adtype; grad,
        fg = fg!, fgh = fgh!,
        hess, hv = hv!,
        cons, cons_j = cons_j!,
        cons_jvp = cons_jvp!, cons_vjp = cons_vjp!,
        cons_h = cons_h!,
        f.hess_prototype,
        f.cons_jac_prototype,
        f.cons_hess_prototype,
        lag_h = lag_h!,
        f.lag_hess_prototype,
        f.sys,
        f.expr,
        f.cons_expr
    )
end

function OptimizationBase.instantiate_function(
        f::OptimizationFunction{false},
        cache::OptimizationBase.ReInitCache,
        adtype::AutoEnzyme,
        num_cons = 0; kwargs...
    )
    p = cache.p
    x = cache.u0

    return OptimizationBase.instantiate_function(f, x, adtype, p, num_cons; kwargs...)
end

@inline function copy_or_reuse(config, val, idx)
    if Enzyme.EnzymeRules.overwritten(config)[idx] && ismutable(val)
        return deepcopy(val)
    else
        return val
    end
end

@inline function arg_copy(data, i)
    config, args = data
    return copy_or_reuse(config, args[i].val, i + 5)
end

# Note these following functions are generally not considered user facing from within Enzyme.
# They enable additional performance/usability here (e.g. inactive kwargs).
# Contact wsmoses@ before modifying (and beware their semantics may change without semver).

Enzyme.EnzymeRules.inactive_kwarg(::typeof(OptimizationBase.solve_up), prob, sensealg::Union{Nothing, SciMLBase.AbstractSensitivityAlgorithm}, u0, p, args...; kwargs...) = nothing

# `has_easy_rule` was split into `has_readonly_rule` and
# `has_attribute_preserving_rule` (EnzymeAD/Enzyme.jl#3898). Only the former is
# safe here, since the rule may read memory of `prob` that the body of
# `solve_up` does not.
if isdefined(Enzyme.EnzymeRules, :has_readonly_rule)
    Enzyme.EnzymeRules.has_readonly_rule(::typeof(OptimizationBase.solve_up), prob, sensealg::Union{Nothing, SciMLBase.AbstractSensitivityAlgorithm}, u0, p, args...; kwargs...) = nothing
elseif isdefined(Enzyme.EnzymeRules, :has_easy_rule) && pkgversion(Enzyme) < v"0.13.209"
    Enzyme.EnzymeRules.has_easy_rule(::typeof(OptimizationBase.solve_up), prob, sensealg::Union{Nothing, SciMLBase.AbstractSensitivityAlgorithm}, u0, p, args...; kwargs...) = nothing
end

function Enzyme.EnzymeRules.augmented_primal(
        config::Enzyme.EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(OptimizationBase.solve_up)}, RTA::Type{Duplicated{RT}}, prob,
        sensealg::Union{
            Const{Nothing}, Const{<:SciMLBase.AbstractSensitivityAlgorithm},
        },
        u0, p, args...; kwargs...
    ) where {RT}

    res = OptimizationBase._solve_adjoint(
        copy_or_reuse(config, prob.val, 2), copy_or_reuse(config, sensealg.val, 3),
        copy_or_reuse(config, u0.val, 4), copy_or_reuse(config, p.val, 5),
        SciMLBase.EnzymeOriginator(), ntuple(Base.Fix1(arg_copy, (config, args)), Val(length(args)))...;
        kwargs...
    )

    primal = if Enzyme.EnzymeRules.needs_primal(config)
        res[1]
    else
        nothing
    end

    shadow = if Enzyme.EnzymeRules.needs_shadow(config)
        Enzyme.make_zero(res[1])::RT
    else
        nothing
    end
    tup = if Enzyme.EnzymeRules.needs_shadow(config)
        (shadow, res[2])
    else
        nothing
    end
    return Enzyme.EnzymeRules.augmented_rule_return_type(config, RTA)(primal, shadow, tup)
end

function Enzyme.EnzymeRules.reverse(
        config::Enzyme.EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(OptimizationBase.solve_up)}, ::Type{<:Enzyme.Annotation{RT}}, tape, prob,
        sensealg::Union{
            Const{Nothing}, Const{<:SciMLBase.AbstractSensitivityAlgorithm},
        },
        u0, p, args...; kwargs...
    ) where {RT}
    if Enzyme.EnzymeRules.needs_shadow(config)
        dres, clos = tape
        dres = dres::RT
        dargs = clos(dres)
        for (darg, ptr) in zip(dargs, (func, prob, sensealg, u0, p, args...))
            if ptr isa Enzyme.Const
                continue
            end
            if darg == ChainRulesCore.NoTangent()
                continue
            end
            ptr.dval .+= darg
        end
        Enzyme.make_zero!(dres.u)
    end

    return ntuple(Returns(nothing), Val(length(args) + 4))
end

end
