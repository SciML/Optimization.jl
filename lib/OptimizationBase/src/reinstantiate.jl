# `instantiate_function` builds closures over the `p` it is given, so `reinit!` has to build
# them again when it replaces `p`.

"""
    instantiate_rebuildable(f, reinit_cache::ReInitCache, adtype, num_cons = 0; kwargs...)

Return `(f_inst, rebuild)`, where `f_inst` is the result of [`instantiate_function`](@ref)
and `rebuild(reinit_cache)` instantiates `f` again with the same settings. A solver cache
that stores both as its fields `f` and `rebuild` can implement `SciMLBase.reinit!` with
[`reinit_and_rebuild!`](@ref).
"""
function instantiate_rebuildable(f, reinit_cache::ReInitCache, adtype, num_cons = 0; kwargs...)
    rebuild = function (rc)
        # The closures are prepared with the first batch of a data iterator.
        rc = isa_dataiterator(rc.p) ? ReInitCache(rc.u0, first(iterate(rc.p))) : rc
        return instantiate_function(f, rc, adtype, num_cons; kwargs...)
    end
    return rebuild(reinit_cache), rebuild
end

# Solvers rely on the sparsity structure (and value order) of the prototypes from `init`.
_same_structure(a, b) = a === b || isequal(a, b)
function _same_structure(a::AbstractArray, b::AbstractArray)
    return typeof(a) == typeof(b) && size(a) == size(b)
end
_same_structure(a::AbstractVector{<:Integer}, b::AbstractVector{<:Integer}) = a == b
function _same_structure(a::SparseMatrixCSC, b::SparseMatrixCSC)
    return size(a) == size(b) && a.colptr == b.colptr && a.rowval == b.rowval
end
function _same_structure(a::AbstractVector{<:AbstractArray}, b::AbstractVector{<:AbstractArray})
    return length(a) == length(b) && all(splat(_same_structure), zip(a, b))
end

function _same_structure(f::F, g::F) where {F <: SciMLBase.AbstractOptimizationFunction}
    return all(
        (
            :hess_prototype, :cons_jac_prototype, :cons_hess_prototype, :lag_hess_prototype,
            :hess_colorvec, :cons_jac_colorvec, :cons_hess_colorvec, :lag_hess_colorvec,
        )
    ) do name
        !hasfield(F, name) || _same_structure(getfield(f, name), getfield(g, name))
    end
end

"""
    reinit_and_rebuild!(cache, holder = cache; kwargs...)

`SciMLBase.reinit!` for a cache whose instantiated function `holder.f` depends on `p`: when
`p` is replaced, `holder.f` is set to `holder.rebuild(holder.reinit_cache)`. If the new `p`
changes the type or sparsity structure of the derivatives, an `ArgumentError` is thrown and
the cache keeps its previous `u0` and `p`.
"""
function reinit_and_rebuild!(cache, holder = cache; kwargs...)
    rc = holder.reinit_cache
    u0, p = rc.u0, rc.p
    invoke(
        SciMLBase.reinit!, Tuple{SciMLBase.AbstractOptimizationCache}, cache; kwargs...
    )
    (rc.p === p || holder.rebuild === nothing) && return cache
    try
        f = holder.rebuild(rc)
        f isa typeof(holder.f) && _same_structure(holder.f, f) || throw(
            ArgumentError(
                "`reinit!` got a `p` that changes the type or the sparsity structure of the \
                derivatives. Use `init(remake(prob; p = ...), alg)` instead."
            )
        )
        holder.f = f
    catch
        rc.u0, rc.p = u0, p
        rethrow()
    end
    return cache
end

SciMLBase.reinit!(cache::OptimizationCache; kwargs...) = reinit_and_rebuild!(cache; kwargs...)
