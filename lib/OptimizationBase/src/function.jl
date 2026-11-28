function symbolify(e::Expr)
    if !(e.args[1] isa Symbol)
        e.args[1] = Symbol(e.args[1])
    end
    symbolify.(e.args)
    return e
end

function symbolify(e)
    return e
end

# A lazily built `cons_expr` (e.g. ModelingToolkit's) is only read when an
# expression-graph consumer indexes it, so symbolify its elements on access instead of
# forcing every row while instantiating the function.
struct SymbolifiedExprs{T, V <: AbstractVector{T}} <: AbstractVector{T}
    exprs::V
end
Base.size(s::SymbolifiedExprs) = size(s.exprs)
Base.IndexStyle(::Type{<:SymbolifiedExprs}) = IndexLinear()
Base.getindex(s::SymbolifiedExprs, i::Int) = symbolify(s.exprs[i])

# Only `AbstractVector{Expr}` can be wrapped lazily: `SymbolifiedExprs` inherits the
# input eltype, and MOI's NLP evaluator stores `AbstractVector{Expr}`. Other containers
# (e.g. `AbstractVector{Any}` holding `Expr`s) must be eagerly symbolified to
# `Vector{Expr}`, matching the pre-lazy behavior.
symbolify_exprs(exprs::Vector) = symbolify.(exprs)
symbolify_exprs(exprs::AbstractVector{Expr}) = SymbolifiedExprs(exprs)
symbolify_exprs(exprs) = symbolify.(exprs)

function rep_pars_vals!(e::Expr, p)
    rep_pars_vals!.(e.args, Ref(p))
    return replace!(e.args, p...)
end

function rep_pars_vals!(e, p) end

"""
    instantiate_function(f, x, ::AbstractADType, p, num_cons = 0)::OptimizationFunction

This function is used internally by OptimizationBase.jl to construct
the necessary extra functions (gradients, Hessians, etc.) before
OptimizationBase. Each of the ADType dispatches use the supplied automatic
differentiation type in order to specify how the construction process
occurs.

If no ADType is given, then the default `NoAD` dispatch simply
defines closures on any supplied gradient function to enclose the
parameters to match the interfaces for the specific optimization
libraries (i.e. (G,x)->f.grad(G,x,p)). If a function is not given
and the `NoAD` dispatch is used, or if the AD dispatch is currently
not capable of defining said derivative, then the constructed
`OptimizationFunction` will simply use `nothing` to specify and undefined
function.

The return of `instantiate_function` is an `OptimizationFunction` which
is then used in the optimization process. If an optimizer requires a
function that is not defined, an error is thrown.

For more information on the use of automatic differentiation, see the
documentation of the `AbstractADType` types.
"""
function OptimizationBase.instantiate_function(
        f::MultiObjectiveOptimizationFunction, x, ::SciMLBase.NoAD,
        p, num_cons = 0; kwargs...
    )
    jac = f.jac === nothing ? nothing : (J, x, args...) -> f.jac(J, x, p, args...)
    hess = f.hess === nothing ? nothing :
        [(H, x, args...) -> h(H, x, p, args...) for h in f.hess]
    hv = f.hv === nothing ? nothing : (H, x, v, args...) -> f.hv(H, x, v, p, args...)
    cons = f.cons === nothing ? nothing :
        (res, x, p_call = p) -> f.cons(res, x, p_call)
    cons_j = f.cons_j === nothing ? nothing :
        (res, x, p_call = p) -> f.cons_j(res, x, p_call)
    cons_jvp = f.cons_jvp === nothing ? nothing :
        (res, x, v, p_call = p) -> f.cons_jvp(res, x, v, p_call)
    cons_vjp = f.cons_vjp === nothing ? nothing :
        (res, x, v, p_call = p) -> f.cons_vjp(res, x, v, p_call)
    cons_h = f.cons_h === nothing ? nothing :
        (res, x, p_call = p) -> f.cons_h(res, x, p_call)
    hess_prototype = f.hess_prototype === nothing ? nothing :
        similar(f.hess_prototype, eltype(x))
    cons_jac_prototype = f.cons_jac_prototype === nothing ? nothing :
        similar(f.cons_jac_prototype, eltype(x))
    cons_hess_prototype = f.cons_hess_prototype === nothing ? nothing :
        [
            similar(f.cons_hess_prototype[i], eltype(x))
            for i in 1:num_cons
        ]
    expr = symbolify(f.expr)
    cons_expr = symbolify_exprs(f.cons_expr)

    return MultiObjectiveOptimizationFunction{true}(
        f.f, SciMLBase.NoAD(); jac = jac, hess = hess,
        hv = hv,
        cons = cons, cons_j = cons_j, cons_jvp = cons_jvp, cons_vjp = cons_vjp, cons_h = cons_h,
        hess_prototype = hess_prototype,
        cons_jac_prototype = cons_jac_prototype,
        cons_hess_prototype = cons_hess_prototype,
        expr = expr, cons_expr = cons_expr,
        sys = f.sys,
        observed = f.observed
    )
end

function OptimizationBase.instantiate_function(
        f::MultiObjectiveOptimizationFunction, cache::ReInitCache, ::SciMLBase.NoAD,
        num_cons = 0; kwargs...
    )
    jac = f.jac === nothing ? nothing : (J, x, args...) -> f.jac(J, x, cache.p, args...)
    hess = f.hess === nothing ? nothing :
        [(H, x, args...) -> h(H, x, cache.p, args...) for h in f.hess]
    hv = f.hv === nothing ? nothing : (H, x, v, args...) -> f.hv(H, x, v, cache.p, args...)
    cons = f.cons === nothing ? nothing :
        (res, x, p_call = cache.p) -> f.cons(res, x, p_call)
    cons_j = f.cons_j === nothing ? nothing :
        (res, x, p_call = cache.p) -> f.cons_j(res, x, p_call)
    cons_jvp = f.cons_jvp === nothing ? nothing :
        (res, x, v, p_call = cache.p) -> f.cons_jvp(res, x, v, p_call)
    cons_vjp = f.cons_vjp === nothing ? nothing :
        (res, x, v, p_call = cache.p) -> f.cons_vjp(res, x, v, p_call)
    cons_h = f.cons_h === nothing ? nothing :
        (res, x, p_call = cache.p) -> f.cons_h(res, x, p_call)
    hess_prototype = f.hess_prototype === nothing ? nothing :
        similar(f.hess_prototype, eltype(cache.u0))
    cons_jac_prototype = f.cons_jac_prototype === nothing ? nothing :
        similar(f.cons_jac_prototype, eltype(cache.u0))
    cons_hess_prototype = f.cons_hess_prototype === nothing ? nothing :
        [
            similar(f.cons_hess_prototype[i], eltype(cache.u0))
            for i in 1:num_cons
        ]
    expr = symbolify(f.expr)
    cons_expr = symbolify_exprs(f.cons_expr)

    return MultiObjectiveOptimizationFunction{true}(
        f.f, SciMLBase.NoAD(); jac = jac, hess = hess,
        hv = hv,
        cons = cons, cons_j = cons_j, cons_jvp = cons_jvp, cons_vjp = cons_vjp, cons_h = cons_h,
        hess_prototype = hess_prototype,
        cons_jac_prototype = cons_jac_prototype,
        cons_hess_prototype = cons_hess_prototype,
        expr = expr, cons_expr = cons_expr,
        sys = f.sys,
        observed = f.observed
    )
end

function OptimizationBase.instantiate_function(
        f::OptimizationFunction{true}, x, ::SciMLBase.NoAD,
        p, num_cons = 0; kwargs...
    )
    if f.grad === nothing
        grad = nothing
    else
        function grad(G, x)
            return f.grad(G, x, p)
        end
        if p != SciMLBase.NullParameters()
            function grad(G, x, p)
                return f.grad(G, x, p)
            end
        end
    end
    if f.fg === nothing
        fg = nothing
    else
        function fg(G, x)
            return f.fg(G, x, p)
        end
        if p != SciMLBase.NullParameters()
            function fg(G, x, p)
                return f.fg(G, x, p)
            end
        end
    end
    if f.hess === nothing
        hess = nothing
    else
        function hess(H, x)
            return f.hess(H, x, p)
        end
        if p != SciMLBase.NullParameters()
            function hess(H, x, p)
                return f.hess(H, x, p)
            end
        end
    end

    if f.fgh === nothing
        fgh = nothing
    else
        function fgh(G, H, x)
            return f.fgh(G, H, x, p)
        end
        if p != SciMLBase.NullParameters()
            function fgh(G, H, x, p)
                return f.fgh(G, H, x, p)
            end
        end
    end

    if f.hv === nothing
        hv = nothing
    else
        function hv(H, x, v)
            return f.hv(H, x, v, p)
        end
        if p != SciMLBase.NullParameters()
            function hv(H, x, v, p)
                return f.hv(H, x, v, p)
            end
        end
    end

    cons = f.cons === nothing ? nothing :
        (res, x, p_call = p) -> f.cons(res, x, p_call)
    cons_j = f.cons_j === nothing ? nothing :
        (res, x, p_call = p) -> f.cons_j(res, x, p_call)
    # A requested product the user did not supply is built from their `cons_j`: only a solver
    # that requires it asks for one it cannot get matrix-free (see cons_products.jl).
    cons_vjp = if f.cons_vjp !== nothing
        (res, x, v, p_call = p) -> f.cons_vjp(res, x, v, p_call)
    elseif get(kwargs, :cons_vjp, false) == true && f.cons_j !== nothing
        _user_cons_vjp(f, x, p, num_cons)
    else
        nothing
    end
    cons_jvp = if f.cons_jvp !== nothing
        (res, x, v, p_call = p) -> f.cons_jvp(res, x, v, p_call)
    elseif get(kwargs, :cons_jvp, false) == true && f.cons_j !== nothing
        _user_cons_jvp(f, x, p, num_cons)
    else
        nothing
    end
    cons_h = f.cons_h === nothing ? nothing :
        (res, x, p_call = p) -> f.cons_h(res, x, p_call)

    if f.lag_h === nothing
        lag_h = nothing
    else
        function lag_h(res, x)
            return f.lag_h(res, x, p)
        end
        if p != SciMLBase.NullParameters()
            function lag_h(res, x, p)
                return f.lag_h(res, x, p)
            end
        end
    end
    hess_prototype = f.hess_prototype === nothing ? nothing :
        similar(f.hess_prototype, eltype(x))
    cons_jac_prototype = f.cons_jac_prototype === nothing ? nothing :
        similar(f.cons_jac_prototype, eltype(x))
    cons_hess_prototype = f.cons_hess_prototype === nothing ? nothing :
        [
            similar(f.cons_hess_prototype[i], eltype(x))
            for i in 1:num_cons
        ]
    expr = symbolify(f.expr)
    cons_expr = symbolify_exprs(f.cons_expr)

    return OptimizationFunction{true}(
        f.f, SciMLBase.NoAD();
        grad = grad, fg = fg, hess = hess, fgh = fgh, hv = hv,
        cons = cons, cons_j = cons_j, cons_h = cons_h,
        cons_vjp = cons_vjp, cons_jvp = cons_jvp,
        lag_h = lag_h,
        hess_prototype = hess_prototype,
        cons_jac_prototype = cons_jac_prototype,
        cons_hess_prototype = cons_hess_prototype,
        expr = expr, cons_expr = cons_expr,
        sys = f.sys,
        observed = f.observed
    )
end

function OptimizationBase.instantiate_function(
        f::OptimizationFunction{true}, cache::ReInitCache, ::SciMLBase.NoAD,
        num_cons = 0; kwargs...
    )
    x = cache.u0
    p = cache.p

    return instantiate_function(f, x, SciMLBase.NoAD(), p, num_cons; kwargs...)
end

function instantiate_function(
        f::OptimizationFunction, x, adtype::ADTypes.AbstractADType,
        p, num_cons = 0; kwargs...
    )
    adtypestr = string(adtype)
    _strtind = findfirst('.', adtypestr)
    strtind = isnothing(_strtind) ? 5 : _strtind + 5
    open_nrmlbrkt_ind = findfirst('(', adtypestr)
    open_squigllybrkt_ind = findfirst('{', adtypestr)
    open_brkt_ind = if isnothing(open_nrmlbrkt_ind) && isnothing(open_squigllybrkt_ind)
        length(adtypestr) + 1
    elseif isnothing(open_squigllybrkt_ind)
        open_nrmlbrkt_ind
    elseif isnothing(open_nrmlbrkt_ind)
        open_squigllybrkt_ind
    else
        min(open_nrmlbrkt_ind, open_squigllybrkt_ind)
    end
    lastidx = isnothing(open_brkt_ind) ? lastindex(adtypestr) : (open_brkt_ind - 1)
    adpkg = adtypestr[strtind:lastidx]
    # `AutoReactant` is not an AD package itself: the `instantiate_function`
    # methods live in the OptimizationReactant sublibrary.
    adpkg == "Reactant" && (adpkg = "OptimizationReactant")
    throw(ArgumentError("The passed automatic differentiation backend choice is not available. Please load the corresponding AD package $adpkg."))
end

"""
    lag_hess_structure(prototype::SparseMatrixCSC) -> (rows, cols)

The canonical coordinates of the entries that the vector-form Lagrangian
Hessian callback `lag_h(h, θ, σ, λ[, p])` writes, in the exact order it
writes them. Solver wrappers that declare a sparse Hessian structure and
fill it from the vector `lag_h` MUST derive their structure with this
function — entry `k` of the value buffer corresponds to
`(rows[k], cols[k])`. Wrappers whose convention requires lower-triangle
coordinates (e.g. NLPModels) mirror each `(i, j)` to `(j, i)`; the
mirrored sequence is still in `lag_h`'s value order.

The write order is: the upper-triangle entries (`i ≤ j`) of the sparse
Lagrangian Hessian prototype, enumerated in `findnz` (CSC, column-major)
order. This order is part of the public API contract of `lag_h` and is
frozen: changing it silently breaks every consumer that declared a
structure against it. A known sparsity pattern given as a dense matrix makes
`lag_hess_prototype` dense; the vector form then writes the whole lower triangle row by row,
as for a dense backend.

The structure is detected at the `p` the function was instantiated with. Calling `lag_h`
with a `p` whose Lagrangian Hessian has an entry outside it throws an `ArgumentError`;
instantiate the function again at that `p`, or give the `AutoSparse` backend a sparsity
detector whose pattern holds for every `p` (e.g. `ADTypes.KnownHessianSparsityDetector`).
The check runs when `lag_h` gets a `p` object other than the one it last checked, so a
change to `p` in place that adds an entry is not caught. The check detects the pattern at
the point the function was instantiated at, so with a local sparsity detector, an entry that
appears only at another θ is not caught either, as for the coloring itself.
"""
function lag_hess_structure(prototype::SparseMatrixCSC)
    rows, cols, _ = findnz(prototype)
    mask = rows .<= cols

    return rows[mask], cols[mask]
end
