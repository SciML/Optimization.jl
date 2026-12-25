# Objective Hessian for `AutoFiniteDiff`, shared by the generated `hess` and `fgh`.
#
# Nesting two forward differences with the first-derivative step `√ε` leaves an `O(1)` roundoff
# error in a second derivative, while a fixed larger or central stencil loses accuracy to
# truncation or leaves the domain of the objective. So each entry is a one-sided second
# difference (all samples lie on the `adtype.dir` side of `θ`) whose step starts at `√ε` and
# grows only as far as the estimated roundoff requires, and is then checked for truncation by
# comparing Richardson extrapolates at successive steps.

# The value step selection is based on; extended for dual numbers.
_fd_primal(v) = v

# Objective evaluations for one Hessian. Mutable `x` reuses the work array `y`, so a sample
# costs no allocation. Values at a point that moves only coordinate `i` are shared by all
# entries of that row and by the steps of the extrapolation, so they are cached by
# `(i, value)`.
struct _FDSamples{F, X, P, Y, C}
    f::F
    x::X
    p::P
    y::Y
    cache::C
end

function _FDSamples(f, x, p, f0)
    y = ArrayInterface.ismutable(x) ? copy(x) : nothing
    cache = Dict{Tuple{Int, typeof(_fd_primal(zero(eltype(x))))}, typeof(f0)}()
    return _FDSamples(f, x, p, y, cache)
end

# The objective at `x` with entry `i` set to `vi` and entry `j` set to `vj`; `nothing` when
# `safe` and the objective throws a `DomainError`.
function _fd_value(s::_FDSamples{F, X, P, Nothing}, i, vi, j, vj, safe) where {F, X, P}
    step = [k == i ? vi - s.x[k] : k == j ? vj - s.x[k] : zero(vi) for k in 1:length(s.x)]
    xs = s.x .+ ArrayInterface.restructure(s.x, step)
    return safe ? _fd_domain_guard(s.f, xs, s.p) : s.f(xs, s.p)
end

function _fd_value(s::_FDSamples, i, vi, j, vj, safe)
    y = s.y
    xi = ArrayInterface.allowed_getindex(s.x, i)
    xj = ArrayInterface.allowed_getindex(s.x, j)
    ArrayInterface.allowed_setindex!(y, vi, i)
    i == j || ArrayInterface.allowed_setindex!(y, vj, j)
    try
        return safe ? _fd_domain_guard(s.f, y, s.p) : s.f(y, s.p)
    finally
        ArrayInterface.allowed_setindex!(y, xi, i)
        ArrayInterface.allowed_setindex!(y, xj, j)
    end
end

function _fd_domain_guard(f, x, p)
    try
        return f(x, p)
    catch err
        err isa DomainError || rethrow()
        return nothing
    end
end

function _fd_axis(s::_FDSamples, i, v, safe)
    key = (i, _fd_primal(v))
    haskey(s.cache, key) && return s.cache[key]
    value = _fd_value(s, i, v, i, v, safe)
    value isa valtype(s.cache) && (s.cache[key] = value)
    return value
end

# `∂²f/∂xᵢ∂xⱼ` from the one-sided difference with steps `hi` and `hj`, and a bound on its
# roundoff error. `ε` is the relative precision of the objective values. `nothing` when
# `safe` and a sample is outside the domain of the objective.
function _fd_quotient(s::_FDSamples, f0, i, j, hi, hj, ε, safe = false)
    xi = ArrayInterface.allowed_getindex(s.x, i)
    xj = ArrayInterface.allowed_getindex(s.x, j)
    # The steps actually taken once `x + h` is rounded.
    δi = (xi + hi) - xi
    δj = (xj + hj) - xj
    T = eltype(s.x)
    vi = convert(T, xi + δi)
    fi = _fd_axis(s, i, vi, safe)
    fi === nothing && return nothing
    if i == j
        fj = fi
        fij = _fd_axis(s, i, convert(T, vi + δj), safe)
    else
        vj = convert(T, xj + δj)
        fj = _fd_axis(s, j, vj, safe)
        fj === nothing && return nothing
        fij = _fd_value(s, i, vi, j, vj, safe)
    end
    fij === nothing && return nothing
    quotient = ((fij - fi) - (fj - f0)) / (δi * δj)
    magnitude = max(
        abs(_fd_primal(f0)), abs(_fd_primal(fi)), abs(_fd_primal(fj)), abs(_fd_primal(fij))
    )
    return quotient, 4 * ε * magnitude / abs(_fd_primal(δi * δj))
end

# One Hessian entry with automatically selected steps. `hi` and `hj` are the smallest steps,
# and no step exceeds `8hmax`. The first quotient is taken as is; a larger step whose samples
# leave the domain of the objective is rejected, keeping the best estimate before it.
function _fd_adaptive_entry(s::_FDSamples, f0, i, j, hi, hj, hmax, ε)
    tol = cbrt(ε)
    # Accepted absolute error for an estimate `d` whose roundoff bound is `r`.
    target(d, r) = tol * max(abs(_fd_primal(d)) - r, one(r))
    quotient(scale) = _fd_quotient(s, f0, i, j, scale * hi, scale * hj, ε, true)
    usable(q) = q !== nothing && isfinite(_fd_primal(first(q)))

    # Enlarge the step until roundoff is below the target.
    d, r = _fd_quotient(s, f0, i, j, hi, hj, ε)
    scale = one(hmax)
    maxscale = max(one(hmax), hmax / max(abs(hi), abs(hj)))
    ceiling = oftype(maxscale, Inf)
    while isfinite(_fd_primal(d)) && r > target(d, r) && scale < maxscale
        # A power of two, so the samples of different entries coincide and are shared.
        next = min(maxscale, scale * exp2(ceil(log2(max(2, sqrt(r / target(d, r)))))))
        q = quotient(next)
        if !usable(q)
            # Bisect between the last valid step and the failed one; no step reaches the
            # failed one again.
            good, bad = scale, next
            while bad > 1.1 * good
                mid = sqrt(good * bad)
                qm = quotient(mid)
                if usable(qm)
                    good = mid
                    d, r = qm
                else
                    bad = mid
                end
            end
            scale, ceiling = oftype(scale, good), oftype(ceiling, bad)
            break
        end
        d, r, scale = q[1], q[2], oftype(scale, next)
    end
    isfinite(_fd_primal(d)) || return d

    # Truncation check on the steps `scale / 2, scale, 2scale, ...`. Column `c` of the
    # extrapolation table has error `O(h^c)`, so doubling the step changes an entry by
    # `1 - 2^-c` of its truncation error. The error estimate of an entry is the truncation
    # error implied by that change plus its roundoff bound.
    truncation(change, c) = abs(_fd_primal(change)) * 2^c / (2^c - 1)
    q0 = quotient(scale / 2)
    usable(q0) || return d
    d0, r0 = q0
    previous = ((d0, r0),)
    best, besterr = d, truncation(d - d0, 1) + r
    for level in 1:6
        if level > 1
            # Keep every step within `8hmax`, so samples stay near `x`.
            scale * 2^(level - 1) <= 8 * maxscale || break
            scale * 2^(level - 1) < ceiling || break
            q = quotient(scale * 2^(level - 1))
            usable(q) || break
            d, r = q
        end
        column = ((d, r),)
        for c in 1:min(2, length(previous))
            weight = 2^c
            (a, ra), (b, rb) = previous[c], column[c]
            extrapolated = ((weight * a - b) / (weight - 1), (weight * ra + rb) / (weight - 1))
            column = (column..., extrapolated)
        end
        levelerr = oftype(besterr, Inf)
        for c in 1:min(length(column), length(previous))
            value, roundoff = column[c]
            err = truncation(value - previous[c][1], c) + roundoff
            levelerr = min(levelerr, err)
            if err < besterr
                best, besterr = value, oftype(besterr, err)
            end
        end
        besterr <= target(best, zero(besterr)) && break
        # Truncation now dominates, so larger steps only get worse.
        level > 2 && levelerr > 4 * besterr && break
        previous = column
    end
    return best
end

function _fd_hessian!(H, f, adtype::ADTypes.AutoFiniteDiff, x, p, f0 = f(x, p))
    Tx = float(real(eltype(x)))
    Tf = float(real(typeof(_fd_primal(f0))))
    ε = max(eps(Tx), Tf(eps(Tf)))
    inds = LinearIndices(x)
    samples = _FDSamples(f, x, p, f0)
    userstep = adtype.relstep !== nothing || adtype.absstep !== nothing
    relstep = adtype.relstep === nothing ? sqrt(eps(Tx)) : adtype.relstep
    absstep = adtype.absstep === nothing ? relstep : adtype.absstep
    for a in 1:length(x), b in a:length(x)
        i, j = inds[a], inds[b]
        mi = abs(_fd_primal(ArrayInterface.allowed_getindex(x, i)))
        mj = abs(_fd_primal(ArrayInterface.allowed_getindex(x, j)))
        # Explicit `relstep`/`absstep` are used as given, with FiniteDiff's step rule.
        hi = adtype.dir * max(relstep * mi, absstep)
        hj = adtype.dir * max(relstep * mj, absstep)
        value = if userstep
            first(_fd_quotient(samples, f0, i, j, hi, hj, ε))
        else
            hmax = max(one(Tx), min(mi, mj)) / 8
            _fd_adaptive_entry(samples, f0, i, j, hi, hj, hmax, ε)
        end
        ArrayInterface.allowed_setindex!(H, value, a, b)
        ArrayInterface.allowed_setindex!(H, value, b, a)
    end
    return H
end

function _fd_hessian(f, adtype::ADTypes.AutoFiniteDiff, x, p, f0 = f(x, p))
    T = float(promote_type(typeof(f0), eltype(x)))
    H = ArrayInterface.zeromatrix(x) .* zero(T)
    ArrayInterface.ismutable(x) && return _fd_hessian!(H, f, adtype, x, p, f0)
    # Immutable (static) arrays: fill a mutable matrix and return the immutable matrix type.
    buffer = _fd_hessian!(Matrix(H), f, adtype, x, p, f0)
    return ArrayInterface.restructure(vec(x) * vec(x)' .* zero(T), buffer)
end
