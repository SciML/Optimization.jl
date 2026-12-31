_fd_primal(v) = v

function _fd_sampler(f, x, p, f0)
    work = ArrayInterface.ismutable(x) ? copy(x) : nothing
    axis = Dict{Tuple{Int, typeof(_fd_primal(zero(eltype(x))))}, typeof(f0)}()
    function evaluate(y, safe)
        safe || return f(y, p)
        try
            return f(y, p)
        catch err
            err isa DomainError || rethrow()
            return nothing
        end
    end
    function sample(i, vi, j, vj, safe)
        if work === nothing
            shifts = [k == i ? vi - x[k] : k == j ? vj - x[k] : zero(vi) for k in 1:length(x)]
            return evaluate(x .+ ArrayInterface.restructure(x, shifts), safe)
        end
        xi = ArrayInterface.allowed_getindex(x, i)
        xj = ArrayInterface.allowed_getindex(x, j)
        ArrayInterface.allowed_setindex!(work, vi, i)
        i == j || ArrayInterface.allowed_setindex!(work, vj, j)
        try
            return evaluate(work, safe)
        finally
            ArrayInterface.allowed_setindex!(work, xi, i)
            ArrayInterface.allowed_setindex!(work, xj, j)
        end
    end
    function on_axis(i, v, safe)
        key = (i, _fd_primal(v))
        haskey(axis, key) && return axis[key]
        value = sample(i, v, i, v, safe)
        value isa valtype(axis) && (axis[key] = value)
        return value
    end
    return sample, on_axis
end

function _fd_quotient(sample, on_axis, x, f0, i, j, xi, xj, hi, hj, ε, safe)
    # Measure both steps in the arithmetic type before converting the samples to eltype(x).
    T = eltype(x)
    di, dj = (xi + hi) - xi, (xj + hj) - xj
    vi = convert(T, xi + di)
    fi = on_axis(i, vi, safe)
    fi === nothing && return nothing
    if i == j
        fj = fi
        fij = on_axis(i, convert(T, vi + dj), safe)
    else
        vj = convert(T, xj + dj)
        fj = on_axis(j, vj, safe)
        fj === nothing && return nothing
        fij = sample(i, vi, j, vj, safe)
    end
    fij === nothing && return nothing
    d = ((fij - fi) - (fj - f0)) / (di * dj)
    magnitude = max(
        abs(_fd_primal(f0)), abs(_fd_primal(fi)), abs(_fd_primal(fj)), abs(_fd_primal(fij))
    )
    r = 4 * ε * magnitude / abs(_fd_primal(di * dj))
    return d, r
end

function _fd_usable(quotient, scale)
    q = quotient(scale)
    return q !== nothing && isfinite(_fd_primal(first(q))) ? q : nothing
end

function _fd_adaptive_entry(quotient::Q, initial, unit_scale, maxscale, ε) where {Q}
    tol = cbrt(ε)
    target(d, r) = tol * max(abs(_fd_primal(d)) - r, one(r))
    d, r = initial
    isfinite(_fd_primal(d)) || return d
    scale, ceiling = unit_scale, oftype(maxscale, Inf)
    while isfinite(ceiling) ? ceiling > 1.1 * scale : r > target(d, r) && scale < maxscale
        # Dyadic scales share axial samples. A failed sample brackets the largest usable scale.
        next = if isfinite(ceiling)
            sqrt(scale * ceiling)
        else
            min(maxscale, scale * exp2(ceil(log2(max(2, sqrt(r / target(d, r)))))))
        end
        q = _fd_usable(quotient, next)
        if q === nothing
            ceiling = next
        else
            scale = isfinite(ceiling) ? next : oftype(unit_scale, next)
            d, r = q
        end
    end
    scale, ceiling = oftype(unit_scale, scale), oftype(maxscale, ceiling)

    # Compare consecutive estimates at each Richardson order and keep the lowest
    # estimated truncation plus roundoff error.
    half = _fd_usable(quotient, scale / 2)
    half === nothing && return d
    previous = (half,)
    best, besterr = d, oftype(r, Inf)
    for level in 1:6
        column, levelerr = ((d, r),), oftype(besterr, Inf)
        for c in 1:length(previous)
            w = 2^c
            a, ra = previous[c]
            b, rb = column[c]
            err = abs(_fd_primal(b - a)) * w / (w - 1) + rb
            levelerr = min(levelerr, err)
            if level == 1
                besterr = err
            elseif err < besterr
                best, besterr = b, oftype(besterr, err)
            end
            c < 3 && (column = (column..., ((w * a - b) / (w - 1), (w * ra + rb) / (w - 1))))
        end
        (besterr <= target(best, zero(besterr)) || level == 6 || level > 2 && levelerr > 4 * besterr) && break
        previous = column
        scale *= 2
        scale <= 8 * maxscale && scale < ceiling || break
        q = _fd_usable(quotient, scale)
        q === nothing && break
        d, r = q
    end
    return best
end

@inline function _fd_hessian!(H, f, adtype::ADTypes.AutoFiniteDiff, x, p, f0 = f(x, p))
    Tx = float(real(eltype(x)))
    Tf = float(real(typeof(_fd_primal(f0))))
    ε = max(eps(Tx), Tf(eps(Tf)))
    sample, on_axis = _fd_sampler(f, x, p, f0)
    fixed = adtype.relstep !== nothing || adtype.absstep !== nothing
    relstep = something(adtype.relstep, sqrt(eps(Tx)))
    absstep = something(adtype.absstep, relstep)
    inds = LinearIndices(x)
    for a in 1:length(x), b in a:length(x)
        i, j = inds[a], inds[b]
        xi, xj = ArrayInterface.allowed_getindex(x, i), ArrayInterface.allowed_getindex(x, j)
        mi, mj = abs(_fd_primal(xi)), abs(_fd_primal(xj))
        hi = adtype.dir * max(relstep * mi, absstep)
        hj = adtype.dir * max(relstep * mj, absstep)
        initial = _fd_quotient(sample, on_axis, x, f0, i, j, xi, xj, hi, hj, ε, false)
        value = if fixed
            first(initial)
        else
            hmax = max(one(Tx), min(mi, mj)) / 8
            maxscale = max(one(hmax), hmax / max(abs(hi), abs(hj)))
            quotient(s) = _fd_quotient(sample, on_axis, x, f0, i, j, xi, xj, s * hi, s * hj, ε, true)
            _fd_adaptive_entry(quotient, initial, one(hmax), maxscale, ε)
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
    buffer = _fd_hessian!(Matrix(H), f, adtype, x, p, f0)
    return ArrayInterface.restructure(vec(x) * vec(x)' .* zero(T), buffer)
end
