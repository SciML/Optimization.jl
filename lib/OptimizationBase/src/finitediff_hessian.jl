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

# A copy of `x` with `δ` added to entry `i`.
function _fd_shift(x, i, δ)
    if !ArrayInterface.ismutable(x)
        step = [k == i ? δ : zero(δ) for k in 1:length(x)]
        return x .+ ArrayInterface.restructure(x, step)
    end
    y = copy(x)
    ArrayInterface.allowed_setindex!(y, ArrayInterface.allowed_getindex(x, i) + δ, i)
    return y
end

# `∂²f/∂xᵢ∂xⱼ` from the one-sided difference with steps `hi` and `hj`, and a bound on its
# roundoff error. `ε` is the relative precision of the objective values.
function _fd_quotient(f, x, p, f0, i, j, hi, hj, ε)
    xi = ArrayInterface.allowed_getindex(x, i)
    xj = ArrayInterface.allowed_getindex(x, j)
    # The steps actually taken once `x + h` is rounded.
    δi = (xi + hi) - xi
    δj = (xj + hj) - xj
    x_i = _fd_shift(x, i, δi)
    fi = f(x_i, p)
    fj = i == j ? fi : f(_fd_shift(x, j, δj), p)
    fij = f(_fd_shift(x_i, j, δj), p)
    quotient = ((fij - fi) - (fj - f0)) / (δi * δj)
    magnitude = max(
        abs(_fd_primal(f0)), abs(_fd_primal(fi)), abs(_fd_primal(fj)), abs(_fd_primal(fij))
    )
    return quotient, 4 * ε * magnitude / abs(_fd_primal(δi * δj))
end

# One Hessian entry with automatically selected steps. `hi` and `hj` are the smallest steps,
# and no step exceeds `8hmax`.
function _fd_adaptive_entry(f, x, p, f0, i, j, hi, hj, hmax, ε)
    tol = cbrt(ε)
    # Accepted absolute error for an estimate `d` whose roundoff bound is `r`.
    target(d, r) = tol * max(abs(_fd_primal(d)) - r, one(r))

    # Enlarge the step until roundoff is below the target.
    d, r = _fd_quotient(f, x, p, f0, i, j, hi, hj, ε)
    scale = one(hmax)
    maxscale = max(one(hmax), hmax / max(abs(hi), abs(hj)))
    while isfinite(_fd_primal(d)) && r > target(d, r) && scale < maxscale
        next = min(maxscale, scale * max(2, sqrt(r / target(d, r))))
        dnext, rnext = _fd_quotient(f, x, p, f0, i, j, next * hi, next * hj, ε)
        isfinite(_fd_primal(dnext)) || break
        d, r, scale = dnext, rnext, oftype(scale, next)
    end
    isfinite(_fd_primal(d)) || return d

    # Truncation check on the steps `scale / 2, scale, 2scale, ...`. Column `c` of the
    # extrapolation table has error `O(h^c)`, so doubling the step changes an entry by
    # `1 - 2^-c` of its truncation error. The error estimate of an entry is the truncation
    # error implied by that change plus its roundoff bound.
    truncation(change, c) = abs(_fd_primal(change)) * 2^c / (2^c - 1)
    d0, r0 = _fd_quotient(f, x, p, f0, i, j, scale / 2 * hi, scale / 2 * hj, ε)
    isfinite(_fd_primal(d0)) || return d
    previous = ((d0, r0),)
    best, besterr = d, truncation(d - d0, 1) + r
    for level in 1:6
        if level > 1
            # Keep every step within `8hmax`, so samples stay near `x`.
            scale * 2^(level - 1) <= 8 * maxscale || break
            d, r = _fd_quotient(
                f, x, p, f0, i, j, scale * 2^(level - 1) * hi, scale * 2^(level - 1) * hj, ε
            )
            isfinite(_fd_primal(d)) || break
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
            first(_fd_quotient(f, x, p, f0, i, j, hi, hj, ε))
        else
            hmax = max(one(Tx), min(mi, mj)) / 8
            _fd_adaptive_entry(f, x, p, f0, i, j, hi, hj, hmax, ε)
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
