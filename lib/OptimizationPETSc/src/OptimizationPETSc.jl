module OptimizationPETSc

# Not re-exported: the optimization API comes from `Optimization`/`OptimizationBase`,
# which the user loads directly. This package's public surface is its own solvers.
using OptimizationBase: OptimizationBase, OptimizationCache, AutoSparse, AutoSymbolics
using SciMLBase: SciMLBase, ReturnCode
using PETSc: PETSc, LibPETSc
using MPI: MPI
using SparseArrays: AbstractSparseMatrix, SparseMatrixCSC, findnz, nnz, nonzeros, nzrange,
    rowvals, sparse
using Libdl: Libdl

export PETScTao, TAOTRON, TAOBNTR, TAOBNLS, TAOBQNLS

"""
    PETScTao(type; options...)

The PETSc [Tao](https://petsc.org/release/manual/tao/) solver `type`: one of the bounded
types `"bntr"`, `"bnls"`, `"bntl"`, `"tron"`, `"bqnls"`, `"bqnktr"`, `"bqnktl"`,
`"blmvm"`, `"bncg"`, or the unconstrained types `"nls"`, `"ntr"`, `"lmvm"`,
`"cg"`. Box constraints (`lb`, `ub`) need a bounded type;
general constraints are not supported. The problem runs serially in Float64.

Each keyword becomes the PETSc option `-key value` for this solve only, so any Tao, KSP or
PC option can be given, e.g. `PETScTao("bntr"; tao_bnk_pc_type = "jacobi")`. A value of
`nothing` gives a flag (`tao_view = nothing`). These options take precedence over the
defaults and common arguments below. Each solve reads only its own options: global PETSc
options (command line, `PETSC_OPTIONS`, `PETSc.initialize(...; options)`) do not reach it.

# Defaults

  - `bnls`, `bntr` and `bntl` precondition the Newton step with an incomplete Cholesky
    factorization (`icc`) of the exact Hessian instead of Tao's default `lmvm`, a
    quasi-Newton approximation that ignores it. Override with `tao_bnk_pc_type`.
  - Without `maxiters`, the iteration limit is at least 1000. Tao's own default is 50 for
    the Newton types, which moderately hard problems exceed.

# Common arguments

  - `maxiters`: maximum number of iterations (`-tao_max_it`).
  - `abstol`: absolute tolerance on the gradient norm (`-tao_gatol`).
  - `reltol`: tolerance on the gradient norm relative to the objective (`-tao_grtol`).
  - `maxtime`: wall-clock limit in seconds, checked once per iteration; returns
    `ReturnCode.MaxTime`.
  - `callback`: called with an `OptimizationState` at the start and after each iteration
    (`bntr` reports iteration 0 twice when its trust-region initialization accepts a better
    point); returning `true` stops the solve with `ReturnCode.Terminated`.

An Inf or NaN objective at `u0` raises a `PetscError`; at later trial points the outcome
depends on the type.

Solves run one at a time (PETSc's options and error-handler stacks are global), and
require Julia 1.12 or later (PETSc.jl 0.5).
"""
struct PETScTao{O <: NamedTuple}
    type::String
    options::O
    function PETScTao(type::AbstractString, options::NamedTuple)
        type in SUPPORTED_TYPES || throw(
            ArgumentError("PETScTao supports the Tao types $(join(SUPPORTED_TYPES, ", ")); got \"$type\"")
        )
        # The traits (bounds, Hessian) follow `type`, so the type cannot change through
        # options. PETSc matches option names without regard to case.
        any(k -> lowercase(String(k)) == "tao_type", keys(options)) &&
            throw(ArgumentError("give the Tao type as the first argument of PETScTao, not as `tao_type`"))
        return new{typeof(options)}(String(type), options)
    end
end
PETScTao(type::AbstractString; options...) = PETScTao(type, NamedTuple(options))

"""
    TAOTRON(; options...)

Trust-region Newton with gradient projection (TRON) for bound-constrained problems with
an exact Hessian; the fastest of these types on large sparse problems. Same as
`PETScTao("tron"; options...)`.
"""
TAOTRON(; options...) = PETScTao("tron"; options...)

"""
    TAOBNTR(; options...)

Bounded Newton trust region: each step solves the Newton system on the free variables
with a Steihaug-Toint CG (`stcg`) inside a trust region. Same as `PETScTao("bntr"; options...)`.
"""
TAOBNTR(; options...) = PETScTao("bntr"; options...)

"""
    TAOBNLS(; options...)

Bounded Newton line search: Newton step by `stcg` on the free variables, then a
More-Thuente line search. Same as `PETScTao("bnls"; options...)`.
"""
TAOBNLS(; options...) = PETScTao("bnls"; options...)

"""
    TAOBQNLS(; options...)

Bounded quasi-Newton line search with a limited-memory BFGS approximation of the
Hessian; uses gradients only. Same as `PETScTao("bqnls"; options...)`.
"""
TAOBQNLS(; options...) = PETScTao("bqnls"; options...)

# Tao types that honor variable bounds; the unconstrained ones ignore them without a word
const BOUNDED_TYPES = ("bntr", "bnls", "bntl", "tron", "bqnls", "bqnktr", "bqnktl", "blmvm", "bncg")
# Left out: types that minimize something other than the objective (owlqn and bmrm add a
# regularizer; gpcg and bqpip minimize the quadratic model from one Hessian), need
# constraints, residuals or a shell, fail on nonquadratic problems (bqnkls in PETSc 3.25),
# drop the gradient Vec without destroying it (nm in PETSc 3.25), or can segfault in
# MatSolve after a failed line search (ntl in PETSc 3.25 and 3.26)
const SUPPORTED_TYPES = (BOUNDED_TYPES..., "nls", "ntr", "lmvm", "cg")
# Tao types that call the Hessian callback
const HESSIAN_TYPES = ("nls", "ntr", "bnls", "bntr", "bntl", "tron")
# BNK sets an lmvm PC, which never looks at the Hessian. The other Newton types fall back
# to PETSc's default PC, which already factors it.
const ICC_TYPES = ("bnls", "bntr", "bntl")
const DEFAULT_MAXITERS = 1000
const SOLVE_LOCK = ReentrantLock()

_needs_hessian(opt::PETScTao) = opt.type in HESSIAN_TYPES

SciMLBase.allowsbounds(opt::PETScTao) = opt.type in BOUNDED_TYPES
SciMLBase.allowscallback(::PETScTao) = true
SciMLBase.has_init(::PETScTao) = true
SciMLBase.requiresgradient(::PETScTao) = true
SciMLBase.allowsfg(::PETScTao) = true
SciMLBase.requireshessian(opt::PETScTao) = _needs_hessian(opt)

const _Err = LibPETSc.PetscErrorCode
# What a callback returns after a Julia exception. PETSc raises its own errors with other
# codes (it uses 1 only to pass on an error already reported), so the error handler can
# keep PETSc from printing a traceback for it.
const _ERR_CALLBACK = _Err(1)
# PETSC_INFINITY: Tao treats bounds at or beyond it as absent
const _PETSC_INF = floatmax(Float64) / 4

# The buffer the Hessian is evaluated into, and where its entries go in PETSc's values
struct HessianStorage{H}
    H::H                             # dense Matrix, or SparseMatrixCSC with the prototype's pattern
    S::SparseMatrixCSC{Float64, Int} # PETSc's pattern: H's, symmetrized, plus the diagonal
    colptr::Vector{Int}              # H's pattern when `map` was built
    rowval::Vector{Int}
    map::Vector{Int}                 # positions in S of each stored entry of H, then of its mirror
end

mutable struct TaoContext{C, U, H}
    cache::C
    lib::Ptr{Cvoid}
    u::U                  # iterate, in the type of u0
    g::U                  # gradient, in the type of u0
    last_u::U             # iterate at the last monitor call, and Tao's objective there
    last_f::Float64
    buf::Vector{Float64}  # staging between PETSc arrays and u/g
    hess::H               # Nothing or a HessianStorage
    livep::Bool           # pass cache.p to the derivative closures
    fevals::Int
    gevals::Int
    hevals::Int
    t0::Float64
    maxtime::Float64
    timed_out::Bool
    exception::Any
end

const OBJECTIVE_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const GRADIENT_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const OBJGRAD_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const HESSIAN_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const MONITOR_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const ERROR_HANDLER_PTR = Ref{Ptr{Cvoid}}(C_NULL)

_ctx(p::Ptr{Cvoid}) = unsafe_pointer_to_objref(p)::TaoContext

# The callbacks get raw handles, so they call PETSc through the library a solve opened
_sym(ctx::TaoContext, name::Symbol) = Libdl.dlsym(ctx.lib, name)
_check(code, name) = code == 0 || error("PETSc $name failed with error code $code")

# The derivative closures default to the parameters they were built with; pass the live
# ones so `reinit!(cache; p)` reaches them. Symbolic closures take no `p` (as in
# OptimizationIpopt).
function _accepts_live_p(cache)
    adtype = cache.f.adtype
    return !(
        adtype isa AutoSymbolics ||
            (adtype isa AutoSparse && adtype.dense_ad isa AutoSymbolics) ||
            cache.p === nothing || cache.p isa SciMLBase.NullParameters
    )
end
_grad!(ctx, g, u) = ctx.livep ? ctx.cache.f.grad(g, u, ctx.cache.p) : ctx.cache.f.grad(g, u)
_fg!(ctx, g, u) = ctx.livep ? ctx.cache.f.fg(g, u, ctx.cache.p) : ctx.cache.f.fg(g, u)
_hess!(ctx, H, u) = ctx.livep ? ctx.cache.f.hess(H, u, ctx.cache.p) : ctx.cache.f.hess(H, u)

# PETSc is C and cannot unwind a Julia frame: keep the first exception for __solve to rethrow
function _fail!(ctx::TaoContext, e)
    ctx.exception === nothing && (ctx.exception = e)
    return _ERR_CALLBACK
end

function _read!(ctx::TaoContext, v::Ptr{Cvoid})
    a = Ref{Ptr{Float64}}(C_NULL)
    _check(
        ccall(_sym(ctx, :VecGetArrayRead), _Err, (Ptr{Cvoid}, Ptr{Ptr{Float64}}), v, a),
        :VecGetArrayRead
    )
    unsafe_copyto!(pointer(ctx.buf), a[], length(ctx.buf))
    _check(
        ccall(_sym(ctx, :VecRestoreArrayRead), _Err, (Ptr{Cvoid}, Ptr{Ptr{Float64}}), v, a),
        :VecRestoreArrayRead
    )
    copyto!(ctx.u, ctx.buf)
    return ctx.u
end

function _write!(ctx::TaoContext, v::Ptr{Cvoid}, src)
    copyto!(ctx.buf, src)
    a = Ref{Ptr{Float64}}(C_NULL)
    _check(
        ccall(_sym(ctx, :VecGetArrayWrite), _Err, (Ptr{Cvoid}, Ptr{Ptr{Float64}}), v, a),
        :VecGetArrayWrite
    )
    unsafe_copyto!(a[], pointer(ctx.buf), length(ctx.buf))
    _check(
        ccall(_sym(ctx, :VecRestoreArrayWrite), _Err, (Ptr{Cvoid}, Ptr{Ptr{Float64}}), v, a),
        :VecRestoreArrayWrite
    )
    return nothing
end

# PetscErrorCode (*)(Tao, Vec x, PetscReal *f, void *ctx)
function _objective(::Ptr{Cvoid}, x::Ptr{Cvoid}, f::Ptr{Float64}, p::Ptr{Cvoid})
    ctx = _ctx(p)
    try
        u = _read!(ctx, x)
        unsafe_store!(f, Float64(first(ctx.cache.f(u, ctx.cache.p))))
        ctx.fevals += 1
        return _Err(0)
    catch e
        return _fail!(ctx, e)
    end
end

# PetscErrorCode (*)(Tao, Vec x, Vec g, void *ctx)
function _gradient(::Ptr{Cvoid}, x::Ptr{Cvoid}, g::Ptr{Cvoid}, p::Ptr{Cvoid})
    ctx = _ctx(p)
    try
        _grad!(ctx, ctx.g, _read!(ctx, x))
        _write!(ctx, g, ctx.g)
        ctx.gevals += 1
        return _Err(0)
    catch e
        return _fail!(ctx, e)
    end
end

# PetscErrorCode (*)(Tao, Vec x, PetscReal *f, Vec g, void *ctx)
function _objgrad(::Ptr{Cvoid}, x::Ptr{Cvoid}, f::Ptr{Float64}, g::Ptr{Cvoid}, p::Ptr{Cvoid})
    ctx = _ctx(p)
    try
        y = _fg!(ctx, ctx.g, _read!(ctx, x))
        unsafe_store!(f, Float64(first(y)))
        _write!(ctx, g, ctx.g)
        ctx.fevals += 1
        ctx.gevals += 1
        return _Err(0)
    catch e
        return _fail!(ctx, e)
    end
end

# PETSc's AIJ values are stored by row. The PETSc pattern is symmetric, so row r holds the
# same column indices as column r of its CSC form, in the same order.
function _copy_hessian!(vals, hs::HessianStorage{Matrix{Float64}})
    H = hs.H
    n = size(H, 1)
    @inbounds for r in 1:n, c in 1:n
        vals[(r - 1) * n + c] = H[r, c]
    end
    return vals
end

function _copy_hessian!(vals, hs::HessianStorage{SparseMatrixCSC{Float64, Int}})
    H = hs.H
    nz = nonzeros(H)
    fill!(vals, 0.0)
    if H.colptr == hs.colptr && rowvals(H) == hs.rowval
        m = length(nz)
        @inbounds for k in 1:m
            vals[hs.map[k]] = nz[k]
            vals[hs.map[m + k]] = nz[k]
        end
    else
        # `hess` changed H's pattern: place each stored entry by its coordinates
        rv = rowvals(H)
        for j in axes(H, 2), k in nzrange(H, j)
            vals[_position(hs.S, rv[k], j)] = nz[k]
            vals[_position(hs.S, j, rv[k])] = nz[k]
        end
    end
    return vals
end

# PetscErrorCode (*)(Tao, Vec x, Mat H, Mat Hpre, void *ctx); H and Hpre are the same Mat
function _hessian(::Ptr{Cvoid}, x::Ptr{Cvoid}, H::Ptr{Cvoid}, ::Ptr{Cvoid}, p::Ptr{Cvoid})
    ctx = _ctx(p)
    try
        _hess!(ctx, ctx.hess.H, _read!(ctx, x))
        a = Ref{Ptr{Float64}}(C_NULL)
        _check(
            ccall(_sym(ctx, :MatSeqAIJGetArray), _Err, (Ptr{Cvoid}, Ptr{Ptr{Float64}}), H, a),
            :MatSeqAIJGetArray
        )
        try
            _copy_hessian!(unsafe_wrap(Array, a[], nnz(ctx.hess.S)), ctx.hess)
        finally
            ccall(_sym(ctx, :MatSeqAIJRestoreArray), _Err, (Ptr{Cvoid}, Ptr{Ptr{Float64}}), H, a)
        end
        ctx.hevals += 1
        return _Err(0)
    catch e
        return _fail!(ctx, e)
    end
end

# PetscErrorCode (*)(Tao, void *ctx): runs at the start and after each iteration
function _monitor(tao::Ptr{Cvoid}, p::Ptr{Cvoid})
    ctx = _ctx(p)
    try
        it, f = Ref{Int64}(0), Ref{Float64}(0)
        gnorm, cnorm, xdiff = Ref{Float64}(0), Ref{Float64}(0), Ref{Float64}(0)
        reason = Ref{Cint}(0)
        _check(
            ccall(
                _sym(ctx, :TaoGetSolutionStatus), _Err,
                (Ptr{Cvoid}, Ptr{Int64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Cint}),
                tao, it, f, gnorm, cnorm, xdiff, reason,
            ), :TaoGetSolutionStatus
        )
        x = Ref{Ptr{Cvoid}}(C_NULL)
        _check(ccall(_sym(ctx, :TaoGetSolution), _Err, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}), tao, x), :TaoGetSolution)
        u = copy(_read!(ctx, x[]))
        copyto!(ctx.last_u, u)
        ctx.last_f = f[]
        # Tao minimizes the negated objective under MaxSense; callbacks get the user's
        obj = ctx.cache.sense === OptimizationBase.MaxSense ? -f[] : f[]
        state = OptimizationBase.OptimizationState(; iter = Int(it[]), u, objective = obj, p = ctx.cache.p)
        halt = ctx.cache.callback(state, obj)
        halt isa Bool || error(
            "The callback should return a boolean `halt` for whether to stop the optimization process."
        )
        # Leave a reason Tao already set (converged at this iterate) alone
        reason[] == Cint(LibPETSc.TAO_CONTINUE_ITERATING) || return _Err(0)
        if !halt && time() - ctx.t0 >= ctx.maxtime
            ctx.timed_out = halt = true
        end
        if halt
            _check(
                ccall(
                    _sym(ctx, :TaoSetConvergedReason), _Err, (Ptr{Cvoid}, Cint),
                    tao, Cint(LibPETSc.TAO_CONVERGED_USER),
                ), :TaoSetConvergedReason
            )
        end
        return _Err(0)
    catch e
        return _fail!(ctx, e)
    end
end

# PetscErrorHandler; `traceback` is PetscTraceBackErrorHandler. Printing nothing for a
# callback's exception also stops PETSc opening its next real error with "a new error
# after a previous error".
function _error_handler(
        comm::MPI.API.MPI_Comm, line::Cint, fun::Ptr{Cchar}, file::Ptr{Cchar}, n::_Err,
        p::Cint, mess::Ptr{Cchar}, traceback::Ptr{Cvoid},
    )::_Err
    n == _ERR_CALLBACK && return n
    return ccall(
        traceback, _Err,
        (MPI.API.MPI_Comm, Cint, Ptr{Cchar}, Ptr{Cchar}, _Err, Cint, Ptr{Cchar}, Ptr{Cvoid}),
        comm, line, fun, file, n, p, mess, C_NULL,
    )
end

function __init__()
    OBJECTIVE_PTR[] = @cfunction(_objective, _Err, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Float64}, Ptr{Cvoid}))
    GRADIENT_PTR[] = @cfunction(_gradient, _Err, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}))
    OBJGRAD_PTR[] = @cfunction(
        _objgrad, _Err, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Float64}, Ptr{Cvoid}, Ptr{Cvoid})
    )
    HESSIAN_PTR[] = @cfunction(
        _hessian, _Err, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid})
    )
    MONITOR_PTR[] = @cfunction(_monitor, _Err, (Ptr{Cvoid}, Ptr{Cvoid}))
    ERROR_HANDLER_PTR[] = @cfunction(
        _error_handler, _Err,
        (MPI.API.MPI_Comm, Cint, Ptr{Cchar}, Ptr{Cchar}, _Err, Cint, Ptr{Cchar}, Ptr{Cvoid})
    )
    return nothing
end

function map_retcode(reason, timed_out)
    reason in (
        LibPETSc.TAO_CONVERGED_GATOL, LibPETSc.TAO_CONVERGED_GRTOL,
        LibPETSc.TAO_CONVERGED_GTTOL, LibPETSc.TAO_CONVERGED_STEPTOL,
        LibPETSc.TAO_CONVERGED_MINF,
    ) && return ReturnCode.Success
    reason == LibPETSc.TAO_CONVERGED_USER &&
        return timed_out ? ReturnCode.MaxTime : ReturnCode.Terminated
    reason in (LibPETSc.TAO_DIVERGED_MAXITS, LibPETSc.TAO_DIVERGED_MAXFCN) &&
        return ReturnCode.MaxIters
    reason == LibPETSc.TAO_DIVERGED_NAN && return ReturnCode.Unstable
    return ReturnCode.Failure  # LS_FAILURE, TR_REDUCTION, DIVERGED_USER
end

# Position of entry (i, j) in the CSC storage of S
function _position(S::SparseMatrixCSC, i, j)
    r = S.colptr[j]:(S.colptr[j + 1] - 1)
    k = first(r) + searchsortedfirst(view(S.rowval, r), i) - 1
    (k in r && S.rowval[k] == i) ||
        error("the Hessian has an entry at ($i, $j), outside its hess_prototype")
    return k
end

# The buffer the Hessian is evaluated into, PETSc's pattern, and the map between them.
# PETSc gets the symmetrized pattern plus the diagonal: BNK shifts the diagonal in place,
# and ICC needs it.
function _hessian_storage(proto, n)
    proto === nothing || size(proto) == (n, n) ||
        throw(DimensionMismatch("hess_prototype is $(size(proto)), expected ($n, $n)"))
    if proto === nothing || proto isa Matrix
        return HessianStorage(zeros(n, n), sparse(ones(n, n)), Int[], Int[], Int[])
    end
    # A wrapper such as Symmetric would get a buffer of another type than `hess` expects
    proto isa AbstractSparseMatrix || throw(
        ArgumentError(
            "PETScTao needs hess_prototype to be a sparse matrix, a Matrix or nothing, " *
                "got $(typeof(proto))"
        )
    )
    H = SparseMatrixCSC{Float64, Int}(proto)
    I, J, _ = findnz(H)
    S = sparse([I; J; 1:n], [J; I; 1:n], 1.0, n, n)
    m = length(I)
    hess_map = Vector{Int}(undef, 2m)
    for k in 1:m
        hess_map[k] = _position(S, I[k], J[k])
        hess_map[m + k] = _position(S, J[k], I[k])
    end
    return HessianStorage(H, S, copy(H.colptr), copy(rowvals(H)), hess_map)
end

_option_value(v::Bool) = string(v)
_option_value(v) = v

function SciMLBase.__solve(cache::OptimizationCache{O}) where {O <: PETScTao}
    return lock(() -> _solve(cache), SOLVE_LOCK)
end

function _solve(cache)
    u0 = cache.reinit_cache.u0
    eltype(u0) == Float64 ||
        throw(ArgumentError("PETScTao needs a Float64 u0, got $(eltype(u0))"))
    SciMLBase.isinplace(cache) || throw(
        ArgumentError("PETScTao needs an in-place OptimizationFunction, got OptimizationFunction{false}")
    )
    cache.f.grad === nothing && cache.f.fg === nothing && throw(
        ArgumentError("PETScTao needs a gradient: give an AD backend, `grad` or `fg`")
    )
    _needs_hessian(cache.opt) && cache.f.hess === nothing && throw(
        ArgumentError("PETScTao(\"$(cache.opt.type)\") needs a Hessian: give an AD backend or `hess`")
    )
    # OptimizationProblem requires both bounds or neither
    bounds = cache.lb === nothing ? nothing :
        (Vector{Float64}(vec(cache.lb)), Vector{Float64}(vec(cache.ub)))
    bounds === nothing || all(bounds[1] .<= bounds[2]) ||
        throw(ArgumentError("PETScTao needs lb <= ub"))
    maxiters = OptimizationBase._check_and_convert_maxiters(cache.solver_args.maxiters)
    maxtime = cache.solver_args.maxtime
    abstol, reltol = cache.solver_args.abstol, cache.solver_args.reltol

    pl = PETSc.getlib(; PetscScalar = Float64, PetscInt = Int64)
    PETSc.isinitialized(pl) || PETSc.initialize(pl)
    opt = cache.opt
    n = length(u0)
    hs = _needs_hessian(opt) ? _hessian_storage(cache.f.hess_prototype, n) : nothing

    lib = Libdl.dlopen(pl.petsc_library)
    tao = x = gvec = xl = xu = Hmat = opts = nothing
    try
        ctx = TaoContext(
            cache, lib, copyto!(similar(u0), u0), similar(u0), fill!(similar(u0), NaN), NaN,
            zeros(n), hs,
            _accepts_live_p(cache), 0, 0, 0, time(),
            maxtime === nothing ? Inf : Float64(maxtime), false, nothing,
        )
        xarr = copyto!(Vector{Float64}(undef, n), u0)
        x = PETSc.PetscVec(pl, xarr)
        gvec = PETSc.PetscVec(pl, zeros(n))
        opts = PETSc.PetscOptions(pl)
        for (k, v) in pairs(opt.options)
            opts[k] = _option_value(v)
        end
        tao = LibPETSc.TaoCreate(pl, MPI.COMM_SELF)
        GC.@preserve ctx begin
            ctxptr = pointer_from_objref(ctx)
            LibPETSc.TaoSetType(pl, tao, opt.type)
            LibPETSc.TaoSetSolution(pl, tao, x)
            # Tao uses whichever of these exist for each kind of evaluation
            LibPETSc.TaoSetObjective(pl, tao, OBJECTIVE_PTR[], ctxptr)
            if cache.f.grad !== nothing
                LibPETSc.TaoSetGradient(pl, tao, gvec, GRADIENT_PTR[], ctxptr)
            end
            if cache.f.fg !== nothing
                LibPETSc.TaoSetObjectiveAndGradient(pl, tao, gvec, OBJGRAD_PTR[], ctxptr)
            end
            if hs !== nothing
                Hmat = PETSc.PetscMat(pl, hs.S)
                LibPETSc.MatSetOption(pl, Hmat, LibPETSc.MAT_SYMMETRIC, LibPETSc.PETSC_TRUE)
                LibPETSc.MatSetOption(pl, Hmat, LibPETSc.MAT_SYMMETRY_ETERNAL, LibPETSc.PETSC_TRUE)
                LibPETSc.TaoSetHessian(pl, tao, Hmat, Hmat, HESSIAN_PTR[], ctxptr)
            end
            if bounds !== nothing
                xl = PETSc.PetscVec(pl, clamp.(bounds[1], -_PETSC_INF, _PETSC_INF))
                xu = PETSc.PetscVec(pl, clamp.(bounds[2], -_PETSC_INF, _PETSC_INF))
                LibPETSc.TaoSetVariableBounds(pl, tao, xl, xu)
            end

            if opt.type in ICC_TYPES
                pc = LibPETSc.KSPGetPC(pl, LibPETSc.TaoGetKSP(pl, tao))
                LibPETSc.PCSetType(pl, pc, "icc")
            end
            max_it = maxiters === nothing ?
                max(LibPETSc.TaoGetMaximumIterations(pl, tao), DEFAULT_MAXITERS) : maxiters
            LibPETSc.TaoSetMaximumIterations(pl, tao, Int64(max_it))
            if abstol !== nothing || reltol !== nothing
                current = Float64(LibPETSc.PETSC_CURRENT)
                LibPETSc.TaoSetTolerances(
                    pl, tao, abstol === nothing ? current : Float64(abstol),
                    reltol === nothing ? current : Float64(reltol), current,
                )
            end

            _check(
                ccall(
                    Libdl.dlsym(lib, :PetscPushErrorHandler), _Err, (Ptr{Cvoid}, Ptr{Cvoid}),
                    ERROR_HANDLER_PTR[], Libdl.dlsym(lib, :PetscTraceBackErrorHandler),
                ), :PetscPushErrorHandler
            )
            try
                PETSc.with_options(opts) do
                    LibPETSc.TaoSetFromOptions(pl, tao)
                    # After the options, so -tao_monitor_cancel cannot remove it
                    LibPETSc.TaoMonitorSet(pl, tao, MONITOR_PTR[], ctxptr, C_NULL)
                    LibPETSc.TaoSolve(pl, tao)
                end
            catch
                ctx.exception === nothing && rethrow()
            finally
                ccall(Libdl.dlsym(lib, :PetscPopErrorHandler), _Err, ())
            end
            ctx.exception === nothing || throw(ctx.exception)
        end
        reason = LibPETSc.TaoGetConvergedReason(pl, tao)
        iters = Int(LibPETSc.TaoGetIterationNumber(pl, tao))
        u = copyto!(similar(u0), PETSc.with_local_array!(copy, x; write = false))
        # Some types move x after their last monitor call (bnk's BNCG steps, failed blmvm
        # and bncg line searches); only then is the objective evaluated again
        objective = if isequal(u, ctx.last_u)
            ctx.last_f
        else
            ctx.fevals += 1
            first(cache.f(u, cache.p))
        end
        stats = OptimizationBase.OptimizationStats(;
            iterations = iters, time = time() - ctx.t0, fevals = ctx.fevals,
            gevals = ctx.gevals, hevals = ctx.hevals,
        )
        return SciMLBase.build_solution(
            cache, cache.opt, u, objective;
            retcode = map_retcode(reason, ctx.timed_out), stats, original = reason,
        )
    finally
        for obj in (tao, x, gvec, xl, xu, Hmat, opts)
            obj === nothing || PETSc.destroy!(obj)
        end
        Libdl.dlclose(lib)
    end
end

end
