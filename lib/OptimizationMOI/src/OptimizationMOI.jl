module OptimizationMOI

using OptimizationBase: OptimizationBase
using MathOptInterface: MathOptInterface
using SciMLBase: SciMLBase, OptimizationFunction, OptimizationProblem, ReturnCode, init,
    reinit!, remake, solve, solve!
import ADTypes
using SciMLLogging: @SciMLMessage
using SymbolicIndexingInterface: SymbolicIndexingInterface, parameter_index,
    parameter_symbols, parameter_values, variable_index, variable_symbols
using SparseArrays: SparseArrays, SparseMatrixCSC, findnz, nonzeros
import ModelingToolkitBase
const MTK = ModelingToolkitBase
using Symbolics: Symbolics, @variables, Num
import SymbolicUtils
const SU = SymbolicUtils
using LinearAlgebra: LinearAlgebra, mul!, opnorm

# Runtime coefficient expressions resolve calls through these exported namespaces.
using OptimizationBase, MathOptInterface, SciMLBase, SymbolicIndexingInterface,
    SparseArrays, Symbolics, LinearAlgebra

const MOI = MathOptInterface

export get_dual

function SciMLBase.requiresgradient(
        opt::Union{
            MOI.AbstractOptimizer, MOI.OptimizerWithAttributes,
        }
    )
    return true
end
function SciMLBase.requireshessian(
        opt::Union{
            MOI.AbstractOptimizer, MOI.OptimizerWithAttributes,
        }
    )
    return true
end
function SciMLBase.requiresconsjac(
        opt::Union{
            MOI.AbstractOptimizer, MOI.OptimizerWithAttributes,
        }
    )
    return true
end
function SciMLBase.requiresconshess(
        opt::Union{
            MOI.AbstractOptimizer, MOI.OptimizerWithAttributes,
        }
    )
    return true
end
OptimizationBase.supports_sense(
    ::Union{MOI.AbstractOptimizer, MOI.OptimizerWithAttributes}
) = true

function SciMLBase.allowsbounds(
        opt::Union{
            MOI.AbstractOptimizer,
            MOI.OptimizerWithAttributes,
        }
    )
    return true
end
function SciMLBase.allowsconstraints(
        opt::Union{
            MOI.AbstractOptimizer,
            MOI.OptimizerWithAttributes,
        }
    )
    return true
end

function _create_new_optimizer(
        opt::MOI.OptimizerWithAttributes;
        maxiters::Union{Number, Nothing} = nothing,
        opt_verbose = OptimizationBase.DEFAULT_VERBOSE
    )
    factory = _with_maxiters(opt, maxiters, opt_verbose)
    return _create_new_optimizer(MOI.instantiate(factory, with_bridge_type = Float64))
end

function _with_maxiters(opt::MOI.OptimizerWithAttributes, maxiters, opt_verbose)
    isnothing(maxiters) && return opt
    inner = if opt.optimizer_constructor isa MOI.OptimizerWithAttributes
        _with_maxiters(opt.optimizer_constructor, maxiters, opt_verbose)
    else
        () -> _apply_maxiters!(
            MOI.instantiate(opt.optimizer_constructor), maxiters, opt_verbose
        )
    end
    return MOI.OptimizerWithAttributes(inner, opt.params)
end

function _create_new_optimizer(opt::MOI.AbstractOptimizer)
    if !MOI.is_empty(opt)
        MOI.empty!(opt) # important! ensure that the optimizer is empty
    end
    if MOI.supports_incremental_interface(opt)
        return opt
    end
    opt_setup = MOI.Utilities.CachingOptimizer(
        MOI.Utilities.UniversalFallback(
            MOI.Utilities.Model{
                Float64,
            }()
        ),
        opt
    )
    return opt_setup
end

# `MOI.SolverName` => (iteration limit attribute, value to restore if it is unset).
# `nothing` marks solvers that always report a value for the attribute.
const MAXITERS_ATTRIBUTES = Dict(
    "Ipopt" => ("max_iter", 3000),
    "Gurobi" => ("IterationLimit", nothing),
    "CPLEX" => ("CPX_PARAM_ITLIM", nothing),
    "Mosek" => ("MSK_IPAR_INTPNT_MAX_ITERATIONS", nothing),
    "OSQP" => ("max_iter", 4000),
    "ECOS" => ("maxit", 100),
    "SCS" => ("max_iters", 100_000),
    "COSMO" => ("max_iter", nothing),
    "NLopt" => ("maxeval", nothing),
)

function _maxiters_attribute(optimizer)
    name = try
        MOI.get(optimizer, MOI.SolverName())
    catch err
        err isa MOI.GetAttributeNotAllowed || rethrow()
        return nothing
    end
    return get(MAXITERS_ATTRIBUTES, name, nothing)
end

"""
    _set_maxiters!(optimizer, maxiters, opt_verbose)

Set the iteration limit of `optimizer` to `maxiters` rounded to the nearest integer and at
least 1, through the solver attribute that `MAXITERS_ATTRIBUTES` lists for the
`MOI.SolverName` of `optimizer`.
Solvers without a listed attribute emit an `:unsupported_kwargs` message instead.
"""
function _set_maxiters!(optimizer, maxiters::Number, opt_verbose)
    entry = _maxiters_attribute(optimizer)
    if isnothing(entry)
        @SciMLMessage(
            lazy"common maxiters argument is currently not used by $(typeof(optimizer)). Set number of iterations via optimizer specific keyword arguments.",
            opt_verbose, :unsupported_kwargs
        )
        return nothing
    end
    MOI.set(optimizer, MOI.RawOptimizerAttribute(first(entry)), max(1, round(Int, maxiters)))
    return nothing
end

function _apply_maxiters!(optimizer, maxiters, opt_verbose)
    if !isnothing(maxiters)
        _set_maxiters!(optimizer, maxiters, opt_verbose)
    end
    return optimizer
end

"""
    _restoring_maxiters(solve, opt, solver_args)

Return `solve()`. If `solve` applies `solver_args.maxiters` to the optimizer instance `opt`,
set the iteration limit of `opt` back afterwards, so that `maxiters` applies to one solve.
"""
function _restoring_maxiters(solve, opt::MOI.AbstractOptimizer, solver_args)
    entry = isnothing(solver_args.maxiters) ? nothing : _maxiters_attribute(opt)
    (isnothing(entry) || haskey(solver_args, Symbol(first(entry)))) && return solve()
    name, default = entry
    attr = MOI.RawOptimizerAttribute(name)
    previous = try
        MOI.get(opt, attr)
    catch err
        # Wrappers that store options in a dictionary throw for an unset one.
        unset = err isa Union{MOI.GetAttributeNotAllowed, KeyError}
        (unset && !isnothing(default)) || rethrow()
        default
    end
    try
        return solve()
    finally
        MOI.set(opt, attr, previous)
    end
end
# Each solve instantiates a new optimizer.
_restoring_maxiters(solve, ::MOI.OptimizerWithAttributes, solver_args) = solve()

function __map_optimizer_args(
        opt::Union{
            MOI.AbstractOptimizer, MOI.OptimizerWithAttributes,
        };
        maxiters::Union{Number, Nothing} = nothing,
        maxtime::Union{Number, Nothing} = nothing,
        abstol::Union{Number, Nothing} = nothing,
        reltol::Union{Number, Nothing} = nothing,
        verbose = OptimizationBase.DEFAULT_VERBOSE,
        kwargs...
    )
    # `verbose` is consumed here as a named keyword so it isn't forwarded into the
    # `kwargs` loop below, which would otherwise try to set it as a raw solver attribute.
    opt_verbose = OptimizationBase._process_verbose_param(verbose)
    # Apply maxiters before factory attributes and raw solve keywords.
    optimizer = if opt isa MOI.OptimizerWithAttributes
        _create_new_optimizer(opt; maxiters, opt_verbose)
    else
        _apply_maxiters!(_create_new_optimizer(opt), maxiters, opt_verbose)
    end
    for (key, value) in kwargs
        MOI.set(optimizer, MOI.RawOptimizerAttribute("$(key)"), value)
    end
    if !isnothing(maxtime)
        MOI.set(optimizer, MOI.TimeLimitSec(), maxtime)
    end
    if !isnothing(reltol)
        @SciMLMessage(
            lazy"common reltol argument is currently not used by $(optimizer). Set tolerances via optimizer specific keyword arguments.",
            opt_verbose, :unsupported_kwargs
        )
    end
    if !isnothing(abstol)
        @SciMLMessage(
            lazy"common abstol argument is currently not used by $(optimizer). Set tolerances via optimizer specific keyword arguments.",
            opt_verbose, :unsupported_kwargs
        )
    end
    return optimizer
end

function __moi_status_to_ReturnCode(status::MOI.TerminationStatusCode)
    if status in [
            MOI.OPTIMAL,
            MOI.LOCALLY_SOLVED,
            MOI.ALMOST_OPTIMAL,
            MOI.ALMOST_LOCALLY_SOLVED,
        ]
        return ReturnCode.Success
    elseif status in [
            MOI.INFEASIBLE,
            MOI.DUAL_INFEASIBLE,
            MOI.LOCALLY_INFEASIBLE,
            MOI.INFEASIBLE_OR_UNBOUNDED,
            MOI.ALMOST_INFEASIBLE,
            MOI.ALMOST_DUAL_INFEASIBLE,
        ]
        return ReturnCode.Infeasible
    elseif status in [
            MOI.ITERATION_LIMIT,
            MOI.NODE_LIMIT,
            MOI.SLOW_PROGRESS,
        ]
        return ReturnCode.MaxIters
    elseif status == MOI.TIME_LIMIT
        return ReturnCode.MaxTime
    elseif status in [
            MOI.OPTIMIZE_NOT_CALLED,
            MOI.NUMERICAL_ERROR,
            MOI.INVALID_MODEL,
            MOI.INVALID_OPTION,
            MOI.INTERRUPTED,
            MOI.OTHER_ERROR,
            MOI.SOLUTION_LIMIT,
            MOI.MEMORY_LIMIT,
            MOI.OBJECTIVE_LIMIT,
            MOI.NORM_LIMIT,
            MOI.OTHER_LIMIT,
        ]
        return ReturnCode.Failure
    else
        return ReturnCode.Default
    end
end

_get_variable_index_from_expr(expr::T) where {T} = throw(MalformedExprException("$expr"))
function _get_variable_index_from_expr(expr::Expr)
    _is_var_ref_expr(expr)
    return MOI.VariableIndex(expr.args[2])
end

function _is_var_ref_expr(expr::Expr)
    expr.head == :ref || throw(MalformedExprException("$expr")) # x[i]
    expr.args[1] == :x || throw(MalformedExprException("$expr"))
    return true
end

function is_eq(expr::Expr)
    expr.head == :call || throw(MalformedExprException("$expr"))
    return expr.args[1] in [:(==), :(=)]
end

function is_leq(expr::Expr)
    expr.head == :call || throw(MalformedExprException("$expr"))
    return expr.args[1] == :(<=)
end

"""
    rep_pars_vals!(expr::T, expr_map)

Replaces variable expressions of the form `:some_variable` or `:(getindex, :some_variable, j)` with
`x[i]` were `i` is the corresponding index in the state vector. Same for the parameters. The
variable/parameter pairs are provided via the `expr_map`.

Expects only expressions where the variables and parameters are of the form `:some_variable`
or `:(getindex, :some_variable, j)` or :(some_variable[j]).
"""
rep_pars_vals!(expr::T, expr_map) where {T} = expr
function rep_pars_vals!(expr::Symbol, expr_map)
    for (f, n) in expr_map
        isequal(f, expr) && return n
    end
    return expr
end
function rep_pars_vals!(expr::Expr, expr_map)
    if (expr.head == :call && expr.args[1] in (getindex, :getindex)) || (expr.head == :ref)
        for (f, n) in expr_map
            isequal(f, expr) && return n
        end
    end
    Threads.@sync for i in eachindex(expr.args)
        i == 1 && expr.head == :call && continue # first arg is the operator
        Threads.@spawn expr.args[i] = rep_pars_vals!(expr.args[i], expr_map)
    end
    return expr
end

"""
    symbolify!(e)

Ensures that a given expression is fully symbolic, e.g. no function calls.
"""
symbolify!(e) = e
function symbolify!(e::Expr)
    if e.head === :comparison
        # `lower <= f <= upper`: only the operators are callables; the bounds
        # are numeric operands and must keep their exact values.
        for i in 2:2:length(e.args)
            e.args[i] isa Symbol || (e.args[i] = Symbol(e.args[i]))
        end
    elseif !(e.args[1] isa Symbol)
        e.args[1] = Symbol(e.args[1])
    end
    symbolify!.(e.args)
    return e
end

_val_parameter(::Val{N}) where {N} = N
_val_parameter(expr) = nothing
function _val_parameter(expr::Expr)
    if expr.head == :call && length(expr.args) == 2 && expr.args[1] in (Val, :Val)
        return expr.args[2]
    end
    return nothing
end

_is_literal_pow(op) = op === :literal_pow ||
    (op isa Function && nameof(op) === :literal_pow && parentmodule(op) === Base)

_normalize_integer_powers!(expr) = expr
function _normalize_integer_powers!(expr::Expr)
    for i in eachindex(expr.args)
        expr.args[i] = _normalize_integer_powers!(expr.args[i])
    end
    if expr.head == :call && length(expr.args) == 4 &&
            _is_literal_pow(expr.args[1]) &&
            expr.args[2] in (^, :^)
        exponent = _val_parameter(expr.args[4])
        if exponent isa Integer
            base = expr.args[3]
            # Literal syntax preserves Julia's types and domains for constant bases.
            base isa Number && return eval(Expr(:call, :^, QuoteNode(base), exponent))
            return Expr(:call, :^, base, exponent)
        end
    end
    return expr
end

"""
    convert_to_expr(eq, sys; expand_expr = false, pairs_arr = expr_map(sys))

Converts the given symbolic expression to a Julia `Expr` and replaces all symbols, i.e. unknowns and
parameters with `x[i]` and `p[i]`.

# Arguments:

  - `eq`: Expression to convert
  - `sys`: Reference to the system holding the parameters and unknowns
  - `expand_expr=false`: If `true` the symbolic expression is expanded first.
"""
function convert_to_expr(eq, expr_map; expand_expr = false)
    if expand_expr
        eq = try
            Symbolics.expand(eq) # PolyForm sometimes errors
        catch e
            Symbolics.expand(eq)
        end
    end
    expr = ModelingToolkitBase.toexpr(eq)

    expr = rep_pars_vals!(expr, expr_map)
    expr = symbolify!(expr)
    return expr
end

function get_expr_map(sys)
    expr_map = Pair{Any, Expr}[]
    for var in ModelingToolkitBase.unknowns(sys), v in _scalar_elements(var)
        _push_expr_map!(expr_map, v, Expr(:ref, :x, variable_index(sys, v)))
    end
    # `p[idx]` holds a `parameter_index` of `sys`, resolved against the parameter object by
    # `_replace_parameter_indices!`; the position in `parameters(sys)` is not an index into
    # the parameter object once array parameters are present.
    for par in ModelingToolkitBase.parameters(sys), v in _scalar_elements(par)
        idx = parameter_index(sys, v)
        idx === nothing && continue
        _push_expr_map!(expr_map, v, Expr(:ref, :p, idx))
    end
    return expr_map
end

# `OptimizationBase` may already have `symbolify`d the expressions in place, turning the
# `getindex` of an array element into `:getindex`, so both forms of the key are mapped.
function _push_expr_map!(expr_map, v, target)
    key = ModelingToolkitBase.toexpr(v)
    push!(expr_map, key => target)
    key isa Expr && push!(expr_map, symbolify!(deepcopy(key)) => target)
    return expr_map
end

function _scalar_elements(var)
    elements = Symbolics.scalarize(var)
    return elements isa AbstractArray ? vec(elements) : [elements]
end

"""
Replaces every expression `:x[i]` with `:x[MOI.VariableIndex(i)]`
"""
_replace_variable_indices!(expr) = expr
function _replace_variable_indices!(expr::Expr)
    if expr.head == :ref && expr.args[1] == :x
        return Expr(:ref, :x, MOI.VariableIndex(expr.args[2]))
    end
    for i in 1:length(expr.args)
        expr.args[i] = _replace_variable_indices!(expr.args[i])
    end
    return expr
end

"""
Replaces every expression `:p[i]` with its numeric value from `p`
"""
_replace_parameter_indices!(expr, p) = expr
function _replace_parameter_indices!(expr::Expr, p)
    if expr.head == :ref && expr.args[1] == :p
        p_ = parameter_values(p, expr.args[2])
        (!isa(p_, Real) || isnan(p_) || isinf(p_)) &&
            throw(ArgumentError("Expected parameters to be real valued: $(expr.args[2]) => $p_"))
        return p_
    end
    for i in 1:length(expr.args)
        expr.args[i] = _replace_parameter_indices!(expr.args[i], p)
    end
    return expr
end

"""
Replaces calls like `:(getindex, 1, :x)` with `:(x[1])`
"""
repl_getindex!(expr::T) where {T} = expr
function repl_getindex!(expr::Expr)
    if expr.head == :call && expr.args[1] == :getindex
        return Expr(:ref, expr.args[2:end]...)
    end
    for i in 1:length(expr.args)
        expr.args[i] = repl_getindex!(expr.args[i])
    end
    return expr
end

function generate_exprs(prob::OptimizationProblem)
    f = prob.f
    if f.expr !== nothing
        return f
    end
    pobj = prob.p
    if pobj isa SciMLBase.NullParameters
        pobj = Float64[]
    end
    @assert pobj isa Vector{<:Number} """
    Unsupported parameter object type $(typeof(pobj)) for expression construction.
    """
    @variables x[1:length(prob.u0)] p[1:length(pobj)]
    obj = prob.f.f(collect(x), collect(p))
    obj_expr = SU.Code.toexpr(SU.expand(SU.unwrap(obj)))
    symbolify!(obj_expr)
    if prob.lcons === nothing && prob.ucons === nothing
        return SciMLBase.remake(f; expr = obj_expr)
    end
    if SciMLBase.isinplace(prob)
        cons_expr = zeros(Num, length(prob.lcons))
        prob.f.cons(cons_expr, collect(x), collect(p))
    else
        cons_expr = prob.f.cons(collect(x), collect(p))
    end
    cons_expr = SU.Code.toexpr.(SU.expand.(SU.unwrap.(cons_expr)))::Vector{Expr}
    for i in eachindex(cons_expr)
        cons_expr[i] = if prob.lcons[i] == prob.ucons[i]
            Expr(:call, :(==), cons_expr[i], prob.lcons[i])
        elseif isinf(prob.lcons[i])
            Expr(:call, :(<=), cons_expr[i], prob.ucons[i])
        elseif isinf(prob.ucons[i])
            Expr(:call, :(>=), cons_expr[i], prob.lcons[i])
        else
            Expr(:comparison, prob.lcons[i], :(<=), cons_expr[i], :(<=), prob.ucons[i])
        end
    end
    symbolify!(obj_expr)
    symbolify!.(cons_expr)
    newf = SciMLBase.remake(f; expr = obj_expr, cons_expr)
    return newf
end

function process_system_exprs(prob::OptimizationProblem, f::OptimizationFunction)
    return process_system_exprs(f, prob.lcons, prob.ucons)
end

function process_system_exprs(f::OptimizationFunction, lcons, ucons)
    @assert f.sys !== nothing
    expr_map = get_expr_map(f.sys)
    expr = convert_to_expr(f.expr, expr_map; expand_expr = false)
    expr = repl_getindex!(expr)
    # One entry per row of the constraint function: an array-valued constraint of
    # `f.sys` contributes one row per element, so `constraints(f.sys)` can be shorter.
    ncons = f.cons_expr === nothing ? 0 : length(f.cons_expr)
    cons_expr = Vector{Expr}(undef, ncons)
    Threads.@sync for i in 1:ncons
        Threads.@spawn if lcons[i] == ucons[i] == 0
            cons_expr[i] = Expr(
                :call, :(==),
                repl_getindex!(
                    convert_to_expr(
                        f.cons_expr[i],
                        expr_map;
                        expand_expr = false
                    )
                ), 0
            )
        else
            # MTK canonicalizes the expression form
            cons_expr[i] = Expr(
                :call, :(<=),
                repl_getindex!(
                    convert_to_expr(
                        f.cons_expr[i],
                        expr_map;
                        expand_expr = false
                    )
                ), 0
            )
        end
    end
    return expr, cons_expr
end

include("nlp.jl")
include("moi.jl")

function SciMLBase.__solve(cache::Union{MOIOptimizationCache, MOIOptimizationNLPCache})
    return _restoring_maxiters(cache.opt, cache.solver_args) do
        _solve_moi(cache)
    end
end

function SciMLBase.has_init(
        alg::Union{
            MOI.AbstractOptimizer,
            MOI.OptimizerWithAttributes,
        }
    )
    return true
end

function SciMLBase.allowscallback(
        alg::Union{
            MOI.AbstractOptimizer,
            MOI.OptimizerWithAttributes,
        }
    )
    return true
end

# Compatibility with OptimizationBase@v3
function SciMLBase.supports_opt_cache_interface(
        alg::Union{
            MOI.AbstractOptimizer,
            MOI.OptimizerWithAttributes,
        }
    )
    return true
end

function SciMLBase.__init(
        prob::OptimizationProblem,
        opt::Union{MOI.AbstractOptimizer, MOI.OptimizerWithAttributes};
        maxiters::Union{Number, Nothing} = nothing,
        maxtime::Union{Number, Nothing} = nothing,
        abstol::Union{Number, Nothing} = nothing,
        reltol::Union{Number, Nothing} = nothing,
        mtkize = false,
        dual_values = nothing,
        kwargs...
    )
    cache = if MOI.supports(_create_new_optimizer(opt), MOI.NLPBlock())
        MOIOptimizationNLPCache(
            prob,
            opt;
            maxiters,
            maxtime,
            abstol,
            reltol,
            mtkize,
            dual_values,
            kwargs...
        )
    else
        MOIOptimizationCache(prob, opt; maxiters, maxtime, abstol, reltol, dual_values, kwargs...)
    end
    return cache
end

end
