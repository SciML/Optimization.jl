# Co-located SciMLBase.alg_spec metadata for OptimizationNLopt algorithms.

const _NLOPT_SPECS = (
    SciMLBase.OptimizationAlgSpec(
        id = :nlopt_ld_lbfgs,
        name = "NLopt LD_LBFGS",
        provider = :nlopt,
        families = (:quasi_newton,),
        coverage = :core,
        roles = (:reference,),
        tags = (:external, :nlopt),
        solve_kwargs = (; reltol = 1.0e-8),
        constructor = () -> NLopt.LD_LBFGS(),
    ),
    SciMLBase.OptimizationAlgSpec(
        id = :nlopt_ln_bobyqa,
        name = "NLopt LN_BOBYQA",
        provider = :nlopt,
        families = (:trust_region,),
        coverage = :recommended,
        tags = (:external, :nlopt),
        derivative_free = true,
        solve_kwargs = (; reltol = 1.0e-8),
        constructor = () -> NLopt.LN_BOBYQA(),
    ),
    SciMLBase.OptimizationAlgSpec(
        id = :nlopt_ld_slsqp,
        name = "NLopt LD_SLSQP",
        provider = :nlopt,
        families = (:sqp,),
        coverage = :recommended,
        tags = (:external, :nlopt),
        solve_kwargs = (; reltol = 1.0e-8),
        constructor = () -> NLopt.LD_SLSQP(),
    ),
    SciMLBase.OptimizationAlgSpec(
        id = :nlopt_auglag_lbfgs,
        name = "NLopt AUGLAG (LD_LBFGS)",
        provider = :nlopt,
        families = (:augmented_lagrangian,),
        coverage = :recommended,
        tags = (:external, :nlopt),
        solve_kwargs = (; reltol = 1.0e-8, local_method = NLopt.LD_LBFGS()),
        constructor = () -> NLopt.AUGLAG(),
    ),
    SciMLBase.OptimizationAlgSpec(
        id = :nlopt_gn_crs2_lm,
        name = "NLopt GN_CRS2_LM",
        provider = :nlopt,
        families = (:global_search,),
        coverage = :recommended,
        tags = (:external, :nlopt),
        global_opt = true,
        derivative_free = true,
        stochastic = true,
        solve_kwargs = (; reltol = 1.0e-8),
        constructor = () -> NLopt.GN_CRS2_LM(),
    ),
    SciMLBase.OptimizationAlgSpec(
        id = :nlopt_gn_direct,
        name = "NLopt GN_DIRECT",
        provider = :nlopt,
        families = (:global_search,),
        coverage = :recommended,
        tags = (:external, :nlopt),
        global_opt = true,
        derivative_free = true,
        solve_kwargs = (; reltol = 1.0e-8),
        constructor = () -> NLopt.GN_DIRECT(),
    ),
    SciMLBase.OptimizationAlgSpec(
        id = :nlopt_gn_esch,
        name = "NLopt GN_ESCH",
        provider = :nlopt,
        families = (:evolutionary,),
        coverage = :comprehensive,
        tags = (:external, :nlopt),
        global_opt = true,
        derivative_free = true,
        stochastic = true,
        fixed_budget = true,
        solve_kwargs = (; reltol = 1.0e-8),
        constructor = () -> NLopt.GN_ESCH(),
    ),
)

SciMLBase.alg_spec(::Type{<:NLopt.Algorithm}) = _NLOPT_SPECS

function SciMLBase.alg_spec(opt::NLopt.Algorithm)
    opt === NLopt.LD_LBFGS && return _NLOPT_SPECS[1]
    opt === NLopt.LN_BOBYQA && return _NLOPT_SPECS[2]
    opt === NLopt.LD_SLSQP && return _NLOPT_SPECS[3]
    opt === NLopt.AUGLAG && return _NLOPT_SPECS[4]
    opt === NLopt.GN_CRS2_LM && return _NLOPT_SPECS[5]
    opt === NLopt.GN_DIRECT && return _NLOPT_SPECS[6]
    opt === NLopt.GN_ESCH && return _NLOPT_SPECS[7]
    return nothing
end

SciMLBase.alg_spec(opt::NLopt.Opt) = SciMLBase.alg_spec(opt.algorithm)
