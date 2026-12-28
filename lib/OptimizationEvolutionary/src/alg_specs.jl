# Co-located SciMLBase.alg_spec metadata for OptimizationEvolutionary algorithms.

SciMLBase.alg_spec(::Type{<:Evolutionary.GA}) = SciMLBase.OptimizationAlgSpec(
    id = :evolutionary_ga,
    name = "Evolutionary GA",
    provider = :evolutionary,
    families = (:evolutionary,),
    coverage = :recommended,
    tags = (:external, :evolutionary),
    global_opt = true,
    derivative_free = true,
    stochastic = true,
    fixed_budget = true,
)

SciMLBase.alg_spec(::Type{<:Evolutionary.DE}) = SciMLBase.OptimizationAlgSpec(
    id = :evolutionary_de,
    name = "Evolutionary DE",
    provider = :evolutionary,
    families = (:evolutionary,),
    coverage = :recommended,
    tags = (:external, :evolutionary),
    global_opt = true,
    derivative_free = true,
    stochastic = true,
    fixed_budget = true,
)

SciMLBase.alg_spec(::Type{<:Evolutionary.ES}) = SciMLBase.OptimizationAlgSpec(
    id = :evolutionary_es,
    name = "Evolutionary ES",
    provider = :evolutionary,
    families = (:evolutionary,),
    coverage = :recommended,
    tags = (:external, :evolutionary),
    global_opt = true,
    derivative_free = true,
    stochastic = true,
    fixed_budget = true,
)

SciMLBase.alg_spec(::Type{<:Evolutionary.CMAES}) = SciMLBase.OptimizationAlgSpec(
    id = :evolutionary_cmaes,
    name = "Evolutionary CMAES",
    provider = :evolutionary,
    families = (:evolutionary,),
    coverage = :recommended,
    tags = (:external, :evolutionary),
    global_opt = true,
    derivative_free = true,
    stochastic = true,
    fixed_budget = true,
)
