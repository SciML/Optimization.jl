# Co-located SciMLBase.alg_spec metadata for OptimizationCMAEvolutionStrategy.

SciMLBase.alg_spec(::Type{<:CMAEvolutionStrategyOpt}) = SciMLBase.OptimizationAlgSpec(
    id = :cmaes,
    name = "CMAEvolutionStrategyOpt",
    provider = :cmaes,
    families = (:evolutionary,),
    coverage = :recommended,
    tags = (:external, :cmaes),
    global_opt = true,
    derivative_free = true,
    stochastic = true,
)
