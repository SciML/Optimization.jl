# Co-located SciMLBase.alg_spec metadata for OptimizationOptimisers rules.

SciMLBase.alg_spec(::Type{<:Optimisers.Adam}) = SciMLBase.OptimizationAlgSpec(
    id = :optimisers_adam,
    name = "Adam",
    provider = :optimisers,
    families = (:first_order,),
    coverage = :core,
    stochastic = true,
    fixed_budget = true,
)

SciMLBase.alg_spec(::Type{<:Optimisers.AdamW}) = SciMLBase.OptimizationAlgSpec(
    id = :optimisers_adamw,
    name = "AdamW",
    provider = :optimisers,
    families = (:first_order,),
    coverage = :recommended,
    stochastic = true,
    fixed_budget = true,
)

SciMLBase.alg_spec(::Type{<:Optimisers.RMSProp}) = SciMLBase.OptimizationAlgSpec(
    id = :optimisers_rmsprop,
    name = "RMSProp",
    provider = :optimisers,
    families = (:first_order,),
    coverage = :recommended,
    stochastic = true,
    fixed_budget = true,
)
