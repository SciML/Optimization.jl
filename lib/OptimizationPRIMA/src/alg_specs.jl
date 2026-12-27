# Co-located SciMLBase.alg_spec metadata for OptimizationPRIMA algorithms.

SciMLBase.alg_spec(::Type{<:UOBYQA}) = SciMLBase.OptimizationAlgSpec(
    id = :prima_uobyqa,
    name = "UOBYQA",
    provider = :prima,
    families = (:trust_region,),
    coverage = :comprehensive,
    tags = (:external, :prima),
    derivative_free = true,
)

SciMLBase.alg_spec(::Type{<:NEWUOA}) = SciMLBase.OptimizationAlgSpec(
    id = :prima_newuoa,
    name = "NEWUOA",
    provider = :prima,
    families = (:trust_region,),
    coverage = :recommended,
    tags = (:external, :prima),
    derivative_free = true,
)

SciMLBase.alg_spec(::Type{<:BOBYQA}) = SciMLBase.OptimizationAlgSpec(
    id = :prima_bobyqa,
    name = "BOBYQA",
    provider = :prima,
    families = (:trust_region,),
    coverage = :recommended,
    tags = (:external, :prima),
    derivative_free = true,
)

SciMLBase.alg_spec(::Type{<:LINCOA}) = SciMLBase.OptimizationAlgSpec(
    id = :prima_lincoa,
    name = "LINCOA",
    provider = :prima,
    families = (:trust_region,),
    coverage = :comprehensive,
    tags = (:external, :prima),
    derivative_free = true,
)

SciMLBase.alg_spec(::Type{<:COBYLA}) = SciMLBase.OptimizationAlgSpec(
    id = :prima_cobyla,
    name = "COBYLA",
    provider = :prima,
    families = (:trust_region,),
    coverage = :recommended,
    tags = (:external, :prima),
    derivative_free = true,
)
