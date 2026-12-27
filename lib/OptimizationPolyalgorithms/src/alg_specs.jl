# Co-located SciMLBase.alg_spec metadata for OptimizationPolyalgorithms.

SciMLBase.alg_spec(::Type{<:PolyOpt}) = SciMLBase.OptimizationAlgSpec(
    id = :polyopt,
    name = "PolyOpt",
    provider = :optimization,
    families = (:polyalgorithm,),
    coverage = :core,
    roles = (:reference,),
)
