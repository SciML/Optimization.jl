# Co-located SciMLBase.alg_spec metadata for OptimizationMadNLP.

SciMLBase.alg_spec(::Type{<:MadNLPOptimizer}) = SciMLBase.OptimizationAlgSpec(
    id = :madnlp,
    name = "MadNLP",
    provider = :madnlp,
    families = (:interior_point,),
    coverage = :core,
    roles = (:reference,),
    tags = (:external, :madnlp),
)
