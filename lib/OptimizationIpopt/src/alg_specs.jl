# Co-located SciMLBase.alg_spec metadata for OptimizationIpopt.

SciMLBase.alg_spec(::Type{<:IpoptOptimizer}) = SciMLBase.OptimizationAlgSpec(
    id = :ipopt,
    name = "Ipopt",
    provider = :ipopt,
    families = (:interior_point,),
    coverage = :core,
    roles = (:reference,),
    tags = (:external, :ipopt),
)
