# Co-located SciMLBase.alg_spec metadata for OptimizationLBFGSB.

SciMLBase.alg_spec(::Type{<:LBFGSB}) = SciMLBase.OptimizationAlgSpec(
    id = :lbfgsb,
    name = "LBFGSB",
    provider = :lbfgsb,
    families = (:quasi_newton,),
    coverage = :recommended,
    tags = (:external, :lbfgsb),
)
