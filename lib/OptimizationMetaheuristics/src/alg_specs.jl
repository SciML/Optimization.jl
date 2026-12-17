# Co-located SciMLBase.alg_spec metadata for OptimizationMetaheuristics algorithms.

const _METAHEURISTICS_SPECS = (
    SciMLBase.OptimizationAlgSpec(
        id = :metaheuristics_eca,
        name = "Metaheuristics ECA",
        provider = :metaheuristics,
        families = (:metaheuristic,),
        coverage = :recommended,
        tags = (:external, :metaheuristics),
        global_opt = true,
        derivative_free = true,
        stochastic = true,
        fixed_budget = true,
        constructor = () -> Metaheuristics.ECA(),
    ),
    SciMLBase.OptimizationAlgSpec(
        id = :metaheuristics_de,
        name = "Metaheuristics DE",
        provider = :metaheuristics,
        families = (:evolutionary,),
        coverage = :recommended,
        tags = (:external, :metaheuristics),
        global_opt = true,
        derivative_free = true,
        stochastic = true,
        fixed_budget = true,
        constructor = () -> Metaheuristics.DE(),
    ),
)

SciMLBase.alg_spec(::Type{Metaheuristics.Algorithm}) = _METAHEURISTICS_SPECS
SciMLBase.alg_spec(::Type{<:Metaheuristics.Algorithm{<:Metaheuristics.ECA}}) = _METAHEURISTICS_SPECS[1]
SciMLBase.alg_spec(::Type{<:Metaheuristics.Algorithm{<:Metaheuristics.DE}}) = _METAHEURISTICS_SPECS[2]

function SciMLBase.alg_spec(opt::Metaheuristics.Algorithm)
    opt.parameters isa Metaheuristics.ECA && return _METAHEURISTICS_SPECS[1]
    opt.parameters isa Metaheuristics.DE && return _METAHEURISTICS_SPECS[2]
    return nothing
end
