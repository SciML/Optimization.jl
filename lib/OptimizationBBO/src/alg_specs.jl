# Co-located SciMLBase.alg_spec metadata for OptimizationBBO algorithms.

const _BBO_RECOMMENDED = Set(
    (
        :adaptive_de_rand_1_bin,
        :adaptive_de_rand_1_bin_radiuslimited,
        :separable_nes,
        :de_rand_2_bin,
    )
)

for method in BlackBoxOptim.SingleObjectiveMethodNames
    method_symbol = Symbol(method)
    Tname = Symbol("BBO_", method_symbol)
    spec_id = Symbol("bbo_", method_symbol)
    cov = method_symbol in _BBO_RECOMMENDED ? :recommended : :comprehensive
    @eval SciMLBase.alg_spec(::Type{<:$Tname}) = SciMLBase.OptimizationAlgSpec(
        id = $(QuoteNode(spec_id)),
        name = $(String(Tname)),
        provider = :blackboxoptim,
        families = (:evolutionary,),
        coverage = $(QuoteNode(cov)),
        tags = (:external, :blackboxoptim),
        global_opt = true,
        derivative_free = true,
        stochastic = true,
        fixed_budget = true,
    )
end
