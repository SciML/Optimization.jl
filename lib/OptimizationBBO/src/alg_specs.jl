# Co-located SciMLBase.alg_spec metadata for OptimizationBBO algorithms.

const _BBO_RECOMMENDED = Set(
    (
        :adaptive_de_rand_1_bin,
        :adaptive_de_rand_1_bin_radiuslimited,
        :separable_nes,
        :de_rand_2_bin,
    )
)

const _BBO_METHOD_TRAITS = Dict{Symbol, Tuple{Tuple{Vararg{Symbol}}, Bool}}(
    :generating_set_search => ((:direct_search,), false),
    :random_search => ((:random_search,), true),
    :probabilistic_descent => ((:direct_search,), true),
    :simultaneous_perturbation_stochastic_approximation => ((:stochastic_approximation,), true),
)

for method in BlackBoxOptim.SingleObjectiveMethodNames
    method_symbol = Symbol(method)
    Tname = Symbol("BBO_", method_symbol)
    spec_id = Symbol("bbo_", method_symbol)
    cov = method_symbol in _BBO_RECOMMENDED ? :recommended : :comprehensive
    fams, is_stoch = get(_BBO_METHOD_TRAITS, method_symbol, ((:evolutionary,), true))
    @eval SciMLBase.alg_spec(::Type{<:$Tname}) = SciMLBase.OptimizationAlgSpec(
        id = $(QuoteNode(spec_id)),
        name = $(String(Tname)),
        provider = :blackboxoptim,
        families = $(QuoteNode(fams)),
        coverage = $(QuoteNode(cov)),
        tags = (:external, :blackboxoptim),
        global_opt = true,
        derivative_free = true,
        stochastic = $is_stoch,
        fixed_budget = true,
    )
end
