# Co-located SciMLBase.alg_spec metadata for OptimizationOptimJL algorithms.

SciMLBase.alg_spec(::Type{<:Optim.LBFGS}) = SciMLBase.OptimizationAlgSpec(
    id = :optim_lbfgs,
    name = "LBFGS",
    provider = :optim,
    families = (:quasi_newton,),
    coverage = :core,
    roles = (:reference,),
)

SciMLBase.alg_spec(::Type{<:Optim.BFGS}) = SciMLBase.OptimizationAlgSpec(
    id = :optim_bfgs,
    name = "BFGS",
    provider = :optim,
    families = (:quasi_newton,),
    coverage = :core,
    roles = (:reference,),
)

SciMLBase.alg_spec(::Type{<:Optim.ConjugateGradient}) = SciMLBase.OptimizationAlgSpec(
    id = :optim_conjugate_gradient,
    name = "ConjugateGradient",
    provider = :optim,
    families = (:conjugate_gradient,),
    coverage = :recommended,
)

SciMLBase.alg_spec(::Type{<:Optim.Newton}) = SciMLBase.OptimizationAlgSpec(
    id = :optim_newton,
    name = "Newton",
    provider = :optim,
    families = (:newton,),
    coverage = :recommended,
)

SciMLBase.alg_spec(::Type{<:Optim.NewtonTrustRegion}) = SciMLBase.OptimizationAlgSpec(
    id = :optim_newton_trust_region,
    name = "NewtonTrustRegion",
    provider = :optim,
    families = (:newton, :trust_region),
    coverage = :recommended,
)

SciMLBase.alg_spec(::Type{<:Optim.KrylovTrustRegion}) = SciMLBase.OptimizationAlgSpec(
    id = :optim_krylov_trust_region,
    name = "KrylovTrustRegion",
    provider = :optim,
    families = (:newton, :trust_region, :krylov),
    coverage = :comprehensive,
)

SciMLBase.alg_spec(::Type{<:Optim.NelderMead}) = SciMLBase.OptimizationAlgSpec(
    id = :optim_nelder_mead,
    name = "NelderMead",
    provider = :optim,
    families = (:simplex,),
    coverage = :core,
    derivative_free = true,
)

SciMLBase.alg_spec(::Type{<:Optim.SimulatedAnnealing}) = SciMLBase.OptimizationAlgSpec(
    id = :optim_simulated_annealing,
    name = "SimulatedAnnealing",
    provider = :optim,
    families = (:metaheuristic,),
    coverage = :recommended,
    global_opt = true,
    derivative_free = true,
    stochastic = true,
    fixed_budget = true,
)

SciMLBase.alg_spec(::Type{<:Optim.ParticleSwarm}) = SciMLBase.OptimizationAlgSpec(
    id = :optim_particle_swarm,
    name = "ParticleSwarm",
    provider = :optim,
    families = (:swarm,),
    coverage = :recommended,
    global_opt = true,
    derivative_free = true,
    stochastic = true,
    fixed_budget = true,
)

SciMLBase.alg_spec(::Type{<:Optim.SAMIN}) = SciMLBase.OptimizationAlgSpec(
    id = :optim_samin,
    name = "SAMIN",
    provider = :optim,
    families = (:metaheuristic,),
    coverage = :recommended,
    global_opt = true,
    derivative_free = true,
    stochastic = true,
    fixed_budget = true,
    constructor = () -> Optim.SAMIN(verbosity = 0),
)

SciMLBase.alg_spec(::Type{<:Optim.IPNewton}) = SciMLBase.OptimizationAlgSpec(
    id = :optim_ipnewton,
    name = "IPNewton",
    provider = :optim,
    families = (:interior_point,),
    coverage = :recommended,
    tags = (:constrained_only,),
    extra = (; requires_constraints = true),
)
