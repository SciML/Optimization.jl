module OptimizationForwardDiffExt

using DifferentiationInterface, ForwardDiff
using OptimizationBase: OptimizationBase

# Finite-difference steps are selected from primal values, so duals do not perturb them.
OptimizationBase._fd_primal(v::ForwardDiff.Dual) = OptimizationBase._fd_primal(ForwardDiff.value(v))

end
