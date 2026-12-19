module OptimizationForwardDiffExt

using ADTypes: AutoForwardDiff
using DifferentiationInterface: SecondOrder
using ForwardDiff: Dual
using SciMLBase: SciMLBase
import OptimizationBase: _lag_h_state

function _lag_h_state(
        θ, ::AbstractDict{<:Any, T}, ::SecondOrder{<:AutoForwardDiff, <:AutoForwardDiff}
    ) where {T <: Dual}
    return isconcretetype(T) ? SciMLBase.promote_u0(θ, zero(T), nothing) : θ
end

end
