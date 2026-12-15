using SciMLTesting, OptimizationPETSc, JET
using Test

include(normpath(joinpath(@__DIR__, "..", "..", "..", "..", "test", "qa", "rendered_docs.jl")))

# ExplicitImports: PETSc.jl has no high-level Tao layer, so Tao is driven through the
# generated `LibPETSc` bindings, none of which are declared public; `getlib` is PETSc.jl's
# documented way to pick the Float64/Int64 library. `MPI.COMM_SELF` and `MPI.API` are
# MPI.jl API without a `public` declaration. The OptimizationBase names are used the same
# way by the other backends.
# The manual cannot load OptimizationPETSc yet: LinearSolve and NonlinearSolve, which the
# docs environment needs, restrict PETSc.jl to 0.4 through their PETSc extensions. So
# docs/src/optimization_packages/petsc.md describes the API without `@docs` blocks.
run_qa(
    OptimizationPETSc;
    explicit_imports = true,
    api_docs_kwargs = (; rendered_ignore = (:PETScTao, :TAOTRON, :TAOBNTR, :TAOBNLS, :TAOBQNLS)),
    ei_kwargs = (;
        all_qualified_accesses_are_public = (;
            ignore = (
                :API, :COMM_SELF, :KSPGetPC, :MAT_SYMMETRIC, :MAT_SYMMETRY_ETERNAL,
                :MatSetOption, :OptimizationState, :PCSetType, :PetscErrorCode,
                :TAO_CONTINUE_ITERATING, :TAO_CONVERGED_GATOL, :TAO_CONVERGED_GRTOL,
                :TAO_CONVERGED_GTTOL, :TAO_CONVERGED_MINF, :TAO_CONVERGED_STEPTOL,
                :TAO_CONVERGED_USER, :TAO_DIVERGED_MAXFCN, :TAO_DIVERGED_MAXITS,
                :TAO_DIVERGED_NAN, :TaoCreate, :TaoGetConvergedReason,
                :TaoGetIterationNumber, :TaoGetKSP, :TaoGetMaximumIterations,
                :TaoMonitorSet, :TaoSetFromOptions, :TaoSetGradient, :TaoSetHessian,
                :TaoSetMaximumIterations, :TaoSetObjective, :TaoSetObjectiveAndGradient,
                :TaoSetSolution, :TaoSetTolerances, :TaoSetType, :TaoSetVariableBounds,
                :TaoSolve, :_check_and_convert_maxiters, :getlib,
            ),
        ),
    ),
)
