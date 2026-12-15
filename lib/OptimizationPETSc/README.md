# OptimizationPETSc.jl

[![Join the chat at https://julialang.zulipchat.com #sciml-bridged](https://img.shields.io/static/v1?label=Zulip&message=chat&color=9558b2&labelColor=389826)](https://julialang.zulipchat.com/#narrow/stream/279055-sciml-bridged)
[![Global Docs](https://img.shields.io/badge/docs-SciML-blue.svg)](https://docs.sciml.ai/Optimization/stable/)

[![ColPrac: Contributor's Guide on Collaborative Practices for Community Packages](https://img.shields.io/badge/ColPrac-Contributor%27s%20Guide-blueviolet)](https://github.com/SciML/ColPrac)
[![SciML Code Style](https://img.shields.io/static/v1?label=code%20style&message=SciML&color=9558b2&labelColor=389826)](https://github.com/SciML/SciMLStyle)

OptimizationPETSc.jl is a component package of [Optimization.jl](https://github.com/SciML/Optimization.jl) in the SciML ecosystem. While completely independent and usable on its own, users interested in the full functionality should install and use [Optimization.jl](https://github.com/SciML/Optimization.jl); this package holds the wrapper for the [Tao](https://petsc.org/release/manual/tao/) optimization solvers of [PETSc](https://petsc.org/), through [PETSc.jl](https://github.com/JuliaParallel/PETSc.jl). It requires Julia 1.12 or later.
