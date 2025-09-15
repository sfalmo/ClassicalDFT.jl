# ClassicalDFT.jl

```math
\frac{\delta \Omega[\rho]}{\delta \rho(\vec{r})} = 0
```

A package for classical density functional theory.

## Install

```julia-repl
julia> import Pkg; Pkg.add("https://gitlab.uni-bayreuth.de/bt306964/ClassicalDFT.jl")
```

You may also `git clone` this repository and `add` or `dev` the local path.

## Features

- Implementations of common [functionals](@ref Functionals) in different [geometries](@ref Geometries)
- Simple [`solve`](@ref Solvers) interface
- Monitoring with [callbacks](@ref Callbacks)
- Easy to [extend and customize](@ref Development-guide)

## Index of public interface

```@index
Pages = ["public.md"]
```
