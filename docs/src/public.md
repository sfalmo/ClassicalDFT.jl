# Public interface

```@docs
solve
```

## Solvers

```@autodocs
Modules = [ClassicalDFT]
Private = false
Pages = ["solvers.jl"]
Filter = t -> t !== solve
```

## Geometries

```@autodocs
Modules = [ClassicalDFT]
Private = false
Pages = ["geometries.jl"]
```

## Functionals

!!! warning
    Constructors of functionals might mutate fields of the provided geometry, e.g. to add padding at the boundary.

!!! note
    Functionals must be implemented for the given geometry, otherwise a `MethodError` is raised.
    In some cases, missing implementations are intentional:
    For instance, the [`RosenfeldFunctional`](@ref) is used for describing hard-sphere systems, and is therefore only valid in three-dimensional geometries.
    Attempting to construct it e.g. in a one-dimensional geometry will hence throw an error:
    ```jldoctest; setup = :(using ClassicalDFT)
    julia> RosenfeldFunctional(CartesianGeometry{1}(10, 0.01))
    ERROR: MethodError: no method matching (RosenfeldFunctional{T, Geom} where {T<:Real, Geom<:ClassicalDFT.AbstractGeometry{T, 3}})(::CartesianGeometry{1, Float64})
    ```

```@autodocs
Modules = [ClassicalDFT]
Private = false
Pages = ["functionals.jl"]
```

### Fundamental measure theory (FMT) functionals

```@autodocs
Modules = [ClassicalDFT]
Private = false
Pages = ["functionals/fmt.jl"]
```

### Mean-field functionals

```@autodocs
Modules = [ClassicalDFT]
Private = false
Pages = ["functionals/meanfield.jl"]
```

## Callbacks

```@autodocs
Modules = [ClassicalDFT]
Private = false
Pages = ["callbacks.jl"]
```
