# Public interface

## `solve`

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

!!! tip
    For evaluating functional derivatives of FMT functionals, automatic differentiation proves to be very beneficial, in particular for calculating the derivatives of the excess free energy integrand ``\Phi(\{n_\alpha(\vec{r})\})`` with respect to the weighted densities ``n_\alpha(\vec{r})``.
    The provided FMT functionals support two modes for calculating these derivatives, which can be set in the constructor with the keyword argument `dΦ_mode`.
    If this argument is set to `:analytic`, the partial derivatives of ``\Phi(\{n_\alpha(\vec{r})\})`` are evaluated via analytical expressions, provided these are implemented for the given functional.
    If `dΦ_mode` is set to `:ForwardDiff`, the partial derivatives of ``\Phi(\{n_\alpha(\vec{r})\})`` are evaluated via forward-mode automatic differentiation.
    This method is generic and only requires to implement an analytical expression for ``\Phi(\{n_\alpha(\vec{r})\})``, but *not* for its partial derivatives.
    See also the corresponding [example](@ref ForwardDiff-Example).

!!! note
    [ForwardDiff](https://github.com/JuliaDiff/ForwardDiff.jl) must be installed and loaded to use `dΦ_mode=:ForwardDiff`.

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
