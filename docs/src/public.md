# Public interface

## Minimization

```@docs
solve
```

```@autodocs
Modules = [ClassicalDFT]
Private = false
Pages = ["minimization.jl"]
Filter = t -> t !== solve
```

## Geometries

```@autodocs
Modules = [ClassicalDFT]
Private = false
Pages = ["geometries.jl"]
```

## Functionals

!!! note
    Constructors of functionals might add padding to the coordinates of the provided geometry.
    Therefore, the returned array of [`Base.zero(geom)`](@ref) might differ in shape depending on whether it is called before or after the construction of a functional with the geometry `geom`.

```@autodocs
Modules = [ClassicalDFT]
Private = false
Pages = ["functionals.jl"]
```

### Fundamental measure theory

```@autodocs
Modules = [ClassicalDFT]
Private = false
Pages = ["functionals/fmt.jl"]
```

### Mean-field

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
