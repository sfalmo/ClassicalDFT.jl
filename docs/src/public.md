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
    Constructors of functionals might modify the provided geometry (e.g. to add padding at the boundary).
    Therefore, use [`coordinates(geom)`](@ref) only after the construction of a functional with the geometry `geom`.

```@autodocs
Modules = [ClassicalDFT]
Private = false
Pages = ["functionals.jl"]
```

### Fundamental measure theory (FMT)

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
