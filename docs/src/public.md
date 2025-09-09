# Public interface

## Solvers

```@docs
solve
```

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

!!! note
    Constructors of functionals might mutate the provided geometry (e.g. to add padding at the boundary).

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
