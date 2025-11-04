# Internals

## [Solvers](@id Internal-Solvers)

```@autodocs
Modules = [ClassicalDFT]
Public = false
Pages = ["solvers.jl"]
```

## [Geometries](@id Internal-Geometries)

```@autodocs
Modules = [ClassicalDFT]
Public = false
Pages = ["geometries.jl"]
```

## [Functionals](@id Internal-Functionals)

```@autodocs
Modules = [ClassicalDFT]
Public = false
Pages = ["functionals.jl", "functionals/fmt.jl", "functionals/meanfield.jl"]
```

## [Callbacks](@id Internal-Callbacks)

```@autodocs
Modules = [ClassicalDFT]
Public = false
Pages = ["callbacks.jl"]
```

## Types

```@autodocs
Modules = [ClassicalDFT]
Public = false
Pages = ["types.jl"]
```

## Convolutions

!!! tip
    The low-level convolution functions accept a convolution plan in the keyword argument `convplan`, which contains preallocated buffers and FFT plans for better performance of repeated evaluations.

```@autodocs
Modules = [ClassicalDFT]
Public = false
Pages = ["convolutions.jl"]
```

## Utils

```@autodocs
Modules = [ClassicalDFT]
Public = false
Pages = ["utils.jl"]
```
