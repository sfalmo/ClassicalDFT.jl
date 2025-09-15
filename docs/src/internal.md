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

!!! warning
    A convolution plan can be provided in the keyword argument `convplan` for preallocating and reusing buffers and managing FFT plans.
    For performance reasons, the convolution functions generally return a *reference* to a buffer in `convplan`, which contains the result of the respective convolution.
    Binding the returned reference to a variable and mutating this variable later on might hence cause unexpected behavior, in particular if the convolution function is called again with the same `convplan` instance.
    Issues are avoided by broadcasting the result into a preallocated array:
    ```julia
    result = similar(fs)
    result .= conv_1d_fft(fs, gs, dx; convplan)
    ```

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
