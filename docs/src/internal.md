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

!!! warning
    Be careful when reusing `convplan`s!
    For better performance, the low-level convolution functions return a *reference* to a buffer in `convplan`, which contains the result of the convolution.
    Binding the returned reference to a variable and mutating this variable later on might cause unexpected behavior, in particular if the same `convplan` instance is used again in another convolution.
    Issues may be avoided by making an explicit `copy()` of the result, by using separate `convplan`s for subsequent convolutions, or (preferably) by broadcasting results into a preallocated array:
    ```julia
    # This is dangerous:
    result = conv_1d_fft(fs, gs, dx; convplan)
    result .+= conv_1d_fft(fs, hs, dx; convplan)

    # This is ok:
    result = similar(fs)
    result .= conv_1d_fft(fs, gs, dx; convplan)
    result .+= conv_1d_fft(fs, hs, dx; convplan)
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
