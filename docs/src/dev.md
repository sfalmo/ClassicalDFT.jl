# Development guide

## General notes

ClassicalDFT.jl makes heavy use of Julia's type system and its multiple dispatch capabilities.
In particular, various aspects of a classical DFT calculation, such as the geometry of the system, the specific density functional one wants to use, the numerical solution method for the self-consistent Euler-Lagrange equation, etc., are implemented as concrete types (or "classes" if you are used to the usual object-oriented terminology).
Common functions which are required in the calculation, e.g. how to compute integrals and convolutions in the considered geometry, how to evaluate ``F_\mathrm{exc}(\mathbf{r}; [\rho], T)`` and ``c_1(\mathbf{r}; [\rho], T)`` for the given functional, or how to perform an iteration step, are specialized on these types.
Julia's multiple dispatch mechanism then selects the correct implementation by choosing the method with a signature that matches as specifically as possible the types of the given arguments.

#### Example

Subtypes of `AbstractGeometry` represent the geometrical properties of a system.
Concrete geometries must provide implementations for certain functions.
For instance, `coordinate_labels(geom)` should return a tuple with label of the different coordinate axes, which depends on the concrete type of the given geometry `geom`:

```julia
using ClassicalDFT

coordinate_labels(geom::CartesianGeometry{3}) = ("x", "y", "z")
coordinate_labels(geom::PlanarGeometry) = ("z",)
coordinate_labels(geom::SphericalGeometry) = ("r",)
```

## Implementing custom functionals

Your custom functional `MyFunctional{T,Geom}` must be a concrete subtype of `AbstractFunctional{T,Geom}`, and it must hence also have the type parameters `T<:Real` and `Geom<:AbstractGeometry{T}` (you are free to define additional parameters besides these two, of course).
The fields `geom::Geom` and `σ::T` are required and should be set respectively to the considered geometry and the utilized length scale (usually the particle size).
The constructor should have the signature `MyFunctional(geom::AbstractGeometry; σ::Real=1, <further keyword arguments>)` and it may dispatch on concrete geometries, if necessary.

To make the functional work in a classical DFT calculation, the functions [`Fexc_func`](@ref) and [`c1!_func`](@ref) must be specialized on your concrete functional type.
The following is a rough sketch of a functional implementing the local density approximation (LDA), where ``F_\mathrm{exc}[ρ] = \int \mathrm{d}\vec{r} ρ(\vec{r}) f_\mathrm{exc}(ρ(\vec{r}))`` with some function ``f_\mathrm{exc}(\rho)`` that depends on the local density value.

```julia
using ClassicalDFT
import ClassicalDFT: AbstractGeometry, AbstractFunctional

struct LDAFunctional{T<:Real,Geom<:AbstractGeometry{T}} <: AbstractFunctional{T,Geom}
    geom::Geom
    σ::T
    function LDAFunctional(geom::Geom; σ::Real=1.0) where {T<:Real,Geom<:AbstractGeometry{T}}
        new{T,Geom}(geom, σ)
    end
end

function fexc(functional::LDAFunctional, ρ)
    # your fexc function
    ρ
end

function dfexc_dρ(functional::LDAFunctional, ρ)
    # your fexc derivative
    1.0
end

function Fexc_func(functional::LDAFunctional)
    geom = geometry(functional)
    integrate = integrate_func(geom)
    integrand = zeros(coordinate_size(geom))
    function Fexc(ρ::AbstractArray, T::Real=1.0)
        integrand .= ρ .* fexc.(functional, ρ)
        integrate(integrand)
    end
end

function c1!_func(functional::LDAFunctional)
    function c1!(result::AbstractArray, ρ::AbstractArray, T::Real=1.0)
        result .= .-(fexc.(functional, ρ) .+ ρ .* dfexc_dρ.(functional, ρ)) ./ T
    end
end
```

!!! note
    [`Fexc_func`](@ref) and [`c1!_func`](@ref) are closures, i.e. functions which return a function that encapsulates (closes over) some variables that have previously been defined.
    This is done for performance reasons:
    As ``c_1(\vec{r}; [\rho], T)`` (and possibly also ``F_\mathrm{exc}([\rho], T)`` or the grand potential) is calculated repeatedly in the iteration of the Euler-Lagrange equation, it is often advisable to preallocate and reuse buffers.

!!! tip
    Allocations may also be avoided by [dot-fusing calculations on arrays](https://docs.julialang.org/en/v1/manual/performance-tips/#More-dots:-Fuse-vectorized-operations), as done in the example above.
