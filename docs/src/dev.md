# Development guide

## General notes

ClassicalDFT.jl makes heavy use of Julia's type system and its multiple dispatch capabilities.
In particular, various aspects of a classical DFT calculation, such as the geometry of the system, the specific density functional one wants to use, the solution method for the self-consistent Euler-Lagrange equation, etc., are implemented as concrete types (or "classes" if you are used to the usual object-oriented terminology).
Common methods which are required in the calculation, e.g. how to compute integrals and convolutions in the considered geometry, how to evaluate ``F_\mathrm{exc}(\mathbf{r}; [\rho], T)`` and ``c_1(\mathbf{r}; [\rho], T)`` for the given functional, or how to perform an iteration step, are specialized on these types.

## Implementing custom functionals

Your custom functional `MyFunctional{T,Geom}` must be a concrete subtype of `AbstractFunctional{T,Geom}`, and it must hence also have the type parameters `T<:Real` and `Geom<:AbstractGeometry{T}` (you are free to define additional parameters besides these two, of course).
The fields `geom::Geom` and `σ::T` are required and should be set respectively to the considered geometry and the particle size.
The constructor should have the signature `MyFunctional(geom::AbstractGeometry; σ::Real=1, <further keyword arguments>)` and it may dispatch on concrete geometries, if necessary.

To make the functional work in a classical DFT calculation, the methods [`Fexc_func`](@ref) and [`c1_func`](@ref) must be specialized.
The following is a rough sketch of a functional implementing the local density approximation (LDA), where ``F_\mathrm{exc}[ρ] = \int \mathrm{d}\vec{r} ρ(\vec{r}) f_\mathrm{exc}(ρ(\vec{r}))`` with some function ``f_\mathrm{exc}(\rho)`` that depends on the local density value.

```julia
using ClassicalDFT

struct LDAFunctional{T<:Real,Geom<:AbstractGeometry{T}} <: ClassicalDFT.AbstractFunctional{T,Geom}
    geom::Geom
    σ::T
    function LDAFunctional(geom::Geom; σ::Real=1.0) where {T<:Real,Geom<:ClassicalDFT.AbstractGeometry{T}}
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

function ClassicalDFT.Fexc_func(functional::LDAFunctional)
    geom = geometry(functional)
    integrate = integrate_func(geom)
    integrand = zeros(coordinate_size(geom))
    function Fexc(ρ::AbstractArray, T::Real=1)
        integrand .= ρ .* fexc.(functional, ρ)
        integrate(integrand)
    end
end

function ClassicalDFT.c1_func(functional::LDAFunctional)
    function c1(ρ::AbstractArray, T::Real=1)
        .-(fexc.(functional, ρ) .+ ρ .* dfexc_dρ.(functional, ρ)) ./ T
    end
end
```

!!! tip
    It it advisable to avoid allocations (preallocate and reuse buffers, [dot-fuse calculations on arrays](https://docs.julialang.org/en/v1/manual/performance-tips/#More-dots:-Fuse-vectorized-operations)), especially for functions which may be called repeatedly in the self-consistent iteration.
