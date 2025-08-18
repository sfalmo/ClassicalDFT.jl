# Development guide

## General notes

ClassicalDFT.jl makes heavy use of Julia's type system and its multiple dispatch capabilities.
In particular, various aspects of a classical DFT calculation, such the geometry of the system, the specific density functional one wants to use, the solution method for the self-consistent Euler-Lagrange equation, etc., are implemented as concrete types (or "classes" if you are used to the usual object-oriented terminology).
Common methods which are required in the calculation, such as how to compute integrals and convolutions in the considered geometry, how to evaluate ``F_\mathrm{exc}(\mathbf{r}; [\rho], T)`` and ``c_1(\mathbf{r}; [\rho], T)``, or how to perform an iteration step, are specialized on these types.

## Implementing custom functionals

Your custom functional `MyFunctional{T,Geom}` must be a concrete subtype of `AbstractFunctional{T,Geom}`, and it must hence also have the type parameters `T<:Real` and `Geom<:AbstractGeometry{T}` (you are free to define additional parameters besides these two, of course).
The fields `geom::Geom` and `σ::T` are required and should be set respectively to the considered geometry and the particle size.
The constructor should have the signature `MyFunctional(geom::AbstractGeometry; σ::Real=1, <further keyword arguments>)` and it may dispatch on concrete geometries, if necessary.

To make the functional work in a classical DFT calculation, the methods [`Fexc_func`](@ref) and [`c₁_func`](@ref) must be specialized.
The following is a rough sketch of a functional implementing the local density approximation (LDA), where ``F_\mathrm{exc}[ρ] = \int \mathrm{d}\mathbf{r} ρ(\mathbf{r}) f_\mathrm{exc}(ρ(\mathbf{r}))``.

```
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
    integrate = integrate_func(functional.geom)
    function Fexc(ρ::AbstractArray, T::Real)
        integrate(ρ .* fexc.(functional, ρ))
    end
end

function ClassicalDFT.c₁_func(functional::LDAFunctional)
    function c₁(ρ::AbstractArray, T::Real)
        .-(fexc.(functional, ρ) .+ ρ .* dfexc_dρ.(functional, ρ)) ./ T
    end
end
```
