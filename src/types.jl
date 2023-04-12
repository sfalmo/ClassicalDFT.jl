abstract type AbstractGeometry end

abstract type AbstractCallback end

abstract type AbstractSolver end

abstract type AbstractFunctional end

"""
Abstract base class for functionals that describe hard core systems with fundamental measure theory (FMT).

The excess free energy possesses the general form

``\\beta F_\\mathrm{exc}[\\rho] = \\int \\mathrm{d}\\vec{r} \\Phi(\\{n_\\alpha(\\vec{r})\\})``

with (scalar and vectorial) weighted densities ``n_\\alpha(\\vec{r}) = (\\omega_\\alpha * \\rho)(\\vec{r})`` that are obtained from convolutions of the density profile ``\\rho(\\vec{r})`` with appropriate weight functions ``\\{\\omega_\\alpha(\\vec{r})\\}``.

Subclasses can differ in the form of ``\\Phi(\\{n_\\alpha(\\vec{r})\\})`` and in the choice of ``\\{\\omega_\\alpha\\}``.
"""
abstract type AbstractFMTFunctional <: AbstractFunctional end

struct CallbackArgs
    functional::AbstractFunctional
    ρ::AbstractArray
    Vext::AbstractArray
    μ::Number
    β::Number
    residue::Number
    iteration::Integer
end
