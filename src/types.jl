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

"""
Abstract base class for mean field functionals.

The excess free energy is given by

``F_\\mathrm{exc}[\\rho] = \\frac{1}{2} \\int \\mathrm{d}\\vec{r} \\int \\mathrm{d}\\vec{r}' \\rho(\\vec{r}) \\rho(\\vec{r}') \\phi(\\vert\\vec{r} - \\vec{r}'\\vert)``

where ``\\phi(\\vert\\vec{r} - \\vec{r}'\\vert)`` is the contribution of the pair potential that is treated via the mean field approximation.

Subclasses can differ in the form of ``\\phi(\\vert\\vec{r} - \\vec{r}'\\vert)``.
"""
abstract type AbstractMeanFieldFunctional <: AbstractFunctional end

struct CallbackArgs
    functional::AbstractFunctional
    ρ::Array
    Vext::Array
    μ::Number
    β::Number
    Δρ::Number
    iteration::Integer
end
