"""
Abstract base class for mean-field functionals.

The excess free energy is given by

``F_\\mathrm{exc}[\\rho] = \\frac{1}{2} \\int \\mathrm{d}\\vec{r} \\int \\mathrm{d}\\vec{r}' \\rho(\\vec{r}) \\rho(\\vec{r}') \\phi(\\vert\\vec{r} - \\vec{r}'\\vert)``

where ``\\phi(\\vert\\vec{r} - \\vec{r}'\\vert)`` is the contribution of the pair potential that is treated via the mean-field approximation.

Subclasses can differ in the form of ``\\phi(\\vert\\vec{r} - \\vec{r}'\\vert)``.
"""
abstract type AbstractMeanFieldFunctional <: AbstractFunctional end

function Fexc_func(functional::AbstractMeanFieldFunctional)
    integrate = integrate_func(functional.geom)
    conv = conv_func(functional.geom)
    ϕ = functional.ϕ
    function Fexc(ρ::Array, β::Number)
        0.5 * integrate(ρ .* conv(ρ, ϕ))
    end
end

function c₁_func(functional::AbstractMeanFieldFunctional)
    conv = conv_func(functional.geom)
    ϕ = functional.ϕ
    function c₁(ρ::Array, β::Number)
        -β .* conv(ρ, ϕ)
    end
end

"""
    LennardJonesMeanFieldFunctional(geom::AbstractGeometry; rcut::Number=2.5)

Construct the Lennard-Jones mean-field functional in the geometry `geom` with a pair potential cutoff distance of `rcut`.

The Lennard-Jones pair potential has the form ``\\phi(r) = 4 (r^{-12} - r^{-6})`` for an inter-particle distance ``r = \\vert\\vec{r} - \\vec{r}'\\vert < r_\\mathrm{cut}`` and is ``0`` for ``r \\geq r_\\mathrm{cut}``.
"""
struct LennardJonesMeanFieldFunctional <: AbstractMeanFieldFunctional
    geom::AbstractGeometry
    ϕ::Array{Float64}
    function LennardJonesMeanFieldFunctional(geom::PlanarGeometry; rcut::Number=2.5)
        ensurepadding!(geom, rcut)
        # ϕ_LJ(|r⃗|) integrated out over x and y
        ϕ_func(z) = _ϕ_LJ_integratedout(z, rcut)
        zs = geom.zs .- geom.zs[1]
        ϕ = ϕ_func.(zs)
        ϕ[2:end] += reverse(ϕ)[1:end-1]
        new(geom, ϕ)
    end
    function LennardJonesMeanFieldFunctional(geom::SphericalGeometry; rcut::Number=2.5)
        @assert rcut <= 2 * geom.Rsolute "The current implementation of this functional in spherical geometry is only valid if the solute is large enough"
        ensurepadding!(geom, rcut)
        # ϕ_LJ(|r⃗|) integrated out over x and y
        ϕ_func(r) = _ϕ_LJ_integratedout(r, rcut)
        rs = geom.rs .- geom.rs[1]
        ϕ = ϕ_func.(rs)
        ϕ[2:end] += reverse(ϕ)[1:end-1]
        new(geom, ϕ)
    end
end

function _ϕ_LJ_integratedout(r, rcut)
    rmin = 2^(1 / 6)
    if r <= rmin
        return π * (r^2 - rmin^2 + 0.8 * (rmin^-10 - rcut^-10) - 2 * (rmin^-4 - rcut^-4))
    end
    if r <= rcut
        return π * (0.8 * (r^-10 - rcut^-10) - 2 * (r^-4 - rcut^-4))
    end
    0
end
