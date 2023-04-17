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
    function (ρ::Array, β::Number)
        0.5 * integrate(ρ .* conv(ρ, ϕ))
    end
end

function c₁_func(functional::AbstractMeanFieldFunctional)
    conv = conv_func(functional.geom)
    ϕ = functional.ϕ
    function (ρ::Array, β::Number)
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
    ϕ::Array
    function LennardJonesMeanFieldFunctional(geom::PlanarGeometry; rcut::Number=2.5)
        ensurepadding!(geom, rcut)
        rmin = 2^(1 / 6)
        # ϕ_LJ(|r⃗|) integrated out over x and y
        function ϕ_func(z)
            if z <= rmin
                return π * (z^2 - rmin^2 + 0.8 * (rmin^-10 - rcut^-10) - 2 * (rmin^-4 - rcut^-4))
            end
            if z <= rcut
                return π * (0.8 * (z^-10 - rcut^-10) - 2 * (z^-4 - rcut^-4))
            end
            0
        end
        zs = geom.zs - geom.zs[1]
        ϕ = ϕ_func.(zs)
        ϕ[2:end] += reverse(ϕ)[1:end-1]
        new(geom, ϕ)
    end
end
