"""
Abstract base class for mean field functionals.

The excess free energy is given by

``F_\\mathrm{exc}[\\rho] = \\frac{1}{2} \\int \\mathrm{d}\\vec{r} \\int \\mathrm{d}\\vec{r}' \\rho(\\vec{r}) \\rho(\\vec{r}') \\phi(\\vert\\vec{r} - \\vec{r}'\\vert)``

where ``\\phi(\\vert\\vec{r} - \\vec{r}'\\vert)`` is the contribution of the pair potential that is treated via the mean field approximation.

Subclasses can differ in the form of ``\\phi(\\vert\\vec{r} - \\vec{r}'\\vert)``.
"""
abstract type AbstractMeanFieldFunctional <: AbstractFunctional end

function Fexc_func(functional::AbstractMeanFieldFunctional)
    integrate = functional.geom.integrate
    conv = functional.geom.conv
    ϕ = functional.ϕ
    function (ρ::Array, β::Number)
        0.5 * integrate(ρ .* conv(ρ, ϕ))
    end
end

function c₁_func(functional::AbstractMeanFieldFunctional)
    conv = functional.geom.conv
    ϕ = functional.ϕ
    function (ρ::Array, β::Number)
        -β .* conv(ρ, ϕ)
    end
end

"""
    LennardJonesMeanFieldFunctional(geom::AbstractGeometry; rcut::Number=2.5)

Construct the Lennard-Jones mean field functional in the geometry `geom` with a pair potential cutoff distance of `rcut`.
"""
struct LennardJonesMeanFieldFunctional <: AbstractMeanFieldFunctional
    geom::AbstractGeometry
    ϕ::Array
    function LennardJonesMeanFieldFunctional(geom::PlanarGeometry; rcut::Number=2.5)
        rmin = 2^(1 / 6)
        function ϕ_func(z)
            if z <= rmin
                return π * (z^2 - rmin^2 + 0.8 * (rmin^-10 - rcut^-10) - 2 * (rmin^-4 - rcut^-4))
            end
            if z <= rcut
                return π * (0.8 * (z^-10 - rcut^-10) - 2 * (z^-4 - rcut^-4))
            end
            0
        end
        zs = geom.zs - geom.zs[0]
        ϕ = ϕ_func.(zs)
        ϕ[2:end] += reverse(ϕ)[1:end-1]
        new(geom, ϕ)
    end
end
