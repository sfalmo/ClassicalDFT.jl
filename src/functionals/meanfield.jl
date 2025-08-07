"""
Abstract base class for mean-field functionals.

The excess free energy is given by

``F_\\mathrm{exc}[\\rho] = \\frac{1}{2} \\int \\mathrm{d}\\vec{r} \\int \\mathrm{d}\\vec{r}' \\rho(\\vec{r}) \\rho(\\vec{r}') \\phi_\\mathrm{att}(\\vert\\vec{r} - \\vec{r}'\\vert)``

where ``\\phi_\\mathrm{att}(\\vert\\vec{r} - \\vec{r}'\\vert)`` is the contribution of the pair potential that is treated via the mean-field approximation.

Subclasses can differ in the form of ``\\phi_\\mathrm{att}(\\vert\\vec{r} - \\vec{r}'\\vert)``.
"""
abstract type AbstractMeanFieldFunctional{T,Geom} <: AbstractFunctional{T,Geom} end

function Fexc_func(functional::AbstractMeanFieldFunctional)
    integrate = integrate_func(functional.geom)
    conv = conv_func(functional.geom)
    ϕ = functional.ϕ
    function Fexc(ρ::AbstractArray, T::Real)
        0.5 * integrate(ρ .* conv(ρ, ϕ))
    end
end

function c₁_func(functional::AbstractMeanFieldFunctional)
    conv = conv_func(functional.geom)
    ϕ = functional.ϕ
    function c₁(ρ::AbstractArray, T::Real)
        -conv(ρ, ϕ) ./ T
    end
end

"""
    LennardJonesMeanFieldFunctional(geom::AbstractGeometry; σ::Real=1, ϵ::Real=1, rcut::Real=2.5 * σ)

Construct the mean-field functional for the truncated Lennard-Jones fluid in the geometry `geom`.

The truncated Lennard-Jones pair potential has the form ``\\phi(r) = 4 \\epsilon ((\\sigma / r)^{-12} - (\\sigma / r)^{-6})`` for interparticle distance ``r = \\vert\\vec{r} - \\vec{r}'\\vert < r_\\mathrm{cut}`` and is ``0`` for ``r \\geq r_\\mathrm{cut}``.
The attractive part relevant for the mean-field functional is defined as ``\\phi_\\mathrm{att}(r) = \\phi(r)`` for ``r \\geq r_\\mathrm{min} = 2^(1 / 6) \\sigma`` and ``\\phi_\\mathrm{att}(r) = -\\epsilon`` for ``r < r_\\mathrm{min}``.

The arguments `σ`, `ϵ` and `rcut` set the respective parameters.

!!! note
    Be aware that `rcut` is interpreted as an absolute value rather than relative to the given particle size.
    You might want to multiply by `σ` to recover the intended behavior.
"""
struct LennardJonesMeanFieldFunctional{T<:Real,Geom<:AbstractGeometry{T},A<:AbstractArray{T}} <: AbstractMeanFieldFunctional{T,Geom}
    geom::Geom
    σ::T
    ϕ::A
    function LennardJonesMeanFieldFunctional(geom::PlanarGeometry; σ::Real=1, ϵ::Real=1, rcut::Real=2.5 * σ)
        ensure_padding!(geom, rcut)
        ϕ_func(z) = _ϕ_att_integratedout(z; σ, ϵ, rcut)
        zs = geom.zs .- geom.zs[1]
        ϕ = floattype(geom).(ϕ_func.(zs))
        ϕ[2:end] += reverse(ϕ)[1:end-1]
        new{floattype(geom),typeof(geom),typeof(ϕ)}(geom, σ, ϕ)
    end
    function LennardJonesMeanFieldFunctional(geom::SphericalGeometry; σ::Real=1, ϵ::Real=1, rcut::Real=2.5 * σ)
        rcut <= 2 * geom.Rsolute || throw(ArgumentError("the current implementation of this functional in spherical geometry is only valid if rcut ≤ Rsolute"))
        ensure_padding!(geom, rcut)
        ϕ_func(r) = _ϕ_att_integratedout(r; σ, ϵ, rcut)
        rs = geom.rs .- geom.rs[1]
        ϕ = ϕ_func.(rs)
        ϕ[2:end] += reverse(ϕ)[1:end-1]
        new{floattype(geom),typeof(geom),typeof(ϕ)}(geom, σ, ϕ)
    end
end

function _ϕ_att_integratedout(r; σ=1, ϵ=1, rcut=2.5 * σ)
    # ϕ_att(|r⃗|) integrated out in planar or spherical symmetry
    r /= σ
    rcut /= σ
    rmin = 2^(1 / 6)
    if r <= rmin
        return σ^2 * ϵ * π * (r^2 - rmin^2 + 0.8 * (rmin^-10 - rcut^-10) - 2 * (rmin^-4 - rcut^-4))
    end
    if r <= rcut
        return σ^2 * ϵ * π * (0.8 * (r^-10 - rcut^-10) - 2 * (r^-4 - rcut^-4))
    end
    0.0
end
