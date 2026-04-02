"""
    MeanFieldFunctional{T,Geom}(geom::Geom; σ::Real, ϕ_MF_func::Function, pad::Real) where {T<:Real,Geom<:AbstractGeometry{T}}

Construct a mean-field functional in the geometry `geom` with the excess free energy
```math
F_\\mathrm{exc}[\\rho] = \\frac{1}{2} \\int \\mathrm{d}\\vec{r} \\int \\mathrm{d}\\vec{r}' \\rho(\\vec{r}) \\rho(\\vec{r}') \\phi_\\mathrm{MF}(\\vert\\vec{r} - \\vec{r}'\\vert)
```
where ``\\phi_\\mathrm{MF}(\\vert\\vec{r} - \\vec{r}'\\vert)`` is the contribution of the pair potential that is treated via the mean-field/random-phase approximation.
The argument `σ` sets the length scale (particle size), `ϕ_MF_func` is the function in the above integrand, and `pad` should be chosen manually to provide sufficient padding.

!!! note
    The function `ϕ_MF_func` must be defined according to the considered geometry `geom` to avoid unexpected results.
    For instance, in reduced [`PlanarGeometry`](@ref) and [`SphericalShellGeometry`](@ref), one needs to consider the analytical projection of ``\\phi_\\mathrm{MF}(\\vert\\vec{r} - \\vec{r}'\\vert)``, which is expected in the required integrals and convolutions.

See also [`CompositeFunctional`](@ref) for using a mean-field functional in combination with another functional (e.g. [Fundamental measure theory (FMT) functionals](@ref) for describing hard-core repulsion) and [`LennardJonesMeanFieldFunctional`](@ref) for a specialization to truncated Lennard-Jones interactions.
"""
struct MeanFieldFunctional{T<:Real,Geom<:AbstractGeometry{T},A<:AbstractArray{T}} <: AbstractFunctional{T,Geom}
    geom::Geom
    σ::T
    ϕ_MF::A
    function MeanFieldFunctional{T,Geom}(geom::Geom; σ::Real, ϕ_MF_func::Function, pad::Real) where {T<:Real,Geom<:AbstractGeometry{T}}
        ensure_padding!(geom, pad) # this could probably be determined automatically from ϕ_MF_func
        coord_axes = coordinate_axes(geom)
        length(coord_axes) == 1 || throw(ArgumentError("currently not implemented for 3D geometry")) # TODO: generalize, only works for (quasi-)1D geometries at the moment
        rs = coord_axes[1]
        if !(geom isa SphericalGeometry)
            rs = rs .- rs[1]
        end
        ϕ_MF = floattype(geom).(ϕ_MF_func.(rs))
        if !(geom isa SphericalGeometry)
            ϕ_MF[2:end] += reverse(ϕ_MF)[1:end-1]
        end
        new{T,Geom,typeof(ϕ_MF)}(geom, σ, ϕ_MF)
    end
end

function Fexc_func(functional::MeanFieldFunctional)
    integrate = integrate_func(geometry(functional))
    conv! = conv!_func(geometry(functional))
    integrand = zeros(coordinate_size(geometry(functional)))
    ϕ_MF = functional.ϕ_MF
    function Fexc(ρ::AbstractArray, T::Real=1.0)
        conv!(integrand, ρ, ϕ_MF)
        integrand .*= ρ
        0.5 * integrate(integrand)
    end
end

function c1!_func(functional::MeanFieldFunctional)
    conv! = conv!_func(geometry(functional))
    ϕ_MF = functional.ϕ_MF
    function c1!(result::AbstractArray, ρ::AbstractArray, T::Real=1.0)
        conv!(result, ρ, ϕ_MF)
        result ./= -T
    end
end

"""
    LennardJonesMeanFieldFunctional(geom::AbstractGeometry; σ::Real=1, ϵ::Real=1, rcut::Real=2.5 * σ)

Construct the mean-field functional for the truncated Lennard-Jones fluid in the geometry `geom`.

The truncated Lennard-Jones pair potential has the form ``\\phi(r) = 4 \\epsilon ((\\sigma / r)^{-12} - (\\sigma / r)^{-6})`` for interparticle distance ``r = \\vert\\vec{r} - \\vec{r}'\\vert < r_\\mathrm{cut}`` and is ``0`` for ``r \\geq r_\\mathrm{cut}``.
The attractive part relevant for the mean-field functional is defined as ``\\phi_\\mathrm{MF}(r) = \\phi(r)`` for ``r \\geq r_\\mathrm{min} = 2^{1 / 6} \\sigma`` and ``\\phi_\\mathrm{MF}(r) = -\\epsilon`` for ``r < r_\\mathrm{min}``.

The arguments `σ`, `ϵ` and `rcut` set the respective parameters.

!!! note
    Be aware that `rcut` is interpreted as an absolute value rather than relative to the given particle size.
    You might want to multiply by `σ` to recover the intended behavior, as done for the default value `rcut = 2.5 * σ`.
"""
function LennardJonesMeanFieldFunctional(geom::Union{CartesianGeometry{1},SphericalGeometry}; σ::Real=1, ϵ::Real=1, rcut::Real=2.5 * σ)
    function ϕ_LJ_MF(r; σ, ϵ, rcut)
        r /= σ
        rcut /= σ
        rmin = 2^(1 / 6)
        if r <= rmin
            return -ϵ
        end
        if r <= rcut
            return 4 * ϵ * (r^-12 - r^-6)
        end
        0.0
    end
    ϕ_MF_func(r) = ϕ_LJ_MF(r; σ, ϵ, rcut)
    MeanFieldFunctional{floattype(geom),typeof(geom)}(geom; σ, ϕ_MF_func, pad=rcut)
end

function LennardJonesMeanFieldFunctional(geom::Union{<:PlanarGeometry,<:SphericalShellGeometry}; σ::Real=1, ϵ::Real=1, rcut::Real=2.5 * σ)
    if geom isa SphericalShellGeometry
        rcut <= 2 * geom.R_inner || throw(ArgumentError("the current implementation of this functional for SphericalShellGeometry is only valid if rcut ≤ 2 * R_inner"))
    end
    function ϕ_LJ_MF_integratedout(r; σ, ϵ, rcut)
        # ϕ_MF(|r⃗|) of the truncated LJ fluid integrated out in planar geometry or in spherical geometry if rcut <= 2 * R_inner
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
    ϕ_MF_func(r) = ϕ_LJ_MF_integratedout(r; σ, ϵ, rcut)
    MeanFieldFunctional{floattype(geom),typeof(geom)}(geom; σ, ϕ_MF_func, pad=rcut)
end

