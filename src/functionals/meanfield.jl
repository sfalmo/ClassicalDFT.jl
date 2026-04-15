"""
Class of mean-field functionals with excess free energy
```math
F_\\mathrm{exc}[\\{\\rho_i\\}] = \\frac{1}{2} \\sum_i \\sum_j \\int \\mathrm{d}\\vec{r} \\int \\mathrm{d}\\vec{r}' \\rho_i(\\vec{r}) \\rho_j(\\vec{r}') \\phi_{\\mathrm{MF},ij}(\\vert\\vec{r} - \\vec{r}'\\vert)
```
where ``\\phi_{\\mathrm{MF},ij}(\\vert\\vec{r} - \\vec{r}'\\vert)`` is the contribution of the pair potential between species ``i`` and ``j`` that is treated via the mean-field/random-phase approximation.
The argument `σ` sets the length scales (particle sizes), `ϕ_MF_func` are the functions in the above integrand, and `pad` should be chosen manually to provide sufficient padding.

See also [`CompositeFunctional`](@ref) for using a mean-field functional in combination with another functional (e.g. [Fundamental measure theory (FMT) functionals](@ref) for describing hard-core repulsion) and [`LennardJonesMeanFieldFunctional`](@ref) for a specialization to truncated Lennard-Jones interactions.
"""
struct MeanFieldFunctional{T<:Real,Geom<:AbstractGeometry{T},Nspecies,A<:AbstractArray{T}} <: AbstractFunctional{T,Geom,Nspecies}
    geom::Geom
    σ::NTuple{Nspecies,T}
    ϕ_MF::NTuple{Nspecies,NTuple{Nspecies,A}}
end

"""
    MeanFieldFunctional{T,Geom,Nspecies}(geom::Geom; σ::NTuple{Nspecies,<:Real}, ϕ_MF_func::NTuple{Nspecies,NTuple{Nspecies,<:Function}}, pad::Real) where {T<:Real,Geom<:AbstractGeometry{T},Nspecies}

Construct a mean-field functional for `Nspecies` species where the argument `σ` sets the length scales (particle sizes), `ϕ_MF_func` are functions describing the mean-field contribution of interparticle interactions, and `pad` should be chosen manually to provide sufficient padding.

!!! note
    The function `ϕ_MF_func` must be defined according to the considered geometry `geom` to avoid unexpected results.
    For instance, in reduced [`PlanarGeometry`](@ref) and [`SphericalShellGeometry`](@ref), one needs to consider the analytical projection of ``\\phi_{\\mathrm{MF},ij}(\\vert\\vec{r} - \\vec{r}'\\vert)``, which is expected in the required integrals and convolutions.

While this constructor is suitable for generic mean-field functionals, consider using specializations for specific interaction types: [`LennardJonesMeanFieldFunctional`](@ref).
"""
function MeanFieldFunctional{T,Geom,Nspecies}(geom::Geom; σ::NTuple{Nspecies,<:Real}, ϕ_MF_func::NTuple{Nspecies,NTuple{Nspecies,<:Function}}, pad::Real) where {T<:Real,Geom<:AbstractGeometry{T},Nspecies}
    ensure_padding!(geom, pad) # this could probably be determined automatically from ϕ_MF_func
    coord_axes = coordinate_axes(geom)
    length(coord_axes) == 1 || throw(ArgumentError("currently not implemented for 3D geometry")) # TODO: generalize, only works for (quasi-)1D geometries at the moment
    rs = coord_axes[1]
    if !(geom isa SphericalGeometry)
        rs = rs .- rs[1]
    end
    ϕ_MF = ntuple(Val(Nspecies)) do s1
        ntuple(Val(Nspecies)) do s2
            floattype(geom).(ϕ_MF_func[s1][s2].(rs))
        end
    end
    if !(geom isa SphericalGeometry)
        for s1 in 1:Nspecies
            for s2 in 1:Nspecies
                ϕ_MF[s1][s2][2:end] .+= reverse(ϕ_MF[s1][s2])[1:end-1]
            end
        end
    end
    MeanFieldFunctional{T,Geom,Nspecies,typeof(ϕ_MF[1][1])}(geom, σ, ϕ_MF)
end

function Fexc_func(functional::MeanFieldFunctional, ::Val{Nspecies}) where {Nspecies}
    integrate = integrate_func(geometry(functional))
    conv! = conv!_func(geometry(functional))
    ϕ_MF = functional.ϕ_MF
    integrand = zeros(coordinate_size(geometry(functional)))
    function Fexc(ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)
        result = 0.0
        for s1 in 1:Nspecies
            for s2 in 1:Nspecies
                conv!(integrand, ρ[s2], ϕ_MF[s1][s2])
                integrand .*= ρ[s1]
                result += integrate(integrand)
            end
        end
        0.5 * result
    end
end

function c1!_func(functional::MeanFieldFunctional, ::Val{Nspecies}) where {Nspecies}
    conv! = conv!_func(geometry(functional))
    ϕ_MF = functional.ϕ_MF
    conv_result = zeros(coordinate_size(geometry(functional)))
    function c1!(result::NTuple{Nspecies,<:AbstractArray}, ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)
        for s1 in 1:Nspecies
            fill!(result[s1], zero(eltype(result[s1])))
            for s2 in 1:Nspecies
                conv!(conv_result, ρ[s2], ϕ_MF[s1][s2])
                result[s1] .+= conv_result
            end
            result[s1] .*= -1 / T
        end
    end
end

"""
    LennardJonesMeanFieldFunctional(geom::AbstractGeometry; σ::Real=1, rcut::Real=2.5 .* σ, ϵ::Real=1)

Construct the mean-field functional for the truncated Lennard-Jones fluid in the geometry `geom`.

The truncated Lennard-Jones pair potential between particles of species ``i`` and ``j`` has the form ``\\phi_{ij}(r) = 4 \\epsilon_{ij} ((\\sigma_{ij} / r)^{-12} - (\\sigma_{ij} / r)^{-6})`` for interparticle distance ``r = \\vert\\vec{r} - \\vec{r}'\\vert < r_{\\mathrm{cut},ij}`` and is ``0`` for ``r \\geq r_{\\mathrm{cut},ij}``.
The attractive part relevant for the mean-field functional is defined as ``\\phi_{\\mathrm{MF},ij}(r) = \\phi_{ij}(r)`` for ``r \\geq r_{\\mathrm{min},ij} = 2^{1 / 6} \\sigma_{ij}`` and ``\\phi_{\\mathrm{MF},ij}(r) = -\\epsilon_{ij}`` for ``r < r_{\\mathrm{min},ij}``.

The arguments `σ`, `ϵ` and `rcut` set the respective parameters.

!!! note
    For multiple components, `σ` and `rcut` should be provided per species; the mixing rule ``\\sigma_{ij} = (\\sigma_i + \\sigma_j) / 2`` is then used.
    `ϵ` may be given as a `Matrix` or nested `Tuple` in order to specify all inter- and cross-species coefficients.

!!! note
    Be aware that `rcut` is interpreted in terms of the absolute length scale rather than relative to the given particle sizes.
    You might want to multiply by `σ` to recover the intended behavior, as done for the default value `rcut = 2.5 .* σ`.
"""
function LennardJonesMeanFieldFunctional(geom::Union{CartesianGeometry{1},SphericalGeometry}; σ=1, rcut=2.5 .* σ, ϵ=1)
    function ϕ_LJ_MF(r; σ, rcut, ϵ)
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
    Nspecies = length(σ)
    σ, rcut = species_dependent_kwargs_to_tuples(Nspecies, 1; σ, rcut)
    pad = maximum(rcut)
    ϵ, = species_dependent_kwargs_to_tuples(Nspecies, 2; ϵ)
    ϕ_MF_func = ntuple(Val(Nspecies)) do s1
        ntuple(Val(Nspecies)) do s2
            r -> ϕ_LJ_MF(r; σ=0.5 * (σ[s1] + σ[s2]), rcut=0.5 * (rcut[s1] + rcut[s2]), ϵ=ϵ[s1][s2])
        end
    end
    MeanFieldFunctional{floattype(geom),typeof(geom),Nspecies}(geom; σ, ϕ_MF_func, pad)
end

function LennardJonesMeanFieldFunctional(geom::Union{<:PlanarGeometry,<:SphericalShellGeometry}; σ=1, rcut=2.5 .* σ, ϵ=1)
    if geom isa SphericalShellGeometry
        any(rcut .<= 2 * geom.R_inner) || throw(ArgumentError("the current implementation of this functional for SphericalShellGeometry is only valid if rcut ≤ 2 * R_inner"))
    end
    function ϕ_LJ_MF_integratedout(r; σ, rcut, ϵ)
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
    Nspecies = length(σ)
    σ, rcut = species_dependent_kwargs_to_tuples(Nspecies, 1; σ, rcut)
    pad = maximum(rcut)
    ϵ, = species_dependent_kwargs_to_tuples(Nspecies, 2; ϵ)
    ϕ_MF_func = ntuple(Val(Nspecies)) do s1
        ntuple(Val(Nspecies)) do s2
            r -> ϕ_LJ_MF_integratedout(r; σ=0.5 * (σ[s1] + σ[s2]), rcut=0.5 * (rcut[s1] + rcut[s2]), ϵ=ϵ[s1][s2])
        end
    end
    MeanFieldFunctional{floattype(geom),typeof(geom),Nspecies}(geom; σ, ϕ_MF_func, pad)
end
