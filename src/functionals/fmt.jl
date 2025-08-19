using LinearAlgebra
using StaticArrays

"""
Class of FMT weights for use in [`FMTFunctional`](@ref)s.
"""
struct FMTWeights{T<:Real,Geom<:AbstractGeometry{T},A<:AbstractArray{T},S,A⃗<:AbstractArray{<:SVector{S,T}}}
    geom::Geom
    σ::T  # size of hard particle
    ω::Dict{Int,A}  # scalar weigth functions
    ω⃗::Dict{Int,A⃗}  # vectorial weight functions
    linindep_keys_scalar::Vector{Int}  # keys of linearly independent scalar weight functions
    linindep_keys_vectorial::Vector{Int}  # keys of linearly independent vectorial weight functions
    δn_δρ::Dict{Int,A}  # functional derivatives of scalar weighted densities
    δn⃗_δρ::Dict{Int,A⃗}  # functional derivatives of vectorial weighted densities
end

function FMTWeights(geom::OneDimensionalGeometry; σ::Real=1)
    # The following function constructs the Percus weights.
    # Note that the 1D Percus functional also follows the formal structure of FMT.
    σ = floattype(geom)(σ)
    R = σ / 2
    xs = geom.xs .- geom.xs[1] # correct possible offset
    dx = geom.dx
    # The Dirac distribution in ω[2] is scary, so be on the safe side
    isinteger(R / dx) || throw(ArgumentError("dx must comply with R"))
    ω = Dict{Int,Vector{floattype(geom)}}()
    ω⃗ = Dict{Int,Vector{SVector{1,floattype(geom)}}}()
    # We keep the index conventions of usual FMT functionals, hence ω[3] is the "volume" weight and ω[2] is the "area" weight
    ω_funcs = Dict(
        0 => x -> 0.5 * dirac(R - x, dx),
        3 => x -> heaviside(R - x)
    )
    for a in keys(ω_funcs)
        ω[a] = ω_funcs[a].(xs)
        ω[a][2:end] += reverse(ω[a])[1:end-1]
    end
    linindep_keys_scalar = [0, 3]
    linindep_keys_vectorial = Int[]
    δn_δρ = deepcopy(ω)
    δn⃗_δρ = typeof(ω⃗)()
    FMTWeights(geom, σ, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
end

function FMTWeights(geom::PlanarGeometry; σ::Real=1)
    σ = floattype(geom)(σ)
    R = σ / 2
    zs = geom.zs .- geom.zs[1] # correct possible offset
    dz = geom.dz
    isinteger(R / dz) || @warn "non-optimal grid spacing dz=$dz for R=$R"
    ω = Dict{Int,Vector{floattype(geom)}}()
    ω⃗ = Dict{Int,Vector{SVector{1,floattype(geom)}}}()
    ω_funcs = Dict(
        2 => z -> 2π * R * heaviside(R - z),
        3 => z -> π * (R^2 - z^2) * heaviside(R - z)
    )
    ω⃗_funcs = Dict(
        2 => z -> [2π * z * heaviside(R - z)]
    )
    for a in keys(ω_funcs)
        ω[a] = ω_funcs[a].(zs)
        ω[a][2:end] += reverse(ω[a])[1:end-1]
    end
    for a in keys(ω⃗_funcs)
        ω⃗[a] = ω⃗_funcs[a].(zs)
        ω⃗[a][2:end] -= reverse(ω⃗[a])[1:end-1]
    end
    linindep_keys_scalar = [2, 3]
    linindep_keys_vectorial = [2]
    ω[0] = deepcopy(ω[2])
    ω[1] = deepcopy(ω[2])
    ω⃗[1] = deepcopy(ω⃗[2])
    δn_δρ = deepcopy(ω)
    δn⃗_δρ = typeof(ω⃗)(a => -v for (a, v) in ω⃗)
    weights = FMTWeights(geom, σ, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
    fill_lindep!(ω, ω⃗, weights)
    fill_lindep!(δn_δρ, δn⃗_δρ, weights)
    weights
end

function FMTWeights(geom::SphericalShellGeometry; σ::Real=1)
    σ = floattype(geom)(σ)
    R = σ / 2
    rs = geom.rs .- geom.rs[1] # correct possible offset
    dr = geom.dr
    isinteger(R / dr) || @warn "non-optimal grid spacing dr=$dr for R=$R"
    ω = Dict{Int,Vector{floattype(geom)}}()
    ω⃗ = Dict{Int,Vector{SVector{2,floattype(geom)}}}()
    ω_funcs = Dict(
        2 => r -> 2π * R * heaviside(R - r),
        3 => r -> π * (R^2 - r^2) * heaviside(R - r)
    )
    # Integrating out radially symmetric vectorial functions of the form f(r)êᵣ results in two terms which can be used in regular convolutions.
    # This is implemented here via an SVector{2}. The convolution function of SphericalShellGeometry knows how to deal with the two components.
    ω⃗_funcs = Dict(
        2 => r -> [-2π * r * heaviside(R - r), ω_funcs[3](r)]
    )
    for a in keys(ω_funcs)
        ω[a] = ω_funcs[a].(rs)
        ω[a][2:end] += reverse(ω[a])[1:end-1]
    end
    for a in keys(ω⃗_funcs)
        ω⃗[a] = ω⃗_funcs[a].(rs)
        ω⃗[a][2:end] += map(x -> [-x[1], x[2]], reverse(ω⃗[a])[1:end-1])
    end
    linindep_keys_scalar = [2, 3]
    linindep_keys_vectorial = [2]
    ω[0] = deepcopy(ω[2])
    ω[1] = deepcopy(ω[2])
    ω⃗[1] = deepcopy(ω⃗[2])
    δn_δρ = deepcopy(ω)
    # Take care of the sign flips of the vectorial components (see above)
    δn⃗_δρ = typeof(ω⃗)(a => map(x -> [-x[1], x[2]], v) for (a, v) in ω⃗)
    weights = FMTWeights(geom, σ, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
    fill_lindep!(ω, ω⃗, weights)
    fill_lindep!(δn_δρ, δn⃗_δρ, weights)
    weights
end

function FMTWeights(geom::SphericalGeometry; σ::Real=1)
    σ = floattype(geom)(σ)
    R = σ / 2
    rs = geom.rs .- geom.rs[1] # correct possible offset
    dr = geom.dr
    isinteger(R / dr) || @warn "non-optimal grid spacing dr=$dr for R=$R"
    ω = Dict{Int,Vector{floattype(geom)}}()
    ω⃗ = Dict{Int,Vector{SVector{1,floattype(geom)}}}()
    ω_funcs = Dict(
        2 => r -> dirac(R - r, dr),
        3 => r -> heaviside(R - r)
    )
    ω⃗_funcs = Dict(
        2 => r -> [ω_funcs[3](r)]
    )
    for a in keys(ω_funcs)
        ω[a] = ω_funcs[a].(rs)
        ω[a][2:end] += reverse(ω[a])[1:end-1]
    end
    for a in keys(ω⃗_funcs)
        ω⃗[a] = ω⃗_funcs[a].(rs)
        ω⃗[a][2:end] -= reverse(ω⃗[a])[1:end-1]
    end
    linindep_keys_scalar = [2, 3]
    linindep_keys_vectorial = [2]
    ω[0] = deepcopy(ω[2])
    ω[1] = deepcopy(ω[2])
    ω⃗[1] = deepcopy(ω⃗[2])
    δn_δρ = deepcopy(ω)
    δn⃗_δρ = typeof(ω⃗)(a => -v for (a, v) in ω⃗)
    weights = FMTWeights(geom, σ, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
    fill_lindep!(ω, ω⃗, weights)
    fill_lindep!(δn_δρ, δn⃗_δρ, weights)
    weights
end

geometry(weights::FMTWeights) = weights.geom

function weighted_densities!(n::Dict, n⃗::Dict, weights::FMTWeights, conv::Function, ρ::AbstractArray; epssafe=eps(100 * one(floattype(geometry(weights)))))
    ω = weights.ω
    ω⃗ = weights.ω⃗
    for a in weights.linindep_keys_scalar
        n[a] .= conv(ρ, ω[a])
    end
    for a in weights.linindep_keys_vectorial
        n⃗[a] .= conv(ρ, ω⃗[a])
    end
    clamp!(n[3], epssafe, 1 - epssafe) # avoid invalid values in log or in fraction
    fill_lindep!(n, n⃗, weights)
end

# Make exception for Percus weights in 1D
fill_lindep!(s, v⃗, weights::FMTWeights{<:Real,<:OneDimensionalGeometry}) = s, v⃗

function fill_lindep!(s, v⃗, weights::FMTWeights)
    R = weights.σ / 2
    s[0] .= s[2] ./ (4π * R^2)
    s[1] .= s[2] ./ (4π * R)
    v⃗[1] .= v⃗[2] ./ (4π * R)
    s, v⃗
end

"""
Class of functionals that describe hard-core systems with fundamental measure theory (FMT).

The excess free energy possesses the general form

```math
\\beta F_\\mathrm{exc}[\\rho] = \\int \\mathrm{d}\\vec{r} \\Phi(\\{n_\\alpha(\\vec{r})\\})
```

with (scalar and vectorial) weighted densities ``n_\\alpha(\\vec{r}) = (\\omega_\\alpha * \\rho)(\\vec{r})`` that are obtained from convolutions of the density profile ``\\rho(\\vec{r})`` with appropriate weight functions ``\\{\\omega_\\alpha(\\vec{r})\\}``.
The parameter `Kind` determines the form of ``\\Phi(\\{n_\\alpha(\\vec{r})\\})``.

For constructing specific kinds of well-known FMT functionals, see also [`PercusFunctional`](@ref), [`RosenfeldFunctional`](@ref), [`WhiteBearFunctional`](@ref), [`WhiteBearMkIIFunctional`](@ref).
"""
struct FMTFunctional{T<:Real,Geom<:AbstractGeometry{T},Kind,Weights<:FMTWeights{T,Geom}} <: AbstractFunctional{T,Geom}
    geom::Geom
    σ::T
    weights::Weights
    function FMTFunctional{T,Geom,Kind}(geom::Geom; σ::Real=1) where {T<:Real,Geom<:AbstractGeometry{T},Kind}
        ensure_padding!(geom, σ)
        weights = FMTWeights(geom; σ)
        new{T,Geom,Kind,typeof(weights)}(geom, σ, weights)
    end
end

function Fexc_func(functional::FMTFunctional)
    weights = functional.weights
    conv = conv_func(geometry(functional))
    integrate = integrate_func(geometry(functional))
    n = deepcopy(weights.ω)
    n⃗ = deepcopy(weights.ω⃗)
    Φ = zero(coordinates(geometry(functional)))
    function Fexc(ρ::AbstractArray, T::Real=1)
        weighted_densities!(n, n⃗, weights, conv, ρ)
        Φ!(Φ, functional, n, n⃗)
        T * integrate(Φ)
    end
end

function c1_func(functional::FMTFunctional)
    weights = functional.weights
    conv = conv_func(geometry(functional))
    δn_δρ = weights.δn_δρ
    δn⃗_δρ = weights.δn⃗_δρ
    n = deepcopy(weights.ω)
    n⃗ = deepcopy(weights.ω⃗)
    ∂Φ_∂n = deepcopy(n)
    ∂Φ_∂n⃗ = deepcopy(n⃗)
    result = zero(coordinates(geometry(functional)))
    function c1(ρ::AbstractArray, T::Real=1)
        result .= 0
        weighted_densities!(n, n⃗, weights, conv, ρ)
        dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional, n, n⃗)
        for a in keys(∂Φ_∂n)
            result .-= conv(∂Φ_∂n[a], δn_δρ[a])
        end
        for a in keys(∂Φ_∂n⃗)
            result .-= conv(∂Φ_∂n⃗[a], δn⃗_δρ[a])
        end
        result
    end
end

Φ1(n, n⃗) = @. -n[0] * log(1 - n[3])

∂Φ1_∂n0(n, n⃗) = @. -log(1 - n[3])
∂Φ1_∂n3(n, n⃗) = @. n[0] / (1 - n[3])

Φ2(n, n⃗) = @. (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) # note the minus in front of the vectorial term

∂Φ2_∂n1(n, n⃗) = @. n[2] / (1 - n[3])
∂Φ2_∂n2(n, n⃗) = @. n[1] / (1 - n[3])
∂Φ2_∂n3(n, n⃗) = @. (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3])^2
∂Φ2_∂n⃗1(n, n⃗) = @. -n⃗[2] / (1 - n[3])
∂Φ2_∂n⃗2(n, n⃗) = @. -n⃗[1] / (1 - n[3])

Φ3(n, n⃗) = @. n[2] * (n[2]^2 - 3 * n⃗[2] ⋅ n⃗[2]) / (24π * (1 - n[3])^2)

∂Φ3_∂n2(n, n⃗) = @. (n[2]^2 - n⃗[2] ⋅ n⃗[2]) / (8π * (1 - n[3])^2)
∂Φ3_∂n3(n, n⃗) = @. n[2] * (n[2]^2 - 3 * n⃗[2] ⋅ n⃗[2]) / (12π * (1 - n[3])^3)
∂Φ3_∂n⃗2(n, n⃗) = @. -n[2] * n⃗[2] / (4π * (1 - n[3])^2)

# See Rosenfeld et al., [Phys. Rev. E **55**, 4245](https://doi.org/10.1103/PhysRevE.55.4245) (1997)
Φ3asym(n, n⃗, q=3) = @. n[2]^3 * (1 - n⃗[2] ⋅ n⃗[2] / n[2]^2)^q / (24π * (1 - n[3])^2)

∂Φ3asym_∂n2(n, n⃗, q=3) = @. (1 - n⃗[2] ⋅ n⃗[2] / n[2]^2)^q * (2 * q * n⃗[2] ⋅ n⃗[2] / (1 - n⃗[2] ⋅ n⃗[2] / n[2]^2) + 3 * n[2]^2) / (8π * (1 - n[3])^2)
∂Φ3asym_∂n3(n, n⃗, q=3) = @. n[2]^3 * (1 - n⃗[2] ⋅ n⃗[2] / n[2]^2)^q / (12π * (1 - n[3])^3)
∂Φ3asym_∂n⃗2(n, n⃗, q=3) = @. -n[2]^3 * q * (1 - n⃗[2] ⋅ n⃗[2] / n[2]^2)^(q-1) * n⃗[2] / n[2]^2 / (12π * (1 - n[3])^2)

const PercusFunctional{T<:Real,Geom<:OneDimensionalGeometry{T}} = FMTFunctional{T,Geom,:Percus}

"""
    PercusFunctional(geom::OneDimensionalGeometry; σ::Real=1)

Construct the Percus functional [J. K. Percus, [J. Stat. Phys. **15**, 505](https://doi.org/10.1007/BF01020803) (1976)] for hard rods with size `σ` in the one-dimensional geometry `geom`.
"""
PercusFunctional(geom::OneDimensionalGeometry; σ::Real=1) = PercusFunctional{floattype(geom),typeof(geom)}(geom; σ)

function Φ!(Φ, functional::PercusFunctional, n, n⃗)
    Φ .= Φ1(n, n⃗)
end

function dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::PercusFunctional, n, n⃗)
    ∂Φ_∂n[0] .= ∂Φ1_∂n0(n, n⃗)
    ∂Φ_∂n[3] .= ∂Φ1_∂n3(n, n⃗)
end

const ThreeDimensionalGeometries{T<:Real} = Union{<:PlanarGeometry{T},<:SphericalShellGeometry{T},<:SphericalGeometry{T}}

const RosenfeldFunctional{T<:Real,Geom<:ThreeDimensionalGeometries{T}} = FMTFunctional{T,Geom,:Rosenfeld}

"""
    RosenfeldFunctional(geom::ThreeDimensionalGeometries; σ::Real=1)

Construct the Rosenfeld FMT functional [Y. Rosenfeld, [Phys. Rev. Lett. **63**, 980](https://doi.org/10.1103/PhysRevLett.63.980) (1989)] for hard spheres with diameter `σ` in the geometry `geom`.
Note that the current implementation fixes a sign error [S. Phan et al., [Phys. Rev. E **48**, 618](https://doi.org/10.1103/PhysRevE.48.618) (1993)] in one of the terms of ``\\Phi(\\{n_\\alpha(\\vec{r})\\})`` in the original publication.
"""
RosenfeldFunctional(geom::ThreeDimensionalGeometries; σ::Real=1) = RosenfeldFunctional{floattype(geom),typeof(geom)}(geom; σ)

function Φ!(Φ, functional::RosenfeldFunctional, n, n⃗)
    Φ .= Φ1(n, n⃗) .+ Φ2(n, n⃗) .+ Φ3(n, n⃗)
end

function dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::RosenfeldFunctional, n, n⃗)
    ∂Φ_∂n[0] .= ∂Φ1_∂n0(n, n⃗)
    ∂Φ_∂n[1] .= ∂Φ2_∂n1(n, n⃗)
    ∂Φ_∂n[2] .= ∂Φ2_∂n2(n, n⃗) .+ ∂Φ3_∂n2(n, n⃗)
    ∂Φ_∂n[3] .= ∂Φ1_∂n3(n, n⃗) .+ ∂Φ2_∂n3(n, n⃗) .+ ∂Φ3_∂n3(n, n⃗)
    ∂Φ_∂n⃗[1] .= ∂Φ2_∂n⃗1(n, n⃗)
    ∂Φ_∂n⃗[2] .= ∂Φ2_∂n⃗2(n, n⃗) .+ ∂Φ3_∂n⃗2(n, n⃗)
end

const WhiteBearFunctional{T<:Real,Geom<:Union{<:PlanarGeometry{T},<:SphericalShellGeometry{T}}} = FMTFunctional{T,Geom,:WhiteBear}

"""
    WhiteBearFunctional(geom::Union{<:PlanarGeometry,<:SphericalShellGeometry}; σ::Real=1)

Construct the White Bear FMT functional [R. Roth et. al., [J. Phys. Condens. Matter **14**, 12063](https://doi.org/10.1088/0953-8984/14/46/313) (2002)] for hard spheres with diameter `σ` in the geometry `geom`.
"""
WhiteBearFunctional(geom::Union{<:PlanarGeometry,<:SphericalShellGeometry}; σ::Real=1) = WhiteBearFunctional{floattype(geom),typeof(geom)}(geom; σ)

f3(n3) = @. 2 * (n3 + (1 - n3)^2 * log(1 - n3)) / (3 * n3^2)
df3_dn3(n3) = @. 2 * (n3 * (n3 - 2) - 2 * (1 - n3) * log(1 - n3)) / (3 * n3^3)

function Φ!(Φ, functional::WhiteBearFunctional, n, n⃗)
    Φ .= Φ1(n, n⃗) .+ Φ2(n, n⃗) .+ f3(n[3]) .* Φ3(n, n⃗)
end

function dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::WhiteBearFunctional, n, n⃗)
    ∂Φ_∂n[0] .= ∂Φ1_∂n0(n, n⃗)
    ∂Φ_∂n[1] .= ∂Φ2_∂n1(n, n⃗)
    ∂Φ_∂n[2] .= ∂Φ2_∂n2(n, n⃗) .+ f3(n[3]) .* ∂Φ3_∂n2(n, n⃗)
    ∂Φ_∂n[3] .= ∂Φ1_∂n3(n, n⃗) .+ ∂Φ2_∂n3(n, n⃗) .+ df3_dn3(n[3]) .* Φ3(n, n⃗) .+ f3(n[3]) .* ∂Φ3_∂n3(n, n⃗)
    ∂Φ_∂n⃗[1] .= ∂Φ2_∂n⃗1(n, n⃗)
    ∂Φ_∂n⃗[2] .= ∂Φ2_∂n⃗2(n, n⃗) .+ f3(n[3]) .* ∂Φ3_∂n⃗2(n, n⃗)
end

const WhiteBearMkIIFunctional{T<:Real,Geom<:Union{<:PlanarGeometry{T},<:SphericalShellGeometry{T}}} = FMTFunctional{T,Geom,:WhiteBearMkII}

"""
    WhiteBearMkIIFunctional(geom::Union{<:PlanarGeometry,<:SphericalShellGeometry}; σ::Real=1)

Construct the White Bear MkII FMT functional [H. Hansen-Goos and R. Roth, [J. Phys. Condens. Matter **18**, 8413](https://doi.org/10.1088/0953-8984/18/37/002) (2006)] for hard spheres with diameter `σ` in the geometry `geom`.
"""
WhiteBearMkIIFunctional(geom::Union{<:PlanarGeometry,<:SphericalShellGeometry}; σ::Real=1) = WhiteBearMkIIFunctional{floattype(geom),typeof(geom)}(geom; σ)

ϕ2(n3, logresult) = @. (2 * n3 - n3^2 + 2 * (1 - n3) * logresult) / n3
dϕ2_dn3(n3, logresult) = @. -(n3 * (2 + n3) + 2 * logresult) / n3^2

ϕ3(n3, logresult) = @. (2 * n3 - 3 * n3^2 + 2 * n3^3 + 2 * (1 - n3)^2 * logresult) / n3^2
dϕ3_dn3(n3, logresult) = @. -2 * (1 - n3) * (n3 * (2 + n3) + 2 * logresult) / n3^3

function Φ!(Φ, functional::WhiteBearMkIIFunctional, n, n⃗)
    logresult = @. log(1 - n[3])
    Φ .= Φ1(n, n⃗) .+ (1 .+ ϕ2(n[3], logresult) ./ 3) .* Φ2(n, n⃗) .+ (1 .- ϕ3(n[3], logresult) ./ 3) .* Φ3(n, n⃗)
end

function dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::WhiteBearMkIIFunctional, n, n⃗)
    logresult = @. log(1 - n[3])
    ∂Φ_∂n[0] .= ∂Φ1_∂n0(n, n⃗)
    ∂Φ_∂n[1] .= (1 .+ ϕ2(n[3], logresult) ./ 3) .* ∂Φ2_∂n1(n, n⃗)
    ∂Φ_∂n[2] .=
        (1 .+ ϕ2(n[3], logresult) ./ 3) .* ∂Φ2_∂n2(n, n⃗) .+
        (1 .- ϕ3(n[3], logresult) ./ 3) .* ∂Φ3_∂n2(n, n⃗)
    ∂Φ_∂n[3] .=
        ∂Φ1_∂n3(n, n⃗) .+
        dϕ2_dn3(n[3], logresult) ./ 3 .* Φ2(n, n⃗) .+ (1 .+ ϕ2(n[3], logresult) ./ 3) .* ∂Φ2_∂n3(n, n⃗) .-
        dϕ3_dn3(n[3], logresult) ./ 3 .* Φ3(n, n⃗) .+ (1 .- ϕ3(n[3], logresult) ./ 3) .* ∂Φ3_∂n3(n, n⃗)
    ∂Φ_∂n⃗[1] .= (1 .+ ϕ2(n[3], logresult) ./ 3) .* ∂Φ2_∂n⃗1(n, n⃗)
    ∂Φ_∂n⃗[2] .=
        (1 .+ ϕ2(n[3], logresult) ./ 3) .* ∂Φ2_∂n⃗2(n, n⃗) .+
        (1 .- ϕ3(n[3], logresult) ./ 3) .* ∂Φ3_∂n⃗2(n, n⃗)
end
