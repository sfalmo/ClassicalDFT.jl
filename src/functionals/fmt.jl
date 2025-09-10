using FFTW
using LinearAlgebra
using StaticArrays

function fill_lindep!(s, v⃗, R)
    s[0] .= s[2] ./ (4π * R^2)
    s[1] .= s[2] ./ (4π * R)
    v⃗[1] .= v⃗[2] ./ (4π * R)
    s, v⃗
end

function _get_weight_functions_projected(zs::AbstractVector{<:Real}, R::Real=0.5; _...)
    ω̄ = Dict{Int,Vector{eltype(zs)}}()
    ω̄⃗ = Dict{Int,Vector{SVector{1,eltype(zs)}}}()
    ω̄_funcs = Dict(
        2 => z -> 2π * R * heaviside(R - z),
        3 => z -> π * (R^2 - z^2) * heaviside(R - z)
    )
    ω̄⃗_funcs = Dict(
        2 => z -> [2π * z * heaviside(R - z)]
    )
    for a in keys(ω̄_funcs)
        ω̄[a] = ω̄_funcs[a].(zs)
        ω̄[a][2:end] += reverse(ω̄[a])[1:end-1]
    end
    for a in keys(ω̄⃗_funcs)
        ω̄⃗[a] = ω̄⃗_funcs[a].(zs)
        ω̄⃗[a][2:end] -= reverse(ω̄⃗[a])[1:end-1]
    end
    ω̄[0] = deepcopy(ω̄[2])
    ω̄[1] = deepcopy(ω̄[2])
    ω̄⃗[1] = deepcopy(ω̄⃗[2])
    fill_lindep!(ω̄, ω̄⃗, R)
    return ω̄, ω̄⃗
end

function _get_weight_functions_Fourier(rs::AbstractVector{<:Real}, R::Real=0.5; p_lanczos::Real=1.0, _...)
    ω̃ = Dict{Int,Vector{eltype(rs)}}()
    iω̃⃗ = Dict{Int,Vector{SVector{1,eltype(rs)}}}()
    ks = ks_spherical(rs)
    lanczos = sinc.(ks ./ ks[end]) .^ p_lanczos
    ω̃[2] = 4π * R^2 * sinc.(2 * ks * R) .* lanczos
    ω̃[3] = -2/π * R^2 * cosc.(2 * ks * R) ./ ks .* lanczos
    ω̃[3][1] = 4π * R^3 / 3
    iω̃⃗[2] = reinterpret(eltype(valtype(iω̃⃗)), ks .* ω̃[3])
    ω̃[0] = deepcopy(ω̃[2])
    ω̃[1] = deepcopy(ω̃[2])
    iω̃⃗[1] = deepcopy(iω̃⃗[2])
    fill_lindep!(ω̃, iω̃⃗, R)
    return ω̃, iω̃⃗
end

"""
    get_weight_functions(option, coords::AbstractVector{<:Real}, dr::Real, R::Real=0.5)

Construct the scalar and vectorial weight functions for the given (radial or planar) uniaxial grid `coords` with discretization interval `dr`.
`option` can be:
  - `:projected`: return the projected weight functions `ω̄, ω̄⃗`.
  - `:Fourier_from_projected`: return the weight functions `ω̃, iω̃⃗` in Fourier space constructed from `ω̄, ω̄⃗` using the projection-slice theorem.
  - `:Fourier`: return the weight functions `ω̃, iω̃⃗` via analytic evaluation in Fourier space.
  - `:radial_from_projected`: return the radially symmetric weight functions `ω, ω⃗` constructed from a backtransform of `ω̃, iω̃⃗`, which in turn is obtained from `ω̄, ω̄⃗` using the projection-slice theorem.
  - `:radial`: return the radially symmetric weight functions `ω, ω⃗` constructed from a backtransform of `ω̃, iω̃⃗` evaluated analytically in Fourier space.
"""
function get_weight_functions(option, coords::AbstractVector{<:Real}, dr::Real, R::Real=0.5; kwargs...)
    rs = copy(coords)
    zs = rs .- rs[1]
    isinteger(R / dr) || @warn "non-optimal grid spacing $dr for R=$R"
    if option != :projected
        zs = vcat(zs, zs .+ zs[end] .+ dr)
    end
    if option ∈ [:projected, :Fourier_from_projected, :radial_from_projected]
        ω̄, ω̄⃗ = _get_weight_functions_projected(zs, R; kwargs...)
        if option == :projected
            return ω̄, ω̄⃗
        end
    end
    if option ∈ [:Fourier_from_projected, :radial_from_projected]
        ω̃ = Dict{Int,Vector{eltype(rs)}}()
        iω̃⃗ = Dict{Int,Vector{SVector{1,eltype(rs)}}}()
        for a in keys(ω̄)
            ω̃[a] = real(rfft(ω̄[a])) * dr
        end
        for a in keys(ω̄⃗)
            iω̃⃗[a] = reinterpret(eltype(valtype(iω̃⃗)), real(im * rfft(reinterpret(eltype(zs), ω̄⃗[a])))) * dr
        end
        if option == :Fourier_from_projected
            return ω̃, iω̃⃗
        end
    end
    if option ∈ [:Fourier, :radial]
        ω̃, iω̃⃗ = _get_weight_functions_Fourier(rs, R; kwargs...)
        if option == :Fourier
            return ω̃, iω̃⃗
        end
    end
    if option ∈ [:radial, :radial_from_projected]
        ω = Dict{Int,Vector{eltype(rs)}}()
        ω⃗ = Dict{Int,Vector{SVector{1,eltype(rs)}}}()
        for a in keys(ω̃)
            ω[a] = ifft_spherical(ω̃[a], rs)
        end
        for a in keys(iω̃⃗)
            ω⃗[a] = ifft_spherical(iω̃⃗[a], rs)
        end
        return ω, ω⃗
    end
    throw(ArgumentError("unknown option $option"))
end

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

function FMTWeights(geom::AbstractGeometry, σ::Real, args...)
    # Convenience wrapper to force type promotion of σ.
    # This avoids having to specify the type parameters in each of the specialized constructors below.
    FMTWeights(geom, floattype(geom)(σ), args...)
end

function FMTWeights(geom::OneDimensionalGeometry; σ::Real=1)
    # The following function constructs the Percus weights.
    # Note that the 1D Percus functional also follows the formal structure of FMT.
    σ = floattype(geom)(σ)
    R = σ / 2
    xs = geom.xs .- geom.xs[1] # correct possible offset
    dx = geom.dx
    # The Dirac distribution in ω[2] is scary, so be on the safe side
    isinteger(R / dx) || throw(ArgumentError("R must be divisible by dx"))
    ω = Dict{Int,Vector{floattype(geom)}}()
    ω⃗ = Dict{Int,Vector{SVector{1,floattype(geom)}}}()
    # We adapt to the index conventions of usual FMT functionals and use ω[3] as the "volume" weight and ω[0] as the "surface" weight
    # This allows reusing the definition of Φ1(n, n⃗) = -n[0] * log(1 - n[3])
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

function FMTWeights(geom::PlanarGeometry; σ::Real=1, kwargs...)
    ω, ω⃗ = get_weight_functions(:projected, geom.zs, geom.dz, σ / 2; kwargs...)
    linindep_keys_scalar = [2, 3]
    linindep_keys_vectorial = [2]
    δn_δρ = deepcopy(ω)
    δn⃗_δρ = deepcopy(ω⃗)
    map!(-, values(δn⃗_δρ))
    FMTWeights(geom, σ, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
end

function FMTWeights(geom::SphericalShellGeometry; σ::Real=1, kwargs...)
    ω, ω⃗ = get_weight_functions(:projected, geom.rs, geom.dr, σ / 2; kwargs...)
    linindep_keys_scalar = [2, 3]
    linindep_keys_vectorial = [2]
    δn_δρ = deepcopy(ω)
    δn⃗_δρ = deepcopy(ω⃗)
    FMTWeights(geom, σ, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
end

function FMTWeights(geom::SphericalGeometry; σ::Real=1, weight_construction=:radial, kwargs...)
    weight_construction ∈ [:radial, :radial_from_projected] || throw(ArgumentError("weight_construction must be ∈ [:radial, :radial_from_projected]"))
    ω, ω⃗ = get_weight_functions(weight_construction, geom.rs, geom.dr, σ / 2; kwargs...)
    linindep_keys_scalar = [2, 3]
    linindep_keys_vectorial = [2]
    δn_δρ = deepcopy(ω)
    δn⃗_δρ = deepcopy(ω⃗)
    map!(-, values(δn⃗_δρ))
    FMTWeights(geom, σ, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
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

fill_lindep!(s, v⃗, weights::FMTWeights) = fill_lindep!(s, v⃗, weights.σ / 2)

"""
Class of functionals that describe hard-core systems with fundamental measure theory (FMT).

The excess free energy possesses the general form
```math
\\beta F_\\mathrm{exc}[\\rho] = \\int \\mathrm{d}\\vec{r} \\Phi(\\{n_\\alpha(\\vec{r})\\})
```
with (scalar and vectorial) weighted densities ``n_\\alpha(\\vec{r}) = (\\omega_\\alpha * \\rho)(\\vec{r})`` that are obtained from convolutions of the density profile ``\\rho(\\vec{r})`` with appropriate weight functions ``\\{\\omega_\\alpha(\\vec{r})\\}``.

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
    Φ = zeros(coordinate_size(geometry(functional)))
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
    result = zeros(coordinate_size(geometry(functional)))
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

const WhiteBearFunctional{T<:Real,Geom<:ThreeDimensionalGeometries{T}} = FMTFunctional{T,Geom,:WhiteBear}

"""
    WhiteBearFunctional(geom::ThreeDimensionalGeometries; σ::Real=1)

Construct the White Bear FMT functional [R. Roth et. al., [J. Phys. Condens. Matter **14**, 12063](https://doi.org/10.1088/0953-8984/14/46/313) (2002)] for hard spheres with diameter `σ` in the geometry `geom`.
"""
WhiteBearFunctional(geom::ThreeDimensionalGeometries; σ::Real=1) = WhiteBearFunctional{floattype(geom),typeof(geom)}(geom; σ)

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

const WhiteBearMkIIFunctional{T<:Real,Geom<:ThreeDimensionalGeometries{T}} = FMTFunctional{T,Geom,:WhiteBearMkII}

"""
    WhiteBearMkIIFunctional(geom::ThreeDimensionalGeometries; σ::Real=1)

Construct the White Bear MkII FMT functional [H. Hansen-Goos and R. Roth, [J. Phys. Condens. Matter **18**, 8413](https://doi.org/10.1088/0953-8984/18/37/002) (2006)] for hard spheres with diameter `σ` in the geometry `geom`.
"""
WhiteBearMkIIFunctional(geom::ThreeDimensionalGeometries; σ::Real=1) = WhiteBearMkIIFunctional{floattype(geom),typeof(geom)}(geom; σ)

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
