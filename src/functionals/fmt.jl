using LinearAlgebra
using StaticArrays

"""
Abstract base class for functionals that describe hard core systems with fundamental measure theory (FMT).

The excess free energy possesses the general form

``\\beta F_\\mathrm{exc}[\\rho] = \\int \\mathrm{d}\\vec{r} \\Phi(\\{n_\\alpha(\\vec{r})\\})``

with (scalar and vectorial) weighted densities ``n_\\alpha(\\vec{r}) = (\\omega_\\alpha * \\rho)(\\vec{r})`` that are obtained from convolutions of the density profile ``\\rho(\\vec{r})`` with appropriate weight functions ``\\{\\omega_\\alpha(\\vec{r})\\}``.

Subclasses can differ in the form of ``\\Phi(\\{n_\\alpha(\\vec{r})\\})`` and in the choice of ``\\{\\omega_\\alpha\\}``.
"""
abstract type AbstractFMTFunctional{T,Geom} <: AbstractFunctional{T,Geom} end

function Fexc_func(functional::AbstractFMTFunctional)
    weights = functional.weights
    conv = conv_func(functional.geom)
    integrate = integrate_func(functional.geom)
    n = deepcopy(weights.ω)
    n⃗ = deepcopy(weights.ω⃗)
    invalidtozero = x -> all(isfinite, x) ? x : zero(x)
    Φ = zero(coordinates(functional.geom))
    function Fexc(ρ::AbstractArray, T::Real=1)
        weighted_densities!(n, n⃗, weights, conv, ρ)
        Φ!(Φ, functional, n, n⃗)
        replace!(invalidtozero, Φ)
        T .* integrate(Φ)
    end
end

function c₁_func(functional::AbstractFMTFunctional)
    weights = functional.weights
    conv = conv_func(functional.geom)
    δn_δρ = weights.δn_δρ
    δn⃗_δρ = weights.δn⃗_δρ
    n = deepcopy(weights.ω)
    n⃗ = deepcopy(weights.ω⃗)
    ∂ϕ_∂n = deepcopy(n)
    ∂ϕ_∂n⃗ = deepcopy(n⃗)
    invalidtozero = x -> all(isfinite, x) ? x : zero(x)
    epssafe = eps(100.0)
    result = zero(coordinates(functional.geom))
    function c₁(ρ::AbstractArray, T::Real=1)
        result .= 0
        weighted_densities!(n, n⃗, weights, conv, ρ)
        clamp!(n[3], epssafe, 1 - epssafe) # avoid invalid values in log or in fraction
        dϕ!(∂ϕ_∂n, ∂ϕ_∂n⃗, functional, n, n⃗)
        for a in keys(∂ϕ_∂n)
            replace!(invalidtozero, ∂ϕ_∂n[a])
            result .-= conv(∂ϕ_∂n[a], δn_δρ[a])
        end
        for a in keys(∂ϕ_∂n⃗)
            replace!(invalidtozero, ∂ϕ_∂n⃗[a])
            result .-= conv(∂ϕ_∂n⃗[a], δn⃗_δρ[a])
        end
        result
    end
end

struct FMTWeights{T<:Real,Geom<:AbstractGeometry{T},A<:AbstractArray{T},S,A⃗<:AbstractArray{<:SVector{S,T}}}
    geom::Geom
    R::T
    ω::Dict{Int,A}
    ω⃗::Dict{Int,A⃗}
    linindep_keys_scalar::Vector{Int}
    linindep_keys_vectorial::Vector{Int}
    δn_δρ::Dict{Int,A}
    δn⃗_δρ::Dict{Int,A⃗}
end

function FMTWeights(geom::PlanarGeometry; R=0.5)
    zs = geom.zs .- geom.zs[1] # correct possible offset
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
    linindep_keys_scalar = collect(keys(ω))
    linindep_keys_vectorial = collect(keys(ω⃗))
    ω[0] = deepcopy(ω[2])
    ω[1] = deepcopy(ω[2])
    ω⃗[1] = deepcopy(ω⃗[2])
    δn_δρ = typeof(ω)(a => s for (a, s) in ω)
    δn⃗_δρ = typeof(ω⃗)(a => -v for (a, v) in ω⃗)
    weights = FMTWeights(geom, R, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
    fill_lindep!(ω, ω⃗, weights)
    fill_lindep!(δn_δρ, δn⃗_δρ, weights)
    weights
end

function FMTWeights(geom::SphericalGeometry; R=0.5)
    rs = geom.rs .- geom.rs[1] # correct possible offset
    ω = Dict{Int,Vector{floattype(geom)}}()
    ω⃗ = Dict{Int,Vector{SVector{2,floattype(geom)}}}()
    ω_funcs = Dict(
        2 => r -> 2π * R * heaviside(R - r),
        3 => r -> π * (R^2 - r^2) * heaviside(R - r)
    )
    # Integrating out vectorial functions of the form f(r)êᵣ results in two terms which can be used in regular convolutions.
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
    linindep_keys_scalar = collect(keys(ω))
    linindep_keys_vectorial = collect(keys(ω⃗))
    ω[0] = deepcopy(ω[2])
    ω[1] = deepcopy(ω[2])
    ω⃗[1] = deepcopy(ω⃗[2])
    δn_δρ = typeof(ω)(a => s for (a, s) in ω)
    δn⃗_δρ = typeof(ω⃗)(a => map(x -> [-x[1], x[2]], v) for (a, v) in ω⃗)
    weights = FMTWeights(geom, R, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
    fill_lindep!(ω, ω⃗, weights)
    fill_lindep!(δn_δρ, δn⃗_δρ, weights)
    weights
end

function weighted_densities!(n::Dict, n⃗::Dict, weights::FMTWeights, conv::Function, ρ::AbstractArray)
    ω = weights.ω
    ω⃗ = weights.ω⃗
    for a in weights.linindep_keys_scalar
        n[a] .= conv(ρ, ω[a])
    end
    for a in weights.linindep_keys_vectorial
        n⃗[a] .= conv(ρ, ω⃗[a])
    end
    fill_lindep!(n, n⃗, weights)
end

function fill_lindep!(s, v⃗, weights::FMTWeights)
    R = weights.R
    s[0] .= s[2] ./ (4π * R^2)
    s[1] .= s[2] ./ (4π * R)
    v⃗[1] .= v⃗[2] ./ (4π * R)
    s, v⃗
end

macro generate_fmtstruct(fmttype)
    quote
        struct $fmttype{T<:Real,Geom<:AbstractGeometry{T},Weights<:FMTWeights{T,Geom}} <: AbstractFMTFunctional{T,Geom}
            geom::Geom
            weights::Weights
            function $fmttype(geom::AbstractGeometry; R::Real=0.5)
                ensurepadding!(geom, 2R)
                weights = FMTWeights(geom; R)
                new{floattype(geom),typeof(geom),typeof(weights)}(geom, weights)
            end
        end
    end
end

"""
    RosenfeldFMTFunctional(geom::AbstractGeometry; R::Real=0.5)

Construct the Rosenfeld FMT functional [Y. Rosenfeld, [Phys. Rev. Lett. **63**, 980](https://doi.org/10.1103/PhysRevLett.63.980) (1989)] for hard spheres with radius `R` in the geometry `geom`.
"""
@generate_fmtstruct RosenfeldFMTFunctional

function Φ!(Φ, functional::RosenfeldFMTFunctional, n, n⃗)
    @. Φ = -n[0] * log(1 - n[3]) +
           (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
           (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) / (24π * (1 - n[3])^2)
end

function dϕ!(∂ϕ_∂n, ∂ϕ_∂n⃗, functional::RosenfeldFMTFunctional, n, n⃗)
    @. ∂ϕ_∂n[0] = -log(1 - n[3])
    @. ∂ϕ_∂n[1] = n[2] / (1 - n[3])
    @. ∂ϕ_∂n[2] = n[1] / (1 - n[3]) +
                  (n[2]^2 - n⃗[2] ⋅ n⃗[2]) / (8π * (1 - n[3])^2)
    @. ∂ϕ_∂n[3] = n[0] / (1 - n[3]) +
                  (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3])^2 +
                  (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) / (12π * (1 - n[3])^3)
    @. ∂ϕ_∂n⃗[1] = -n⃗[2] / (1 - n[3])
    @. ∂ϕ_∂n⃗[2] = -n⃗[1] / (1 - n[3]) -
                   n[2] * n⃗[2] / (4π * (1 - n[3])^2)
end

"""
    WhiteBearFMTFunctional(geom::AbstractGeometry; R::Real=0.5)

Construct the White Bear FMT functional [R. Roth et. al., [J. Phys. Condens. Matter **14**, 12063](https://doi.org/10.1088/0953-8984/14/46/313) (2002)] for hard spheres with radius `R` in the geometry `geom`.
"""
@generate_fmtstruct WhiteBearFMTFunctional

function Φ!(Φ, functional::WhiteBearFMTFunctional, n, n⃗)
    @. Φ = -n[0] * log(1 - n[3]) +
           (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
           (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) * (n[3] + (1 - n[3])^2 * log(1 - n[3])) / (36π * n[3]^2 * (1 - n[3])^2)
end

function dϕ!(∂ϕ_∂n, ∂ϕ_∂n⃗, functional::WhiteBearFMTFunctional, n, n⃗)
    @. ∂ϕ_∂n[0] = -log(1 - n[3])
    @. ∂ϕ_∂n[1] = n[2] / (1 - n[3])
    @. ∂ϕ_∂n[2] = n[1] / (1 - n[3]) +
                  (n[2]^2 - n⃗[2] ⋅ n⃗[2]) * (n[3] + (1 - n[3])^2 * log(1 - n[3])) / (12π * n[3]^2 * (1 - n[3])^2)
    @. ∂ϕ_∂n[3] = n[0] / (1 - n[3]) +
                  (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3])^2 -
                  (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) * (2(1 - n[3])^3 * log(1 - n[3]) + n[3] * (2 - 5n[3] + n[3]^2)) / (36π * n[3]^3 * (1 - n[3])^3)
    @. ∂ϕ_∂n⃗[1] = -n⃗[2] / (1 - n[3])
    @. ∂ϕ_∂n⃗[2] = -n⃗[1] / (1 - n[3]) -
                   n[2] * n⃗[2] * (n[3] + (1 - n[3])^2 * log(1 - n[3])) / (6π * n[3]^2 * (1 - n[3])^2)
end

"""
    WhiteBearMkIIFMTFunctional(geom::AbstractGeometry; R::Real=0.5)

Construct the White Bear MkII FMT functional [H. Hansen-Goos and R. Roth, [J. Phys. Condens. Matter **18**, 8413](https://doi.org/10.1088/0953-8984/18/37/002) (2006)] for hard spheres with radius `R` in the geometry `geom`.
"""
@generate_fmtstruct WhiteBearMkIIFMTFunctional

# log is expensive, so precalculate logresult = log(1 - n₃) and give it to the following expressions
ϕ₂(n₃, logresult) = (2n₃ - n₃^2 + 2(1 - n₃) * logresult) / n₃
dϕ₂_dn₃(n₃, logresult) = -(n₃ * (2 + n₃) + 2logresult) / n₃^2
ϕ₃(n₃, logresult) = (2n₃ - 3n₃^2 + 2n₃^3 + 2(1 - n₃)^2 * logresult) / n₃^2
dϕ₃_dn₃(n₃, logresult) = -2(1 - n₃) * (n₃ * (2 + n₃) + 2logresult) / n₃^3

function Φ!(Φ, functional::WhiteBearMkIIFMTFunctional, n, n⃗)
    logresult = @. log(1 - n[3])
    @. Φ = -n[0] * logresult +
           (1 + ϕ₂(n[3], logresult) / 3) * (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
           (1 - ϕ₃(n[3], logresult) / 3) * (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) / (24π * (1 - n[3])^2)
end

function dϕ!(∂ϕ_∂n, ∂ϕ_∂n⃗, functional::WhiteBearMkIIFMTFunctional, n, n⃗)
    logresult = @. log(1 - n[3])
    @. ∂ϕ_∂n[0] = -logresult
    @. ∂ϕ_∂n[1] = (1 + ϕ₂(n[3], logresult) / 3) * n[2] / (1 - n[3])
    @. ∂ϕ_∂n[2] = (1 + ϕ₂(n[3], logresult) / 3) * n[1] / (1 - n[3]) +
                  (1 - ϕ₃(n[3], logresult) / 3) * (n[2]^2 - n⃗[2] ⋅ n⃗[2]) / (8π * (1 - n[3])^2)
    @. ∂ϕ_∂n[3] = n[0] / (1 - n[3]) +
                  (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) * (dϕ₂_dn₃(n[3], logresult) / 3 + (1 + ϕ₂(n[3], logresult) / 3) / (1 - n[3])) / (1 - n[3]) +
                  (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) * (-dϕ₃_dn₃(n[3], logresult) / 3 + 2(1 - ϕ₃(n[3], logresult) / 3) / (1 - n[3])) / (24π * (1 - n[3])^2)
    @. ∂ϕ_∂n⃗[1] = -(1 + ϕ₂(n[3], logresult) / 3) * n⃗[2] / (1 - n[3])
    @. ∂ϕ_∂n⃗[2] = -(1 + ϕ₂(n[3], logresult) / 3) * n⃗[1] / (1 - n[3]) -
                   (1 - ϕ₃(n[3], logresult) / 3) * n[2] * n⃗[2] / (4π * (1 - n[3])^2)
end
