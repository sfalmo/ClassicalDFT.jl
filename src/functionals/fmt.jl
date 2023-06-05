using LinearAlgebra
using StaticArrays

"""
Abstract base class for functionals that describe hard core systems with fundamental measure theory (FMT).

The excess free energy possesses the general form

``\\beta F_\\mathrm{exc}[\\rho] = \\int \\mathrm{d}\\vec{r} \\Phi(\\{n_\\alpha(\\vec{r})\\})``

with (scalar and vectorial) weighted densities ``n_\\alpha(\\vec{r}) = (\\omega_\\alpha * \\rho)(\\vec{r})`` that are obtained from convolutions of the density profile ``\\rho(\\vec{r})`` with appropriate weight functions ``\\{\\omega_\\alpha(\\vec{r})\\}``.

Subclasses can differ in the form of ``\\Phi(\\{n_\\alpha(\\vec{r})\\})`` and in the choice of ``\\{\\omega_\\alpha\\}``.
"""
abstract type AbstractFMTFunctional <: AbstractFunctional end

function Fexc_func(functional::AbstractFMTFunctional)
    weights = functional.weights
    conv = conv_func(functional.geom)
    integrate = integrate_func(functional.geom)
    n = deepcopy(weights.ω)
    n⃗ = deepcopy(weights.ω⃗)
    invalidtozero = x -> all(isfinite, x) ? x : zero(x)
    Φ = zero(coordinates(functional.geom))
    function Fexc(ρ::Array, β::Number=1)
        weighted_densities!(n, n⃗, weights, conv, ρ)
        Φ!(Φ, functional, n, n⃗)
        replace!(invalidtozero, Φ)
        integrate(Φ)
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
    function c₁(ρ::Array, β::Number=1)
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

struct FMTWeights
    ω::Dict{Int,Array{Float64}}
    ω_linindep_keys::Vector{Int}
    ω⃗::Dict{Int,Array{<:SVector}}
    ω⃗_linindep_keys::Vector{Int}
    δn_δρ::Dict{Int,Array{Float64}}
    δn⃗_δρ::Dict{Int,Array{<:SVector}}
    fill_lindep!::Function
end

function FMTWeights(geom::PlanarGeometry; R=0.5)
    zs = geom.zs .- geom.zs[1] # correct possible offset
    ω = Dict{Int,Vector{Float64}}()
    ω⃗ = Dict{Int,Vector{SVector{1,Float64}}}()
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
    ω_linindep_keys = collect(keys(ω))
    ω⃗_linindep_keys = collect(keys(ω⃗))
    ω[0] = deepcopy(ω[2])
    ω[1] = deepcopy(ω[2])
    ω⃗[1] = deepcopy(ω⃗[2])
    function fill_lindep!(s, v⃗)
        s[0] .= s[2] ./ (4π * R^2)
        s[1] .= s[2] ./ (4π * R)
        v⃗[1] .= v⃗[2] ./ (4π * R)
        s, v⃗
    end
    fill_lindep!(ω, ω⃗)
    δn_δρ = typeof(ω)(a => s for (a, s) in ω)
    δn⃗_δρ = typeof(ω⃗)(a => -v for (a, v) in ω⃗)
    FMTWeights(ω, ω_linindep_keys, ω⃗, ω⃗_linindep_keys, δn_δρ, δn⃗_δρ, fill_lindep!)
end

function FMTWeights(geom::SphericalGeometry; R=0.5)
    rs = geom.rs .- geom.rs[1] # correct possible offset
    ω = Dict{Int,Vector{Float64}}()
    ω⃗ = Dict{Int,Vector{SVector{2,Float64}}}()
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
    ω_linindep_keys = collect(keys(ω))
    ω⃗_linindep_keys = collect(keys(ω⃗))
    ω[0] = deepcopy(ω[2])
    ω[1] = deepcopy(ω[2])
    ω⃗[1] = deepcopy(ω⃗[2])
    function fill_lindep!(s, v⃗)
        s[0] .= s[2] ./ (4π * R^2)
        s[1] .= s[2] ./ (4π * R)
        v⃗[1] .= v⃗[2] ./ (4π * R)
        s, v⃗
    end
    fill_lindep!(ω, ω⃗)
    δn_δρ = typeof(ω)(a => s for (a, s) in ω)
    δn⃗_δρ = typeof(ω⃗)(a => map(x -> [-x[1], x[2]], v) for (a, v) in ω⃗)
    FMTWeights(ω, ω_linindep_keys, ω⃗, ω⃗_linindep_keys, δn_δρ, δn⃗_δρ, fill_lindep!)
end

function weighted_densities!(n::Dict, n⃗::Dict, weights::FMTWeights, conv::Function, ρ::Array)
    ω = weights.ω
    ω⃗ = weights.ω⃗
    for a in weights.ω_linindep_keys
        n[a] .= conv(ρ, ω[a])
    end
    for a in weights.ω⃗_linindep_keys
        n⃗[a] .= conv(ρ, ω⃗[a])
    end
    weights.fill_lindep!(n, n⃗)
end

"""
    RosenfeldFMTFunctional(geom::AbstractGeometry; R::Number=0.5)

Construct the Rosenfeld FMT functional [Y. Rosenfeld, [Phys. Rev. Lett. 63, 980 (1989)](https://doi.org/10.1103/PhysRevLett.63.980)] for hard spheres with radius `R` in the geometry `geom`.
"""
struct RosenfeldFMTFunctional <: AbstractFMTFunctional
    geom::AbstractGeometry
    weights::FMTWeights
    function RosenfeldFMTFunctional(geom::AbstractGeometry; R::Number=0.5)
        ensurepadding!(geom, 2R)
        new(geom, FMTWeights(geom; R))
    end
end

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
    WhiteBearFMTFunctional(geom::AbstractGeometry; R::Number=0.5)

Construct the White Bear FMT functional [R. Roth et. al., [J. Phys. Condens. Matter 14, 12063 (2002)](https://doi.org/10.1088/0953-8984/14/46/313)] for hard spheres with radius `R` in the geometry `geom`.
"""
struct WhiteBearFMTFunctional <: AbstractFMTFunctional
    geom::AbstractGeometry
    weights::FMTWeights
    function WhiteBearFMTFunctional(geom::AbstractGeometry; R::Number=0.5)
        ensurepadding!(geom, 2R)
        new(geom, FMTWeights(geom; R))
    end
end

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
    WhiteBearMkIIFMTFunctional(geom::AbstractGeometry; R::Number=0.5)

Construct the White Bear MkII FMT functional [H. Hansen-Goos and R. Roth, [J. Phys. Condens. Matter 18, 8413 (2006)](https://doi.org/10.1088/0953-8984/18/37/002)] for hard spheres with radius `R` in the geometry `geom`.
"""
struct WhiteBearMkIIFMTFunctional <: AbstractFMTFunctional
    geom::AbstractGeometry
    weights::FMTWeights
    function WhiteBearMkIIFMTFunctional(geom::AbstractGeometry; R::Number=0.5)
        ensurepadding!(geom, 2R)
        new(geom, FMTWeights(geom; R))
    end
end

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
