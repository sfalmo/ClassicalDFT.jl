struct FMTWeights
    geom::AbstractGeometry
    ω::Dict{Int,AbstractArray}
    ω⃗::Dict{Int,AbstractArray}
    δn_δρ::Dict{Int,AbstractArray}
    δn⃗_δρ::Dict{Int,AbstractArray}
end

function FMTWeights(geom::PlanarGeometry; R=0.5)
    zs = geom.zs .- geom.zs[1] # correct possible dz/2 offset
    ω = Dict{Int,Vector{Float64}}()
    ω⃗ = Dict{Int,Vector{Vector{Float64}}}()
    ω_funcs = Dict(
        0 => (z) -> 1 / (2R) * heaviside(R - z),
        1 => (z) -> 1 / 2 * heaviside(R - z),
        2 => (z) -> 2π * R * heaviside(R - z),
        3 => (z) -> π * (R^2 - z^2) * heaviside(R - z)
    )
    ω⃗_funcs = Dict(
        1 => (z) -> [z / (2R) * heaviside(R - z)],
        2 => (z) -> [2π * z * heaviside(R - z)]
    )
    for a in keys(ω_funcs)
        ω[a] = ω_funcs[a].(zs)
        ω[a][2:end] += reverse(ω[a])[1:end-1]
    end
    for a in keys(ω⃗_funcs)
        ω⃗[a] = ω⃗_funcs[a].(zs)
        ω⃗[a][2:end] -= reverse(ω⃗[a])[1:end-1]
    end
    δn_δρ = Dict(a => s for (a, s) in ω)
    δn⃗_δρ = Dict(a => -v for (a, v) in ω⃗)
    FMTWeights(geom, ω, ω⃗, δn_δρ, δn⃗_δρ)
end

function FMTWeights(geom::SphericalGeometryIntegratedOut; R=0.5)
    rs = geom.rs
    ω = Dict{Int,Vector{Float64}}()
    ω⃗ = Dict{Int,Vector{Vector{Float64}}}()
    ω_funcs = Dict(
        0 => (r) -> 1 / (2R) * heaviside(R - r),
        1 => (r) -> 1 / 2 * heaviside(R - r),
        2 => (r) -> 2π * R * heaviside(R - r),
        3 => (r) -> π * (R^2 - r^2) * heaviside(R - r)
    )
    # Integrating out vectorial functions of the form f(r)êᵣ results in two terms which can be used in regular convolutions.
    ω⃗_funcs = Dict(
        1 => (r) -> [-1 / (2R) * r * heaviside(R - r), 1 / (4R) * (R^2 - r^2) * heaviside(R - r)],
        2 => (r) -> [-2π * r * heaviside(R - r), π * (R^2 - r^2) * heaviside(R - r)]
    )
    for a in keys(ω_funcs)
        ω[a] = ω_funcs[a].(rs)
    end
    for a in keys(ω⃗_funcs)
        ω⃗[a] = ω⃗_funcs[a].(rs)
    end
    δn_δρ = Dict(a => s for (a, s) in ω)
    δn⃗_δρ = Dict(a => map(x -> [-x[1], x[2]], v) for (a, v) in ω⃗)
    FMTWeights(geom, ω, ω⃗, δn_δρ, δn⃗_δρ)
end

function weighted_densities(weights::FMTWeights, ρ::AbstractArray)
    conv = conv_func(weights.geom)
    ω = weights.ω
    ω⃗ = weights.ω⃗
    n = Dict()
    n⃗ = Dict()
    mask!(ρ, weights.geom)
    for a in keys(ω)
        n[a] = mask!(conv(ρ, ω[a]), weights.geom)
    end
    for a in keys(ω⃗)
        n⃗[a] = mask!(conv(ρ, ω⃗[a]), weights.geom)
    end
    n, n⃗
end
