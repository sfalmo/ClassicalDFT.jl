struct FMTWeights
    geom::AbstractGeometry
    ω::Dict{Int,AbstractArray}
    ω⃗::Dict{Int,AbstractArray}
    δn_δρ::Dict{Int,AbstractArray}
    δn⃗_δρ::Dict{Int,AbstractArray}
end

ω_funcs(::Type{PlanarGeometry}) = Dict(
    0 => (z, R) -> 1 / (2R),
    1 => (z, R) -> 1 / 2,
    2 => (z, R) -> 2π * R,
    3 => (z, R) -> π * (R^2 - z^2)
)
ω⃗_funcs(::Type{PlanarGeometry}) = Dict(
    1 => (z, R) -> [z / (2R)],
    2 => (z, R) -> [2π * z]
)

function FMTWeights(geom::PlanarGeometry; R=0.5)
    zs = geom.zs .- geom.zs[1] # correct possible dz/2 offset
    ω = Dict()
    ω⃗ = Dict()
    ω_f = ω_funcs(PlanarGeometry)
    ω⃗_f = ω⃗_funcs(PlanarGeometry)
    for a in keys(ω_f)
        ω[a] = ω_f[a].(zs, R)
        ω[a][zs.>R] .= [zero(ω[a][1])]
        ω[a][2:end] += reverse(ω[a])[1:end-1]
    end
    for a in keys(ω⃗_f)
        ω⃗[a] = ω⃗_f[a].(zs, R)
        ω⃗[a][zs.>R] .= [zero(ω⃗[a][1])]
        ω⃗[a][2:end] -= reverse(ω⃗[a])[1:end-1]
    end
    δn_δρ = Dict(a => s for (a, s) in ω)
    δn⃗_δρ = Dict(a => -v for (a, v) in ω⃗)
    FMTWeights(geom, ω, ω⃗, δn_δρ, δn⃗_δρ)
end

function weighted_densities(weights::FMTWeights, ρ::AbstractArray)
    conv = conv_func(weights.geom)
    ω = weights.ω
    ω⃗ = weights.ω⃗
    n = Dict()
    n⃗ = Dict()
    for a in keys(ω)
        n[a] = conv(ρ, ω[a])
    end
    for a in keys(ω⃗)
        n⃗[a] = conv(ρ, ω⃗[a])
    end
    n, n⃗
end
