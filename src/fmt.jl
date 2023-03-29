struct FMTWeights
    geom::AbstractGeometry
    ω::Dict{Int,AbstractArray}
    ω⃗::Dict{Int,AbstractArray}
    δn_δρ::Dict{Int,AbstractArray}
    δn⃗_δρ::Dict{Int,AbstractArray}
end

function FMTWeights(geom::PlanarGeometry; R=0.5)
    # Correct possible dz/2 offset
    zs = geom.zs .- geom.zs[1]
    ω_funcs = Dict(
        2 => (z, R) -> 2π * R,
        3 => (z, R) -> π * (R^2 - z^2)
    )
    ω⃗_funcs = Dict(
        2 => (z, R) -> 2π * z
    )
    ω = Dict()
    ω⃗ = Dict()
    for k in keys(ω_funcs)
        ω[k] = ω_funcs[k].(zs, R)
        ω[k][zs.>R] .= 0
        ω[k] .+= [0; reverse(ω[k])[1:end-1]]
    end
    for k in keys(ω⃗_funcs)
        ω⃗[k] = ω⃗_funcs[k].(zs, R)
        ω⃗[k][zs.>R] .= 0
        ω⃗[k] .-= [0; reverse(ω⃗[k])[1:end-1]]
    end
    ω[0] = ω[2] ./ (4π * R^2)
    ω[1] = ω[2] ./ (4π * R)
    ω⃗[1] = ω⃗[2] ./ (4π * R)
    δn_δρ = Dict((k, v) for (k, v) in ω)
    δn⃗_δρ = Dict((k, -v) for (k, v) in ω⃗)
    FMTWeights(geom, ω, ω⃗, δn_δρ, δn⃗_δρ)
end

function weighted_densities(weights::FMTWeights, ρ::AbstractArray)
    conv = weights.geom.conv
    ω = weights.ω
    ω⃗ = weights.ω⃗
    n = Dict()
    n⃗ = Dict()
    for k in keys(ω)
        n[k] = conv(ρ, ω[k])
    end
    for k in keys(ω⃗)
        n⃗[k] = conv(ρ, ω⃗[k])
    end
    n, n⃗
end
