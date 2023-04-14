using StaticArrays

struct FMTWeights
    geom::AbstractGeometry
    ω::Dict{Int,Array{Float64}}
    ω_linindep_keys::Vector{Int}
    ω⃗::Dict{Int,Array{<:SVector}}
    ω⃗_linindep_keys::Vector{Int}
    δn_δρ::Dict{Int,Array{Float64}}
    δn⃗_δρ::Dict{Int,Array{<:SVector}}
    n::Dict{Int,Array{Float64}}
    n⃗::Dict{Int,Array{<:SVector}}
    fill_lindep!::Function
end

function FMTWeights(geom::PlanarGeometry; R=0.5)
    zs = geom.zs .- geom.zs[1] # correct possible dz/2 offset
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
    function fill_lindep!(s, v⃗)
        s[0] = s[2] ./ (4π * R^2)
        s[1] = s[2] ./ (4π * R)
        v⃗[1] = v⃗[2] ./ (4π * R)
        s, v⃗
    end
    fill_lindep!(ω, ω⃗)
    δn_δρ = typeof(ω)(a => s for (a, s) in ω)
    δn⃗_δρ = typeof(ω⃗)(a => -v for (a, v) in ω⃗)
    n = deepcopy(ω)
    n⃗ = deepcopy(ω⃗)
    FMTWeights(geom, ω, ω_linindep_keys, ω⃗, ω⃗_linindep_keys, δn_δρ, δn⃗_δρ, n, n⃗, fill_lindep!)
end

function FMTWeights(geom::SphericalGeometry; R=0.5)
    rs = geom.rs .- geom.rs[1] # correct offset from Rsolute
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
    function fill_lindep!(s, v⃗)
        s[0] = s[2] ./ (4π * R^2)
        s[1] = s[2] ./ (4π * R)
        v⃗[1] = v⃗[2] ./ (4π * R)
        s, v⃗
    end
    fill_lindep!(ω, ω⃗)
    δn_δρ = typeof(ω)(a => s for (a, s) in ω)
    δn⃗_δρ = typeof(ω⃗)(a => map(x -> [-x[1], x[2]], v) for (a, v) in ω⃗)
    n = Dict{Int,Vector{Float64}}(a => zeros(length(ω[a])) for a in keys(ω))
    n⃗ = Dict{Int,Vector{SVector{1,Float64}}}(a => zeros(SVector{1,Float64}, length(ω⃗[a])) for a in keys(ω⃗))
    FMTWeights(geom, ω, ω_linindep_keys, ω⃗, ω⃗_linindep_keys, δn_δρ, δn⃗_δρ, n, n⃗, fill_lindep!)
end

function weighted_densities!(weights::FMTWeights, ρ::Array)
    conv = weights.geom.conv
    ω = weights.ω
    ω⃗ = weights.ω⃗
    n = weights.n
    n⃗ = weights.n⃗
    for a in weights.ω_linindep_keys
        n[a] .= mask!(conv(ρ, ω[a]), weights.geom)
    end
    for a in weights.ω⃗_linindep_keys
        n⃗[a] .= mask!(conv(ρ, ω⃗[a]), weights.geom)
    end
    weights.fill_lindep!(n, n⃗)
end
