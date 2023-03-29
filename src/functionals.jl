using LinearAlgebra

struct RosenfeldFMTFunctional <: AbstractFMTFunctional
    geom::AbstractGeometry
    weights::FMTWeights
    ϕ::Function
    ∂ϕ_∂n::Dict{Int,Function}
    ∂ϕ_∂n⃗::Dict{Int,Function}
    function RosenfeldFMTFunctional(geom::AbstractGeometry; R::Number=0.5)
        ϕ(n, n⃗) = @. -n[0] * log(1 - n[3]) +
                      (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
                      (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) / (24π * (1 - n[3])^2)
        ∂ϕ_∂n = @. Dict(
            0 => (n, n⃗) -> -log(1 - n[3]),
            1 => (n, n⃗) -> n[2] / (1 - n[3]),
            2 => (n, n⃗) -> n[1] / (1 - n[3]) +
                            (n[2]^2 - n⃗[2] ⋅ n⃗[2]) / (8π * (1 - n[3])^2),
            3 => (n, n⃗) -> n[0] / (1 - n[3]) +
                            (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3])^2 +
                            (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) / (12π * (1 - n[3])^3),
        )
        ∂ϕ_∂n⃗ = @. Dict(
            1 => (n, n⃗) -> -n⃗[2] / (1 - n[3]),
            2 => (n, n⃗) -> -n⃗[1] / (1 - n[3]) -
                            n[2] * n⃗[2] / (4π * (1 - n[3])^2),
        )
        new(geom, FMTWeights(geom; R), ϕ, ∂ϕ_∂n, ∂ϕ_∂n⃗)
    end
end

struct WhiteBearFMTFunctional <: AbstractFMTFunctional
    geom::AbstractGeometry
    weights::FMTWeights
    ϕ::Function
    ∂ϕ_∂n::Dict{Int,Function}
    ∂ϕ_∂n⃗::Dict{Int,Function}
    function WhiteBearFMTFunctional(geom::AbstractGeometry; R::Number=0.5)
        ϕ(n, n⃗) = @. -n[0] * log(1 - n[3]) +
                      (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
                      (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) * (n[3] + (1 - n[3])^2 * log(1 - n[3])) / (36π * n[3]^2 * (1 - n[3])^2)
        ∂ϕ_∂n = @. Dict(
            0 => (n, n⃗) -> -log(1 - n[3]),
            1 => (n, n⃗) -> n[2] / (1 - n[3]),
            2 => (n, n⃗) -> n[1] / (1 - n[3]) +
                            (n[2]^2 - n⃗[2] ⋅ n⃗[2]) * (n[3] + (1 - n[3])^2 * log(1 - n[3])) / (12π * n[3]^2 * (1 - n[3])^2),
            3 => (n, n⃗) -> n[0] / (1 - n[3]) +
                            (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3])^2 -
                            (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) * (2(1 - n[3])^3 * log(1 - n[3]) + n[3] * (2 - 5n[3] + n[3]^2)) / (36π * n[3]^3 * (1 - n[3])^3),
        )
        ∂ϕ_∂n⃗ = @. Dict(
            1 => (n, n⃗) -> -n⃗[2] / (1 - n[3]),
            2 => (n, n⃗) -> -n⃗[1] / (1 - n[3]) -
                            n[2] * n⃗[2] * (n[3] + (1 - n[3])^2 * log(1 - n[3])) / (6π * n[3]^2 * (1 - n[3])^2),
        )
        new(geom, FMTWeights(geom; R), ϕ, ∂ϕ_∂n, ∂ϕ_∂n⃗)
    end
end

struct WhiteBearMkIIFMTFunctional <: AbstractFMTFunctional
    geom::AbstractGeometry
    weights::FMTWeights
    ϕ::Function
    ∂ϕ_∂n::Dict{Int,Function}
    ∂ϕ_∂n⃗::Dict{Int,Function}
    function WhiteBearMkIIFMTFunctional(geom::AbstractGeometry; R::Number=0.5)
        ϕ₂(n₃) = 1 + 1 / 9 * (6n₃ - 3n₃^2 + 6(1 - n₃) * log(1 - n₃)) / n₃
        dϕ₂_dn₃(n₃) = -1 / 3 * (n₃ * (2 + n₃) + 2log(1 - n₃)) / n₃^2
        ϕ₃(n₃) = 1 - 1 / 9 * (6n₃ - 9n₃^2 + 6n₃^3 + 6(1 - n₃)^2 * log(1 - n₃)) / n₃^2
        dϕ₃_dn₃(n₃) = 2 / 3 * (1 - n₃) * (n₃ * (2 + n₃) + 2log(1 - n₃)) / n₃^3
        ϕ(n, n⃗) = @. -n[0] * log(1 - n[3]) +
                      ϕ₂(n[3]) * (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
                      ϕ₃(n[3]) * (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) / (24π * (1 - n[3])^2)
        ∂ϕ_∂n = @. Dict(
            0 => (n, n⃗) -> -log(1 - n[3]),
            1 => (n, n⃗) -> ϕ₂(n[3]) * n[2] / (1 - n[3]),
            2 => (n, n⃗) -> ϕ₂(n[3]) * n[1] / (1 - n[3]) +
                            ϕ₃(n[3]) * (n[2]^2 - n⃗[2] ⋅ n⃗[2]) / (8π * (1 - n[3])^2),
            3 => (n, n⃗) -> n[0] / (1 - n[3]) +
                            (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) * (dϕ₂_dn₃(n[3]) + ϕ₂(n[3]) / (1 - n[3])) / (1 - n[3]) +
                            (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) * (dϕ₃_dn₃(n[3]) + 2ϕ₃(n[3]) / (1 - n[3])) / (24π * (1 - n[3])^2),
        )
        ∂ϕ_∂n⃗ = @. Dict(
            1 => (n, n⃗) -> -ϕ₂(n[3]) * n⃗[2] / (1 - n[3]),
            2 => (n, n⃗) -> -ϕ₂(n[3]) * n⃗[1] / (1 - n[3]) -
                            ϕ₃(n[3]) * n[2] * n⃗[2] / (4π * (1 - n[3])^2),
        )
        new(geom, FMTWeights(geom; R), ϕ, ∂ϕ_∂n, ∂ϕ_∂n⃗)
    end
end

function Ω_func(functional::AbstractFMTFunctional)::Function
    fexc = fexc_func(functional)
    integrate = functional.geom.integrate
    function (ρ::AbstractArray, Vext::AbstractArray, μ::Number)
        integrate((ρ.*(log.(ρ).-1.0)+fexc(ρ)+ρ.*(Vext.-μ))[isfinite.(Vext)])
    end
end

function fexc_func(functional::AbstractFMTFunctional)::Function
    weights = functional.weights
    ϕ = functional.ϕ
    function (ρ::AbstractArray)
        n, n⃗ = weighted_densities(weights, ρ)
        ϕ(n, n⃗)
    end
end

function c₁_func(functional::AbstractFMTFunctional)::Function
    weights = functional.weights
    conv = functional.geom.conv
    ω = weights.ω
    ω⃗ = weights.ω⃗
    δn_δρ = weights.δn_δρ
    δn⃗_δρ = weights.δn⃗_δρ
    ∂ϕ_∂n = functional.∂ϕ_∂n
    ∂ϕ_∂n⃗ = functional.∂ϕ_∂n⃗
    function (ρ::AbstractArray)
        result = zero(ρ)
        n, n⃗ = weighted_densities(weights, ρ)
        for k in keys(ω)
            result .-= conv(∂ϕ_∂n[k](n, n⃗), δn_δρ[k])
        end
        for k in keys(ω⃗)
            result .-= conv(∂ϕ_∂n⃗[k](n, n⃗), δn⃗_δρ[k])
        end
        result
    end
end
