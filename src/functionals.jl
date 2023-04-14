using LinearAlgebra

"""
    RosenfeldFMTFunctional(geom::AbstractGeometry; R::Number=0.5)

Construct the Rosenfeld FMT functional [Y. Rosenfeld, [Phys. Rev. Lett. 63, 980](https://doi.org/10.1103/PhysRevLett.63.980) (1989)] for hard spheres with radius `R` in the geometry `geom`.
"""
struct RosenfeldFMTFunctional <: AbstractFMTFunctional
    geom::AbstractGeometry
    weights::FMTWeights
    ϕ_func::Function
    ∂ϕ_∂n_funcs::Dict{Int,Function}
    ∂ϕ_∂n⃗_funcs::Dict{Int,Function}
    function RosenfeldFMTFunctional(geom::AbstractGeometry; R::Number=0.5)
        ϕ_func(n, n⃗) = @. -n[0] * log(1 - n[3]) +
                      (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
                      (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) / (24π * (1 - n[3])^2)
        ∂ϕ_∂n_funcs = @. Dict(
            0 => (n, n⃗) -> -log(1 - n[3]),
            1 => (n, n⃗) -> n[2] / (1 - n[3]),
            2 => (n, n⃗) -> n[1] / (1 - n[3]) +
                            (n[2]^2 - n⃗[2] ⋅ n⃗[2]) / (8π * (1 - n[3])^2),
            3 => (n, n⃗) -> n[0] / (1 - n[3]) +
                            (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3])^2 +
                            (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) / (12π * (1 - n[3])^3),
        )
        ∂ϕ_∂n⃗_funcs = @. Dict(
            1 => (n, n⃗) -> -n⃗[2] / (1 - n[3]),
            2 => (n, n⃗) -> -n⃗[1] / (1 - n[3]) -
                            n[2] * n⃗[2] / (4π * (1 - n[3])^2),
        )
        new(geom, FMTWeights(geom; R), ϕ_func, ∂ϕ_∂n_funcs, ∂ϕ_∂n⃗_funcs)
    end
end

"""
    WhiteBearFMTFunctional(geom::AbstractGeometry; R::Number=0.5)

Construct the White Bear FMT functional [R. Roth et. al., [J. Phys. Condens. Matter 14, 12063](https://doi.org/10.1088/0953-8984/14/46/313) (2002)] for hard spheres with radius `R` in the geometry `geom`.
"""
struct WhiteBearFMTFunctional <: AbstractFMTFunctional
    geom::AbstractGeometry
    weights::FMTWeights
    ϕ_func::Function
    ∂ϕ_∂n_funcs::Dict{Int,Function}
    ∂ϕ_∂n⃗_funcs::Dict{Int,Function}
    function WhiteBearFMTFunctional(geom::AbstractGeometry; R::Number=0.5)
        ϕ_func(n, n⃗) = @. -n[0] * log(1 - n[3]) +
                      (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
                      (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) * (n[3] + (1 - n[3])^2 * log(1 - n[3])) / (36π * n[3]^2 * (1 - n[3])^2)
        ∂ϕ_∂n_funcs = @. Dict(
            0 => (n, n⃗) -> -log(1 - n[3]),
            1 => (n, n⃗) -> n[2] / (1 - n[3]),
            2 => (n, n⃗) -> n[1] / (1 - n[3]) +
                            (n[2]^2 - n⃗[2] ⋅ n⃗[2]) * (n[3] + (1 - n[3])^2 * log(1 - n[3])) / (12π * n[3]^2 * (1 - n[3])^2),
            3 => (n, n⃗) -> n[0] / (1 - n[3]) +
                            (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3])^2 -
                            (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) * (2(1 - n[3])^3 * log(1 - n[3]) + n[3] * (2 - 5n[3] + n[3]^2)) / (36π * n[3]^3 * (1 - n[3])^3),
        )
        ∂ϕ_∂n⃗_funcs = @. Dict(
            1 => (n, n⃗) -> -n⃗[2] / (1 - n[3]),
            2 => (n, n⃗) -> -n⃗[1] / (1 - n[3]) -
                            n[2] * n⃗[2] * (n[3] + (1 - n[3])^2 * log(1 - n[3])) / (6π * n[3]^2 * (1 - n[3])^2),
        )
        new(geom, FMTWeights(geom; R), ϕ_func, ∂ϕ_∂n_funcs, ∂ϕ_∂n⃗_funcs)
    end
end

"""
    WhiteBearMkIIFMTFunctional(geom::AbstractGeometry; R::Number=0.5)

Construct the White Bear MkII FMT functional [H. Hansen-Goos and R. Roth, [J. Phys. Condens. Matter 18, 8413](https://doi.org/10.1088/0953-8984/18/37/002) (2006)] for hard spheres with radius `R` in the geometry `geom`.
"""
struct WhiteBearMkIIFMTFunctional <: AbstractFMTFunctional
    geom::AbstractGeometry
    weights::FMTWeights
    ϕ_func::Function
    ∂ϕ_∂n_funcs::Dict{Int,Function}
    ∂ϕ_∂n⃗_funcs::Dict{Int,Function}
    function WhiteBearMkIIFMTFunctional(geom::AbstractGeometry; R::Number=0.5)
        ϕ₂(n₃) = (2n₃ - n₃^2 + 2(1 - n₃) * log(1 - n₃)) / n₃
        dϕ₂_dn₃(n₃) = -(n₃ * (2 + n₃) + 2log(1 - n₃)) / n₃^2
        ϕ₃(n₃) = (2n₃ - 3n₃^2 + 2n₃^3 + 2(1 - n₃)^2 * log(1 - n₃)) / n₃^2
        dϕ₃_dn₃(n₃) = -2(1 - n₃) * (n₃ * (2 + n₃) + 2log(1 - n₃)) / n₃^3
        ϕ_func(n, n⃗) = @. -n[0] * log(1 - n[3]) +
                      (1 + ϕ₂(n[3]) / 3) * (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
                      (1 - ϕ₃(n[3]) / 3) * (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) / (24π * (1 - n[3])^2)
        ∂ϕ_∂n_funcs = @. Dict(
            0 => (n, n⃗) -> -log(1 - n[3]),
            1 => (n, n⃗) -> (1 + ϕ₂(n[3]) / 3) * n[2] / (1 - n[3]),
            2 => (n, n⃗) -> (1 + ϕ₂(n[3]) / 3) * n[1] / (1 - n[3]) +
                            (1 - ϕ₃(n[3]) / 3) * (n[2]^2 - n⃗[2] ⋅ n⃗[2]) / (8π * (1 - n[3])^2),
            3 => (n, n⃗) -> n[0] / (1 - n[3]) +
                            (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) * (dϕ₂_dn₃(n[3]) / 3 + (1 + ϕ₂(n[3]) / 3) / (1 - n[3])) / (1 - n[3]) +
                            (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) * (-dϕ₃_dn₃(n[3]) / 3 + 2(1 - ϕ₃(n[3]) / 3) / (1 - n[3])) / (24π * (1 - n[3])^2),
        )
        ∂ϕ_∂n⃗_funcs = @. Dict(
            1 => (n, n⃗) -> -(1 + ϕ₂(n[3]) / 3) * n⃗[2] / (1 - n[3]),
            2 => (n, n⃗) -> -(1 + ϕ₂(n[3]) / 3) * n⃗[1] / (1 - n[3]) -
                            (1 - ϕ₃(n[3]) / 3) * n[2] * n⃗[2] / (4π * (1 - n[3])^2),
        )
        new(geom, FMTWeights(geom; R), ϕ_func, ∂ϕ_∂n_funcs, ∂ϕ_∂n⃗_funcs)
    end
end

function Ω_func(functional::AbstractFunctional)::Function
    Fexc = Fexc_func(functional)
    integrate = functional.geom.integrate
    function (ρ::Array, Vext::Array, μ::Number, β::Number)
        Fexc(ρ) .+ integrate((ρ.*(log.(ρ).-1.0)+ρ.*(Vext.-μ))[isfinite.(Vext)]) ./ β
    end
end

function Fexc_func(functional::AbstractFMTFunctional)::Function
    weights = functional.weights
    integrate = functional.geom.integrate
    ϕ_func = functional.ϕ_func
    function (ρ::Array)
        n, n⃗ = weighted_densities!(weights, ρ)
        integrate(ϕ_func(n, n⃗))
    end
end

function c₁_func(functional::AbstractFMTFunctional)::Function
    weights = functional.weights
    conv = functional.geom.conv
    δn_δρ = weights.δn_δρ
    δn⃗_δρ = weights.δn⃗_δρ
    ∂ϕ_∂n_funcs = functional.∂ϕ_∂n_funcs
    ∂ϕ_∂n⃗_funcs = functional.∂ϕ_∂n⃗_funcs
    ∂ϕ_∂n = deepcopy(weights.n)
    ∂ϕ_∂n⃗ = deepcopy(weights.n⃗)
    function (ρ::Array)
        result = zero(ρ)
        n, n⃗ = weighted_densities!(weights, ρ)
        for a in keys(∂ϕ_∂n_funcs)
            ∂ϕ_∂n[a] .= mask!(∂ϕ_∂n_funcs[a](n, n⃗), functional.geom)
            result .+= conv(∂ϕ_∂n[a], δn_δρ[a])
        end
        for a in keys(∂ϕ_∂n⃗_funcs)
            ∂ϕ_∂n⃗[a] .= mask!(∂ϕ_∂n⃗_funcs[a](n, n⃗), functional.geom)
            result .+= conv(∂ϕ_∂n⃗[a], δn⃗_δρ[a])
        end
        -mask!(result, functional.geom)
    end
end
