using LinearAlgebra

"""
    Ω_func(functional::AbstractFunctional)

Return the grand potential ``\\Omega[\\rho]`` for a given `functional`.
"""
function Ω_func(functional::AbstractFunctional)
    Fexc = Fexc_func(functional)
    integrate = functional.geom.integrate
    function (ρ::Array, Vext::Array, μ::Number, β::Number)
        Fexc(ρ, β) .+ integrate((ρ.*(log.(ρ).-1.0)+ρ.*(Vext.-μ))[ρ.!=0]) ./ β
    end
end

"""
    Fexc_func(functional::AbstractFunctional)

Return the excess free energy ``F_\\mathrm{exc}[\\rho]`` for a given `functional`.
"""
Fexc_func(functional::AbstractFunctional) = error("To be implemented by concrete functionals")

"""
    c₁_func(functional::AbstractFunctional)

Return the direct correlation function ``c_1[\\rho]`` for a given `functional`.
"""
c₁_func(functional::AbstractFunctional) = error("To be implemented by concrete functionals")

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

function Fexc_func(functional::AbstractFMTFunctional)
    weights = functional.weights
    integrate = functional.geom.integrate
    ϕ_func = functional.ϕ_func
    function (ρ::Array, β::Number)
        n, n⃗ = weighted_densities!(weights, ρ)
        integrate(ϕ_func(n, n⃗))
    end
end

function c₁_func(functional::AbstractFMTFunctional)
    weights = functional.weights
    conv = functional.geom.conv
    δn_δρ = weights.δn_δρ
    δn⃗_δρ = weights.δn⃗_δρ
    ∂ϕ_∂n_funcs = functional.∂ϕ_∂n_funcs
    ∂ϕ_∂n⃗_funcs = functional.∂ϕ_∂n⃗_funcs
    ∂ϕ_∂n = deepcopy(weights.n)
    ∂ϕ_∂n⃗ = deepcopy(weights.n⃗)
    invalidtozero = x -> all(isfinite, x) ? x : zero(x)
    epssafe = eps(100.0)
    result = zero(functional.geom)
    function (ρ::Array, β::Number)
        result .= 0
        weighted_densities!(weights, ρ)
        n = weights.n
        n⃗ = weights.n⃗
        clamp!(n[3], epssafe, 1 - epssafe) # avoid invalid values in log or in fraction
        for a in keys(∂ϕ_∂n_funcs)
            ∂ϕ_∂n[a] .= replace!(invalidtozero, ∂ϕ_∂n_funcs[a](n, n⃗))
            result .+= conv(∂ϕ_∂n[a], δn_δρ[a])
        end
        for a in keys(∂ϕ_∂n⃗_funcs)
            ∂ϕ_∂n⃗[a] .= replace!(invalidtozero, ∂ϕ_∂n⃗_funcs[a](n, n⃗))
            result .+= conv(∂ϕ_∂n⃗[a], δn⃗_δρ[a])
        end
        -result
    end
end

"""
    LennardJonesMeanFieldFunctional(geom::AbstractGeometry; rcut::Number=2.5)

Construct the Lennard-Jones mean field functional in the geometry `geom` with a pair potential cutoff distance of `rcut`.
"""
struct LennardJonesMeanFieldFunctional <: AbstractMeanFieldFunctional
    geom::AbstractGeometry
    ϕ::Array
    function LennardJonesMeanFieldFunctional(geom::PlanarGeometry; rcut::Number=2.5)
        rmin = 2^(1 / 6)
        function ϕ_func(z)
            if z <= rmin
                return π * (z^2 - rmin^2 + 0.8 * (rmin^-10 - rcut^-10) - 2 * (rmin^-4 - rcut^-4))
            end
            if z <= rcut
                return π * (0.8 * (z^-10 - rcut^-10) - 2 * (z^-4 - rcut^-4))
            end
            0
        end
        zs = geom.zs - geom.zs[0]
        ϕ = ϕ_func.(zs)
        ϕ[2:end] += reverse(ϕ)[1:end-1]
        new(geom, ϕ)
    end
end

function Fexc_func(functional::AbstractMeanFieldFunctional)
    integrate = functional.geom.integrate
    conv = functional.geom.conv
    ϕ = functional.ϕ
    function (ρ::Array, β::Number)
        0.5 * integrate(ρ .* conv(ρ, ϕ))
    end
end

function c₁_func(functional::AbstractMeanFieldFunctional)
    conv = functional.geom.conv
    ϕ = functional.ϕ
    function (ρ::Array, β::Number)
        -β * conv(ρ, ϕ)
    end
end
