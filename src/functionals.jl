"""
    Ω_func(functional::AbstractFunctional)

Return the grand potential ``\\Omega[\\rho]`` for a given `functional`.
"""
function Ω_func(functional::AbstractFunctional)
    Fexc = Fexc_func(functional)
    integrate = integrate_func(functional.geom)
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
    CompositeFunctional(functionals::AbstractFunctional...)

Construct a functional that is a sum of other functionals.
A popular example is the hard-sphere + mean-field functional ``F_\\mathrm{exc}[\\rho] = F_\\mathrm{exc}^\\mathrm{HS}[\\rho] + F_\\mathrm{exc}^\\mathrm{MF}[\\rho]``.
"""
struct CompositeFunctional <: AbstractFunctional
    geom::AbstractGeometry
    functionals::Tuple{<:AbstractFunctional}
    function CompositeFunctional(functionals::AbstractFunctional...)
        geom = functionals[1].geom
        for f in functionals
            @assert f.geom == geom "Constituents of CompositeFunctional must have same geometry"
        end
        new(geom, functionals)
    end
end

function Fexc_func(functional::CompositeFunctional)
    Fexcs = []
    for f in functional
        push!(Fexcs, Fexc_func(f))
    end
    function (ρ::Array, β::Number)
        result = 0
        for Fexc in Fexcs
            result += Fexc(ρ, β)
        end
        result
    end
end

function c₁_func(functional::CompositeFunctional)
    c₁s = []
    for f in functional
        push!(c₁s, c₁_func(f))
    end
    result = zero(coordinates(functional.geom))
    function (ρ::Array, β::Number)
        result .= 0
        for c₁ in c₁s
            result .+= c₁(ρ, β)
        end
        result
    end
end

include("functionals/fmt.jl")
include("functionals/meanfield.jl")
