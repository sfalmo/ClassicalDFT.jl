"""
    Ω_func(functional::AbstractFunctional)

Return the grand potential ``\\Omega[\\rho]`` for a given `functional`.
"""
function Ω_func(functional::AbstractFunctional)
    Fexc = Fexc_func(functional)
    integrate = integrate_func(functional.geom)
    function Ω(ρ::Array, Vext::Array, μ::Number, β::Number=1)
        Fexc(ρ, β) .+ integrate((ρ .* (log.(ρ) .- 1.0) ./ β + ρ .* (Vext .- μ))[ρ.!=0])
    end
end

"""
    Fexc_func(functional::AbstractFunctional)

Return the excess free energy ``F_\\mathrm{exc}[\\rho]`` for a given `functional`.
"""
Fexc_func(functional::AbstractFunctional) = error("To be implemented by concrete functionals")

"""
    c₁_func(functional::AbstractFunctional)

Return the direct correlation function ``c_1(\\vec{r}; [\\rho])`` for a given `functional`.
"""
c₁_func(functional::AbstractFunctional) = error("To be implemented by concrete functionals")

"""
    CompositeFunctional(geom::AbstractGeometry, functionals...)

Construct a functional that is a sum of other `functionals` in the geometry `geom`.

A popular example is the hard-sphere + mean-field functional ``F_\\mathrm{exc}[\\rho] = F_\\mathrm{exc}^\\mathrm{HS}[\\rho] + F_\\mathrm{exc}^\\mathrm{MF}[\\rho]``.

The elements of `functionals` can be `Type{<:AbstractFunctional}`; in this case the respective functional is constructed with its default keyword arguments.
Custom keyword arguments can be passed by providing a `NamedTuple` that contains the `Type` of the functional as the first element and suitable keyword arguments in the remaining entries.

# Examples
```julia
# Pass only the type of the functional to use default keyword arguments
CompositeFunctional(geom, RosenfeldFMTFunctional, LennardJonesMeanFieldFunctional)

# Pass a NamedTuple to provide custom keyword arguments
CompositeFunctional(geom, RosenfeldFMTFunctional, (LennardJonesMeanFieldFunctional, rcut=3.0))
```
"""
struct CompositeFunctional <: AbstractFunctional
    geom::AbstractGeometry
    functionals::Vector{<:AbstractFunctional}
    function CompositeFunctional(geom::AbstractGeometry, functionals...)
        functionals = [typeof(f) <: NamedTuple ? f : (f,) for f in functionals]
        for f in functionals
            @assert f[1] <: AbstractFunctional
        end
        # Construct functionals, this might change geom as padding is applied
        [f(geom; kwargs...) for (f, kwargs...) in functionals]
        # Reconstruct the functionals with the padded geometry
        funcs = [f(geom; kwargs...) for (f, kwargs...) in functionals]
        new(geom, funcs)
    end
end

function Fexc_func(functional::CompositeFunctional)
    Fexcs = []
    for f in functional.functionals
        push!(Fexcs, Fexc_func(f))
    end
    function Fexc(ρ::Array, β::Number)
        result = 0
        for Fexc in Fexcs
            result += Fexc(ρ, β)
        end
        result
    end
end

function c₁_func(functional::CompositeFunctional)
    c₁s = []
    for f in functional.functionals
        push!(c₁s, c₁_func(f))
    end
    result = zero(coordinates(functional.geom))
    function c₁(ρ::Array, β::Number)
        result .= 0
        for c₁ in c₁s
            result .+= c₁(ρ, β)
        end
        result
    end
end

include("functionals/fmt.jl")
include("functionals/meanfield.jl")
