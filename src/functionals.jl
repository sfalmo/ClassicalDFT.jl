"""
    floattype(::Type{<:AbstractFunctional})
    floattype(functional::AbstractFunctional)

Return the type used for floating-point data and calculations.
"""
floattype(::Type{<:AbstractFunctional{T}}) where {T} = T
floattype(functional::AbstractFunctional) = floattype(typeof(functional))

"""
    geometry(functional::AbstractFunctional)

Return the underlying geometry for which the functional was constructed.
"""
geometry(functional::AbstractFunctional) = functional.geom

"""
    Ω_func(functional::AbstractFunctional)

Return a function to evaluate the grand potential ``\\Omega`` for a given `functional`.

The returned function has the following signature:

    Ω(ρ::AbstractArray, Vext::AbstractArray, μ::Real, T::Real=1.0)::Real
"""
function Ω_func(functional::AbstractFunctional)
    Fexc = Fexc_func(functional)
    integrate = integrate_func(geometry(functional))
    idplusext = zeros(coordinate_size(geometry(functional)))
    function Ω(ρ::AbstractArray, Vext::AbstractArray, μ::Real, T::Real=1.0)
        idplusext .= T .* ρ .* (log.(ρ) .- 1.0) .+ ρ .* (Vext .- μ)
        replace!(idplusext, NaN => 0.0)
        Fexc(ρ, T) + integrate(idplusext)
    end
end

"""
    Fexc_func(functional::AbstractFunctional)

Return a function to evaluate the excess free energy ``F_\\mathrm{exc}([\\rho], T)`` for a given `functional`.

The returned function has the following signature:

    Fexc(ρ::AbstractArray, T::Real=1.0)::Real
"""
Fexc_func(functional::AbstractFunctional)

"""
    c1!_func(functional::AbstractFunctional)

Return a function to evaluate the one-body direct correlation functional ``c_1(\\vec{r}; [\\rho], T)`` for a given `functional`.

The returned function has the following signature:

    c1!(result::AbstractArray, ρ::AbstractArray, T::Real=1.0)
"""
c1!_func(functional::AbstractFunctional)

"""
    c1_func(functional::AbstractFunctional)

Return a function to evaluate the one-body direct correlation functional ``c_1(\\vec{r}; [\\rho], T)`` for a given `functional`.

The returned function has the following signature:

    c1(ρ::AbstractArray, T::Real=1.0)::AbstractArray
"""
function c1_func(functional::AbstractFunctional)
    c1! = c1!_func(functional)
    function c1(ρ::AbstractArray, T::Real=1.0)
        result = zeros(coordinate_size(geometry(functional)))
        c1!(result, ρ, T)
        result
    end
end

"""
    CompositeFunctional(geom::AbstractGeometry, functionals...)

Construct a functional that is a sum of other `functionals` in the geometry `geom`.

A popular example is the FMT + mean-field functional ``F_\\mathrm{exc} = F_\\mathrm{exc}^\\mathrm{FMT} + F_\\mathrm{exc}^\\mathrm{MF}``.

The elements of `functionals` can be constructors of `<:AbstractFunctional`s.
To override the default keyword arguments, a `NamedTuple` can be provided which contains the constructor of the functional as the first element and suitable keyword arguments in the remaining entries.

# Examples
```julia
# Pass only the type of the functional to use default keyword arguments
CompositeFunctional(geom, RosenfeldFunctional, LennardJonesMeanFieldFunctional)

# Pass a NamedTuple to provide custom keyword arguments
CompositeFunctional(geom, RosenfeldFunctional, (LennardJonesMeanFieldFunctional, rcut=3.0))
```
"""
struct CompositeFunctional{T<:Real,Geom<:AbstractGeometry{T}} <: AbstractFunctional{T,Geom}
    geom::Geom
    σ::T
    functionals::Vector{<:AbstractFunctional{T,Geom}}
    function CompositeFunctional(geom::AbstractGeometry, functionals...)
        functionals = [typeof(f) <: NamedTuple ? f : (f,) for f in functionals]
        # Construct functionals, this might change geom as padding is applied
        [f(geom; kwargs...) for (f, kwargs...) in functionals]
        # Reconstruct the functionals with the padded geometry
        funcs = [f(geom; kwargs...) for (f, kwargs...) in functionals]
        σs = [f.σ for f in funcs]
        all(σ -> σ ≈ σs[1], σs) || throw(ArgumentError("particle sizes σ should be equal"))
        new{floattype(geom),typeof(geom)}(geom, σs[1], funcs)
    end
end

function Fexc_func(functional::CompositeFunctional)
    Fexcs = []
    for f in functional.functionals
        push!(Fexcs, Fexc_func(f))
    end
    function Fexc(ρ::AbstractArray, T::Real)
        result = 0
        for Fexc in Fexcs
            result += Fexc(ρ, T)
        end
        result
    end
end

function c1!_func(functional::CompositeFunctional)
    c1!s = []
    for f in functional.functionals
        push!(c1!s, c1!_func(f))
    end
    c1_result = zeros(coordinate_size(geometry(functional)))
    function c1!(result::AbstractArray, ρ::AbstractArray, T::Real)
        result .= 0
        for c1! in c1!s
            c1!(c1_result, ρ, T)
            result .+= c1_result
        end
        result
    end
end
