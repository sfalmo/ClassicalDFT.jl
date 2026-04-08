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
    lengthscales(functional::AbstractFunctional)

Return the length scales (usually the particle sizes) for the given functional.
"""
lengthscales(functional::AbstractFunctional) = functional.σ

"""
    Ω_func(functional::AbstractFunctional{<:Real,<:AbstractGeometry,Nspecies}) where {Nspecies}

Return a function to evaluate the grand potential ``\\Omega`` for a given `functional`.

The returned function has the following signature:

    Ω(ρ::NTuple{Nspecies,<:AbstractArray}, Vext::NTuple{Nspecies,<:AbstractArray}, μ::NTuple{Nspecies,<:Real}, T::Real=1.0)::Real
"""
function Ω_func(functional::AbstractFunctional{<:Real,<:AbstractGeometry,Nspecies}) where {Nspecies}
    Fexc = Fexc_func(functional)
    integrate = integrate_func(geometry(functional))
    idplusext = zeros(coordinate_size(geometry(functional)))
    function Ω(ρ::NTuple{Nspecies,<:AbstractArray}, Vext::NTuple{Nspecies,<:AbstractArray}, μ::NTuple{Nspecies,<:Real}, T::Real=1.0)
        result = Fexc(ρ, T)
        for s in 1:Nspecies
            idplusext .= T .* ρ[s] .* (log.(ρ[s]) .- 1.0) .+ ρ[s] .* (Vext[s] .- μ[s])
            replace!(idplusext, NaN => 0.0)
            result += integrate(idplusext)
        end
        result
    end
end

"""
    Fexc_func(functional::AbstractFunctional{<:Real,<:AbstractGeometry,Nspecies}) where {Nspecies}

Return a function to evaluate the excess free energy ``F_\\mathrm{exc}([\\rho], T)`` for a given `functional`.

The returned function has the following signature:

    Fexc(ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)::Real
"""
Fexc_func(functional::AbstractFunctional)

"""
    c1!_func(functional::AbstractFunctional{<:Real,<:AbstractGeometry,Nspecies}) where {Nspecies}

Return a function to evaluate the one-body direct correlation functional ``c_1(\\vec{r}; [\\rho], T)`` for a given `functional`.

The returned function has the following signature:

    c1!(result::NTuple{Nspecies,<:AbstractArray}, ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)
"""
c1!_func(functional::AbstractFunctional)

"""
    c1_func(functional::AbstractFunctional{<:Real,<:AbstractGeometry,Nspecies}) where {Nspecies}

Return a function to evaluate the one-body direct correlation functional ``c_1(\\vec{r}; [\\rho], T)`` for a given `functional`.

The returned function has the following signature:

    c1(ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)::NTuple{Nspecies,<:AbstractArray}
"""
function c1_func(functional::AbstractFunctional{<:Real,<:AbstractGeometry,Nspecies}) where {Nspecies}
    c1! = c1!_func(functional)
    function c1(ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)
        result = (zeros(coordinate_size(geometry(functional))) for _ in 1:Nspecies)
        c1!(result, ρ, T)
        result
    end
end

"""
    NullFunctional(geom::AbstractGeometry)

Construct a dummy functional which is identically zero.
Using this functional corresponds to the system being an ideal gas (this may be useful for testing purposes).
"""
struct NullFunctional{T<:Real,Geom<:AbstractGeometry{T},Nspecies} <: AbstractFunctional{T,Geom,Nspecies}
    σ::NTuple{Nspecies,T}
    function NullFunctional(geom::Geom; Nspecies=1) where {T<:Real,Geom<:AbstractGeometry{T}}
        σ = (1 for _ in 1:Nspecies)
        new{T,Geom,Nspecies}(σ)
    end
end

function Fexc_func(functional::NullFunctional{<:Real,<:AbstractGeometry,Nspecies}) where {Nspecies}
    function Fexc(ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)
        0.0
    end
end

function c1!_func(functional::NullFunctional{<:Real,<:AbstractGeometry,Nspecies}) where {Nspecies}
    function c1!(result::NTuple{Nspecies,<:AbstractArray}, ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)
        for s in 1:Nspecies
            result[s] .= 0.0
        end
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
struct CompositeFunctional{T<:Real,Geom<:AbstractGeometry{T},Nspecies,Fs} <: AbstractFunctional{T,Geom,Nspecies}
    geom::Geom
    σ::NTuple{Nspecies,T}
    functionals::Fs
    function CompositeFunctional(geom::Geom, functionals...) where {T<:Real,Geom<:AbstractGeometry{T}}
        functionals = [f isa NamedTuple ? f : (f,) for f in functionals]
        # Construct functionals, this might change geom as padding is applied
        [f(geom; kwargs...) for (f, kwargs...) in functionals]
        # Reconstruct the functionals with the padded geometry
        funcs = ((f(geom; kwargs...) for (f, kwargs...) in functionals)...,)
        Nspecies = length(lengthscales(funcs[1]))
        for s in 1:Nspecies
            for f in funcs
                f.σ[s] == funcs[1].σ[s] || throw(ArgumentError("particle sizes σ should be equal"))
            end
        end
        new{floattype(geom),typeof(geom),Nspecies,typeof(funcs)}(geom, funcs[1].σ, funcs)
    end
end

function Fexc_func(functional::CompositeFunctional{<:Real,<:AbstractGeometry,Nspecies}) where {Nspecies}
    Fexcs = ((Fexc_func(f) for f in functional.functionals)...,)
    function Fexc(ρ::NTuple{Nspecies,<:AbstractArray}, T::Real)
        result = 0.0
        for Fexc in Fexcs
            result += Fexc(ρ, T)
        end
        result
    end
end

function c1!_func(functional::CompositeFunctional{<:Real,<:AbstractGeometry,Nspecies}) where {Nspecies}
    c1!s = ((c1!_func(f) for f in functional.functionals)...,)
    c1_result = ntuple(_ -> zeros(coordinate_size(geometry(functional))), Nspecies)
    function c1!(result::NTuple{Nspecies,<:AbstractArray}, ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)
        for s in 1:Nspecies
            result[s] .= 0.0
        end
        for c1! in c1!s
            c1!(c1_result, ρ, T)
            for s in 1:Nspecies
                result[s] .+= c1_result[s]
            end
        end
    end
end
