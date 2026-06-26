"""
    floattype(::Type{<:AbstractFunctional})
    floattype(functional::AbstractFunctional)

Return the type used for floating-point data and calculations.
"""
floattype(::Type{<:AbstractFunctional{T}}) where {T} = T
floattype(functional::AbstractFunctional) = floattype(typeof(functional))

"""
    nspecies(::Type{<:AbstractFunctional})
    nspecies(functional::AbstractFunctional)

Return the number of species that the functional handles.
"""
nspecies(::Type{<:AbstractFunctional{<:Real,<:AbstractGeometry,Nspecies}}) where {Nspecies} = Nspecies
nspecies(functional::AbstractFunctional) = nspecies(typeof(functional))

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
    Ω_func(functional::AbstractFunctional)

Return a function to evaluate the grand potential
```math
\\Omega = F_\\mathrm{id}([\\{\\rho_i\\}], T) + F_\\mathrm{exc}([\\{\\rho_i\\}], T) + \\sum_i \\int \\mathrm{d} \\vec{r} \\rho_i(\\vec{r}) (V_{\\mathrm{ext},i}(\\vec{r}) - \\mu_i)
```
where ``F_\\mathrm{id}([\\{\\rho_i\\}], T) = k_B T \\sum_i \\int \\mathrm{d} \\vec{r} \\rho_i(\\vec{r}) (\\log \\rho_i(\\vec{r}) - 1)`` and ``F_\\mathrm{exc}([\\{\\rho_i\\}], T)`` is evaluated according to the given `functional` (see also [`Fexc_func`](@ref)).

The returned function defines the method

    Ω(ρ::NTuple{Nspecies,<:AbstractArray}, Vext::NTuple{Nspecies,<:AbstractArray}, μ::NTuple{Nspecies,<:Real}, T::Real=1.0)::Real

where `Nspecies` is the number of species.
For the case of a single species, the following method is additionally defined:

    Ω(ρ::AbstractArray, Vext::AbstractArray, μ::Real, T::Real=1.0)::Real
"""
function Ω_func(functional::AbstractFunctional, ::Val{Nspecies}) where {Nspecies}
    Fexc = Fexc_func(functional, Val(Nspecies))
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

Ω_func(functional::AbstractFunctional) = Ω_func(functional, Val(nspecies(functional)))

# Single species wrapper
function Ω_func(functional::AbstractFunctional{<:Real,<:AbstractGeometry,1})
    Ω_tuple = Ω_func(functional, Val(1))
    Ω(ρ::NTuple{1,<:AbstractArray}, Vext::NTuple{1,<:AbstractArray}, μ::NTuple{1,<:Real}, T::Real=1.0) = Ω_tuple(ρ, Vext, μ, T)
    Ω(ρ::AbstractArray, Vext::AbstractArray, μ::Real, T::Real=1.0) = Ω_tuple((ρ,), (Vext,), (μ,), T)
end

"""
    Fexc_func(functional::AbstractFunctional)

Return a function to evaluate the excess free energy ``F_\\mathrm{exc}([\\{\\rho_i\\}], T)`` for a given `functional`.

The returned function defines the method

    Fexc(ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)::Real

where `Nspecies` is the number of species.
For the case of a single species, the following method is additionally defined:

    Fexc(ρ::AbstractArray, T::Real=1.0)::Real
"""
Fexc_func(functional::AbstractFunctional) = Fexc_func(functional, Val(nspecies(functional)))

# Single species wrapper
function Fexc_func(functional::AbstractFunctional{<:Real,<:AbstractGeometry,1})
    Fexc_tuple = Fexc_func(functional, Val(1))
    Fexc(ρ::NTuple{1,<:AbstractArray}, T::Real=1.0) = Fexc_tuple(ρ, T)
    Fexc(ρ::AbstractArray, T::Real=1.0) = Fexc_tuple((ρ,), T)
end

"""
    c1!_func(functional::AbstractFunctional)

Return a function to evaluate the species-resolved one-body direct correlation functional ``c_{1,i}(\\vec{r}; [\\{\\rho_i\\}], T)`` according to the given `functional`.

The returned function defines the method

    c1!(result::NTuple{Nspecies,<:AbstractArray}, ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)

where `Nspecies` is the number of species.
For the case of a single species, the following method is additionally defined:

    c1!(result::AbstractArray, ρ::AbstractArray, T::Real=1.0)
"""
c1!_func(functional::AbstractFunctional) = c1!_func(functional, Val(nspecies(functional)))

# Single species wrapper
function c1!_func(functional::AbstractFunctional{<:Real,<:AbstractGeometry,1})
    c1!_tuple = c1!_func(functional, Val(1))
    c1!(result::NTuple{1,<:AbstractArray}, ρ::NTuple{1,<:AbstractArray}, T::Real=1.0) = c1!_tuple(result, ρ, T)
    c1!(result::AbstractArray, ρ::AbstractArray, T::Real=1.0) = c1!_tuple((result,), (ρ,), T)
end

"""
    c1_func(args...)

Return a function to evaluate the species-resolved one-body direct correlation functional ``c_{1,i}(\\vec{r}; [\\{\\rho_i\\}], T)``.
Contrary to [`c1!_func`](@ref), the result is returned instead of mutated in-place.
However, note that [`c1!_func`](@ref) is still used under the hood and that it receives all arguments of this function.

The returned function defines the method

    c1(ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)::NTuple{Nspecies,<:AbstractArray}

where `Nspecies` is the number of species.
For the case of a single species, the following method is additionally defined:

    c1(ρ::AbstractArray, T::Real=1.0)::AbstractArray
"""
function c1_func(args...)
    c1! = c1!_func(args...)
    function c1(ρ, T::Real=1.0)
        result = zero.(ρ)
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
    geom::Geom
    σ::NTuple{Nspecies,T}
    function NullFunctional(geom::Geom; Nspecies=1) where {T<:Real,Geom<:AbstractGeometry{T}}
        σ = ntuple(_ -> 1, Nspecies)
        new{T,Geom,Nspecies}(geom, σ)
    end
end

function Fexc_func(functional::NullFunctional, ::Val{Nspecies}) where {Nspecies}
    function Fexc(ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)
        0.0
    end
end

function c1!_func(functional::NullFunctional, ::Val{Nspecies}) where {Nspecies}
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

The provided `functionals` should be constructors of `<:AbstractFunctional`s.
To override the default keyword arguments, a `NamedTuple` can alternatively be given, which contains the constructor of the functional as the first element and suitable keyword arguments in the remaining entries.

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

function Fexc_func(functional::CompositeFunctional, ::Val{Nspecies}) where {Nspecies}
    Fexcs = ((Fexc_func(f) for f in functional.functionals)...,)
    function Fexc(ρ::NTuple{Nspecies,<:AbstractArray}, T::Real)
        result = 0.0
        for Fexc in Fexcs
            result += Fexc(ρ, T)
        end
        result
    end
end

function c1!_func(functional::CompositeFunctional, ::Val{Nspecies}) where {Nspecies}
    c1!s = ((c1!_func(f) for f in functional.functionals)...,)
    c1_result = ntuple(_ -> zeros(coordinate_size(geometry(functional))), Val(Nspecies))
    function c1!(result::NTuple{Nspecies,<:AbstractArray}, ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)
        for s in 1:Nspecies
            fill!(result[s], zero(eltype(result[s])))
        end
        for c1! in c1!s
            c1!(c1_result, ρ, T)
            for s in 1:Nspecies
                result[s] .+= c1_result[s]
            end
        end
    end
end
