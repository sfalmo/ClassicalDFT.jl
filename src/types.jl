"""
Abstract base class of geometries
"""
abstract type AbstractGeometry{T<:Real} end

"""
Abstract base class of functionals
"""
abstract type AbstractFunctional{T<:Real,Geom<:AbstractGeometry{T}} end

"""
Abstract base class of solve methods
"""
abstract type AbstractSolver{T<:Real,Geom<:AbstractGeometry{T}} end

"""
Abstract base class of callbacks
"""
abstract type AbstractCallback end

struct CallbackArgs
    functional::AbstractFunctional
    ρ::AbstractArray
    Vext::AbstractArray
    T::Real
    μ::Union{<:Real,Missing}
    ρ̄::Union{<:Real,Missing}
    ΔρEL::AbstractArray
    ΔρELabsmax::Real
    iteration::Integer
end
