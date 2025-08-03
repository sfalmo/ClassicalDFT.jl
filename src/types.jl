"""
Abstract base class of geometries
"""
abstract type AbstractGeometry{T<:Real} end

"""
Abstract base class of functionals
"""
abstract type AbstractFunctional{Geom<:AbstractGeometry} end

"""
Abstract base class of callbacks
"""
abstract type AbstractCallback end

struct CallbackArgs
    functional::AbstractFunctional
    ρ::AbstractArray
    Vext::AbstractArray
    T::Real
    μ::Union{Number,Nothing}
    ρb::Union{Number,Nothing}
    Δρ::AbstractArray
    Δρabsmax::Real
    iteration::Integer
end

"""
Abstract base class of solve methods
"""
abstract type AbstractSolver end

