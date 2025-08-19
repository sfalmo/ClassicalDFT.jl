"""
    AbstractGeometry{T<:Real}

Abstract base type of geometries
"""
abstract type AbstractGeometry{T<:Real} end

"""
    AbstractFunctional{T<:Real,Geom<:AbstractGeometry{T}}

Abstract base type of functionals
"""
abstract type AbstractFunctional{T<:Real,Geom<:AbstractGeometry{T}} end

"""
    AbstractSolver{T<:Real,Geom<:AbstractGeometry{T}}

Abstract base type of solve methods
"""
abstract type AbstractSolver{T<:Real,Geom<:AbstractGeometry{T}} end

"""
    AbstractCallback

Abstract base type of callbacks
"""
abstract type AbstractCallback end

struct CallbackArgs{F,A,T,I}
    functional::F
    ρ::A
    Vext::A
    T::T
    μ::Union{T,Missing}
    ρ̄::Union{T,Missing}
    ΔρEL::A
    ΔρELabsmax::T
    iteration::I
end
