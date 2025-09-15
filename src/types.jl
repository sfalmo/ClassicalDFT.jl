"""
    AbstractGeometry{T<:Real}

Abstract base type of geometries
"""
abstract type AbstractGeometry{T<:Real,D} end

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
