"""
    AbstractGeometry{T<:Real}

Abstract base type of geometries
"""
abstract type AbstractGeometry{T<:Real,D} end

"""
    AbstractFunctional{T<:Real,Geom<:AbstractGeometry,Nspecies}

Abstract base type of functionals
"""
abstract type AbstractFunctional{T<:Real,Geom<:AbstractGeometry{T},Nspecies} end

"""
    AbstractSolver{T<:Real}

Abstract base type of solve methods
"""
abstract type AbstractSolver{T<:Real} end

"""
    AbstractCallback

Abstract base type of callbacks
"""
abstract type AbstractCallback end
