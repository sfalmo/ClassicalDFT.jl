"""
Abstract base class of geometries
"""
abstract type AbstractGeometry end

"""
Abstract base class of functionals
"""
abstract type AbstractFunctional end

"""
Abstract base class of callbacks
"""
abstract type AbstractCallback end

struct CallbackArgs
    functional::AbstractFunctional
    ρ::Array
    Vext::Array
    μ::Number
    β::Number
    Δρ::Number
    iteration::Integer
end

"""
Abstract base class of solve methods
"""
abstract type AbstractSolver end

