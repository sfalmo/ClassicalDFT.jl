abstract type AbstractGeometry end

abstract type AbstractCallback end

abstract type AbstractSolver end

abstract type AbstractFunctional end
abstract type AbstractFMTFunctional <: AbstractFunctional end

struct CallbackArgs
    functional::AbstractFunctional
    ρ::AbstractArray
    Vext::AbstractArray
    μ::Number
    residue::Number
    iteration::Integer
end


