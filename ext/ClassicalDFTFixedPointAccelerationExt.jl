module ClassicalDFTFixedPointAccelerationExt

using FixedPointAcceleration: fixed_point_new_input
using ClassicalDFT: ClassicalDFT, AbstractSolver, AbstractGeometry, AbstractFunctional, coordinate_size, geometry

struct FixedPointAccelerationJLSolver{T<:Real,Nspecies,A<:AbstractArray{T},M<:AbstractMatrix{T},K} <: AbstractSolver{T}
    ρs::Vector{NTuple{Nspecies,A}}
    ρELs::Vector{NTuple{Nspecies,A}}
    inputs::M
    outputs::M
    Algorithm::Symbol
    kwargs::K
end

function ClassicalDFT.FixedPointAccelerationJLSolver(functional::AbstractFunctional{T,Geom,Nspecies}; Algorithm::Symbol=:Anderson, m::Int=10, default_kwargs=(Dampening=0.15, Dampening_With_Input=true), kwargs...) where {T<:Real,Geom<:AbstractGeometry{T},Nspecies}
    coords = zeros(T, coordinate_size(geometry(functional))...)
    inputs = zeros(T, length(coords), m)
    outputs = copy(inputs)
    merged_kwargs = merge(default_kwargs, kwargs)
    FixedPointAccelerationJLSolver{T,Nspecies,typeof(coords),typeof(inputs),typeof(merged_kwargs)}(typeof(coords)[], typeof(coords)[], inputs, outputs, Algorithm, merged_kwargs)
end

function ClassicalDFT.step!(ρ::NTuple{Nspecies,A}, solver::FixedPointAccelerationJLSolver, ρEL::NTuple{Nspecies,A}, ΔρEL::NTuple{Nspecies,A}) where {Nspecies,A<:AbstractArray}
    if length(solver.ρs) == size(solver.inputs)[end]
        popfirst!(solver.ρs)
        popfirst!(solver.ρELs)
    end
    push!(solver.ρs, deepcopy(ρ))
    push!(solver.ρELs, deepcopy(ρEL))
    mk = length(solver.ρs)
    inputs = @view(solver.inputs[:, 1:mk])
    outputs = @view(solver.outputs[:, 1:mk])
    for s in 1:Nspecies
        for i in 1:mk
            inputs[:, i] .= vec(solver.ρs[i][s])
            outputs[:, i] .= vec(solver.ρELs[i][s])
        end
        ρ[s] .= reshape(fixed_point_new_input(inputs, outputs, solver.Algorithm; solver.kwargs...), size(solver.ρs[1][s]))
    end
end

end # module ClassicalDFTFixedPointAccelerationExt
