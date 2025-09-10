module ClassicalDFTFixedPointAccelerationExt

using FixedPointAcceleration: fixed_point_new_input
using ClassicalDFT: ClassicalDFT, AbstractSolver, AbstractGeometry, coordinate_size

struct FixedPointAccelerationJLSolver{T<:Real,Geom<:AbstractGeometry{T},A<:AbstractArray{T},M<:AbstractMatrix{T},K} <: AbstractSolver{T,Geom}
    ρs::Vector{A}
    ρELs::Vector{A}
    inputs::M
    outputs::M
    Algorithm::Symbol
    kwargs::K
end

function ClassicalDFT.FixedPointAccelerationJLSolver(geom::Geom; Algorithm::Symbol=:Anderson, m::Int=10, default_kwargs=(Dampening=0.15, Dampening_With_Input=true), kwargs...) where {T<:Real,Geom<:AbstractGeometry{T}}
    coords = zeros(T, coordinate_size(geom)...)
    inputs = zeros(T, length(coords), m)
    outputs = copy(inputs)
    merged_kwargs = merge(default_kwargs, kwargs)
    FixedPointAccelerationJLSolver{T,Geom,typeof(coords),typeof(inputs),typeof(merged_kwargs)}(typeof(coords)[], typeof(coords)[], inputs, outputs, Algorithm, merged_kwargs)
end

function ClassicalDFT.step!(ρ::AbstractArray, solver::FixedPointAccelerationJLSolver, ρEL::AbstractArray, ΔρEL::AbstractArray)
    if length(solver.ρs) == size(solver.inputs)[end]
        popfirst!(solver.ρs)
        popfirst!(solver.ρELs)
    end
    push!(solver.ρs, copy(ρ))
    push!(solver.ρELs, copy(ρEL))
    mk = length(solver.ρs)
    inputs = @view(solver.inputs[:, 1:mk])
    outputs = @view(solver.outputs[:, 1:mk])
    for i in 1:mk
        inputs[:, i] .= vec(solver.ρs[i])
        outputs[:, i] .= vec(solver.ρELs[i])
    end
    ρ .= reshape(fixed_point_new_input(inputs, outputs, solver.Algorithm; solver.kwargs...), size(solver.ρs[1]))
end

end # module ClassicalDFTFixedPointAccelerationExt
