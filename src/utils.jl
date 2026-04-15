MaybeIterable{ScalarType} = Union{<:ScalarType,<:AbstractVector{<:ScalarType},<:Tuple{Vararg{ScalarType}}}

dirac(x, dx) = abs(x) < eps(one(x)) ? 1.0 / dx : 0.0

function heaviside(x, x0=0.5)
    if abs(x) < eps(one(x))
        return x0
    end
    if x > 0.0
        return 1.0
    end
    0.0
end

function eps_to_zero!(a, epsval=eps(10*maximum(abs, a)))
    replace!(x -> abs(x) > epsval ? x : zero(x), a)
end

"""
    iterable_to_tuple(a; Nspecies, order, name)

Convert `a` to a `NTuple{Nspecies}`, which may be nested depending on the value of `order`.
`a` must have a sensible iterable structure.
"""
function iterable_to_tuple(a; Nspecies, order, name)
    if order == 0
        !(a isa Tuple) || throw(ArgumentError("iterable argument must not be nested, got $name = $a"))
        return a
    end
    if order == 1
        if a isa Tuple
            length(a) == Nspecies || throw(ArgumentError("length of iterable argument must match the number of species, got $name = $a but Nspecies = $Nspecies"))
            return a
        else
            return ntuple(_ -> a, Val(Nspecies))
        end
    end
    ntuple(Val(Nspecies)) do s
        ((iterable_to_tuple(a isa Tuple ? a[s] : a; Nspecies, order=order - 1, name))...,)
    end
end

iterable_to_tuple(a::Base.Generator; kwargs...) = iterable_to_tuple((a...,); kwargs...)
iterable_to_tuple(a::AbstractArray{T,1}; kwargs...) where {T} = iterable_to_tuple((a...,); kwargs...)
iterable_to_tuple(a::AbstractArray{T,D}; kwargs...) where {T,D} = iterable_to_tuple((eachslice(a; dims=ndims(a))...,); kwargs...)

function species_dependent_kwargs_to_tuples(Nspecies::Int, order::Int; kwargs...)
    (; (name => iterable_to_tuple(value; Nspecies, order, name) for (name, value) in pairs(kwargs))...)
end
