MaybeIterable{ScalarType} = Union{<:ScalarType,<:AbstractVector{<:ScalarType},<:Tuple{Vararg{<:ScalarType}}}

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

function iterable_to_tuple(a; Nspecies, order)
    if order == 0
        !(a isa Tuple) || throw(ArgumentError("iterable argument must not be nested"))
        return a
    end
    if order == 1
        if a isa Tuple
            length(a) == Nspecies || throw(ArgumentError("length of iterable argument must match the number of species: $Nspecies"))
            return a
        else
            return ntuple(_ -> a, Nspecies)
        end
    end
    ntuple(Nspecies) do s
        ((iterable_to_tuple(a isa Tuple ? a[s] : a; Nspecies, order=order - 1))...,)
    end
end

iterable_to_tuple(a::Base.Generator; Nspecies, order) = iterable_to_tuple((a...,); Nspecies, order)
iterable_to_tuple(a::AbstractArray{T,1}; Nspecies, order) where {T} = iterable_to_tuple((a...,); Nspecies, order)
iterable_to_tuple(a::AbstractArray{T,D}; Nspecies, order) where {T,D} = iterable_to_tuple((eachslice(a; dims=ndims(a))...,); Nspecies, order)

function species_dependent_kwargs_to_tuples(Nspecies::Int, order::Int; kwargs...)
    (; (name => iterable_to_tuple(value; Nspecies, order) for (name, value) in pairs(kwargs))...)
end
