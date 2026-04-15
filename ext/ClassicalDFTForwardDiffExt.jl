module ClassicalDFTForwardDiffExt

using ForwardDiff: Dual, partials
using StaticArrays
using ClassicalDFT: ClassicalDFT, FMTFunctional, Φ!

# Taken from ForwardDiff.jl/ext/ForwardDiffStaticArraysExt.jl
@generated function dualize(::Type{T}, x::StaticArray) where {T}
    N = length(x)
    dx = Expr(:tuple, [:(ForwardDiff.Dual{T}(x[$i], chunk, Val{$i}())) for i in 1:N]...)
    V = StaticArrays.similar_type(x, ForwardDiff.Dual{T,eltype(x),N})
    return quote
        chunk = ForwardDiff.Chunk{$N}()
        $(Expr(:meta, :inline))
        return $V($(dx))
    end
end

function ClassicalDFT.dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::FMTFunctional, ::Val{:ForwardDiff}, n::Dict{Int,<:AbstractArray{T}}, n⃗::Dict{Int,<:AbstractArray{<:SVector{D,T}}}) where {D,T}
    if !isempty(n)
        na_dual = zeros(Dual{Nothing,T,1}, size(n[0]))
        Φ_dual_scalar = zeros(Dual{Nothing,T,1}, size(n[0]))
        for a in keys(n)
            na_dual .= Dual.(n[a], 1.0)
            n_dual = Dict{Int,Union{valtype(n),typeof(na_dual)}}(k => k == a ? na_dual : v for (k, v) in n)
            Φ!(Φ_dual_scalar, functional, n_dual, n⃗)
            ∂Φ_∂n[a] .= partials.(Φ_dual_scalar, 1)
        end
    end
    if !isempty(n⃗)
        n⃗a_dual = zeros(SVector{D,Dual{Nothing,T,D}}, size(n⃗[1]))
        Φ_dual_vec = zeros(Dual{Nothing,T,D}, size(n⃗[1]))
        for a in keys(n⃗)
            n⃗a_dual .= dualize.(Nothing, n⃗[a])
            n⃗_dual = Dict{Int,Union{valtype(n⃗),typeof(n⃗a_dual)}}(k => k == a ? n⃗a_dual : v⃗ for (k, v⃗) in n⃗)
            Φ!(Φ_dual_vec, functional, n, n⃗_dual)
            map!(SVector{D,T} ∘ partials, ∂Φ_∂n⃗[a], Φ_dual_vec)
        end
    end
end

end # module ClassicalDFTForwardDiffExt
