"""
Many useful identities and numerical tricks for Fourier transformations and convolutions in various coordinate systems can be found in:
R. Stierle et al., [Fluid Ph. Equilib. **504**, 112306](https://doi.org/10.1016/j.fluid.2019.112306) (2020)

The implementation strategy is as follows:
For the various geometries, we need methods to evaluate the convolution of discretized functions `fs` and `gs` given on the numerical grid of the respective geometry.
These functions may be scalar or vectorial, i.e. the arrays may have element type `<:AbstractFloat` or `<:SVector`.
To cover all cases, the convolution function `conv!` must hence be specialized for the geometry type and for the different combinations of scalar or vectorial `fs` and `gs`.
The signature should thereby follow `conv!(result::AbstractArray, ::Type{<:AbstractGeometry}, fs::AbstractArray, gs::AbstractArray, args...; kwargs...)`.
"""

# Some fallbacks

"""
    conv(::Type{<:AbstractGeometry}, fs::AbstractArray, gs::AbstractArray, args...; kwargs...)

Non-mutating convolution function.
Allocates an appropriate output array which is populated via [`conv!`](@ref).
"""
function conv(Geom::Type, fs::AbstractArray{<:AbstractFloat}, gs::AbstractArray{<:AbstractFloat}, args...; kwargs...)
    result = similar(fs)
    conv!(result, Geom, fs, gs, args...; kwargs...)
    result
end

function conv(Geom::Type, fs::AbstractArray{<:AbstractFloat}, g⃗s::AbstractArray{<:SVector}, args...; kwargs...)
    result = similar(g⃗s)
    conv!(result, Geom, fs, g⃗s, args...; kwargs...)
    result
end

conv(Geom::Type, f⃗s::AbstractArray{<:SVector}, gs::AbstractArray{<:AbstractFloat}, args...; kwargs...) = conv(Geom, gs, f⃗s, args...; kwargs...)

function conv(Geom::Type, f⃗s::AbstractArray{Vec}, g⃗s::AbstractArray{Vec}, args...; kwargs...) where {D,T<:AbstractFloat,Vec<:SVector{D,T}}
    result = similar(f⃗s, T)
    conv!(result, Geom, f⃗s, g⃗s, args...; kwargs...)
    result
end

conv!(result, geom::Geom, fs, gs, args...; kwargs...) where {Geom<:AbstractGeometry} = conv!(result, Geom, fs, gs, args...; kwargs...)
conv(geom::Geom, fs, gs, args...; kwargs...) where {Geom<:AbstractGeometry} = conv(Geom, fs, gs, args...; kwargs...)

fft(geom::Geom, fs, args...; kwargs...) where {Geom<:AbstractGeometry} = fft(Geom, fs, args...; kwargs...)
ifft(geom::Geom, f̃s, args...; kwargs...) where {Geom<:AbstractGeometry} = ifft(Geom, f̃s, args...; kwargs...)

"""
    conv_1d_direct!(result::AbstractVector{<:AbstractFloat}, fs::AbstractVector{<:AbstractFloat}, gs::AbstractVector{<:AbstractFloat}, dx::Real=1)

Evaluate a one-dimensional convolution via explicit integration in real space.

`fs` and `gs` are assumed to be given on a grid of discretization `dx` and to be periodic, so suitable padding has to be applied before calling this function.
"""
function conv_1d_direct!(result::AbstractVector{<:AbstractFloat}, fs::AbstractVector{<:AbstractFloat}, gs::AbstractVector{<:AbstractFloat}, dx=1)
    result .= 0
    l = length(fs)
    for i in eachindex(fs), j in eachindex(gs)
        result[mod1(i + j - 1, l)] += fs[i] * gs[j] * dx
    end
end

"""
    Convplan(fs::AbstractArray, dims=1:ndims(fs))

Plan a convolution along dimensions `dims` for functions matching the shape and type of `fs`.
The returned struct contains FFT plans and preallocated buffers required for evaluating the convolution in Fourier space.

See also [`conv!`](@ref), [`conv_1d_fft!`](@ref).
"""
struct Convplan{D,T<:AbstractFloat,Plan1<:FFTW.Plan,Plan2<:FFTW.Plan,ArrayComplex<:AbstractArray{<:Complex{T},D}}
    rfft_plan::Plan1
    irfft_plan::Plan2
    f̃s::ArrayComplex
    g̃s::ArrayComplex
end

function Convplan(fs::AbstractArray{<:AbstractFloat}, dims=1:ndims(fs); plan_fft_flags=FFTW.ESTIMATE)
    rfft_plan = plan_rfft(fs, dims; flags=plan_fft_flags)
    f̃s = similar(fs, complex(eltype(fs)), AbstractFFTs.rfft_output_size(fs, dims))
    irfft_plan = plan_irfft(f̃s, size(fs, dims[1]), dims; flags=plan_fft_flags)
    g̃s = similar(f̃s)
    Convplan(rfft_plan, irfft_plan, f̃s, g̃s)
end

Convplan(f⃗s::AbstractArray{<:SVector{D,T},D}; kwargs...) where {D,T<:AbstractFloat} = Convplan(reinterpret(reshape, T, f⃗s), 2:D+1; kwargs...)

"""
    conv_1d_fft!(result::AbstractVector{<:AbstractFloat}, fs::AbstractVector{<:AbstractFloat}, gs::AbstractVector{<:AbstractFloat}, dx::Real=1; convplan=Convplan(fs))

Evaluate a one-dimensional convolution via the convolution theorem in Fourier space.

`fs` and `gs` are assumed to be given on a grid of discretization `dx` and to be periodic, so suitable padding has to be applied before calling this function.
For performance, a `convplan` can be provided.

See also [`Convplan`](@ref).
"""
function conv_1d_fft!(result::AbstractVector{<:AbstractFloat}, fs::AbstractVector{<:AbstractFloat}, gs::AbstractVector{<:AbstractFloat}, dx=1; convplan=Convplan(fs))
    # Use mutating functions throughout to avoid allocations
    mul!(convplan.f̃s, convplan.rfft_plan, fs)
    mul!(convplan.g̃s, convplan.rfft_plan, gs)
    convplan.f̃s .*= convplan.g̃s
    mul!(result, convplan.irfft_plan, convplan.f̃s)
    result .*= dx
    # Setting values close to the floating point threshold to zero helps numerical stability
    eps_to_zero!(result)
    nothing
end

"""
    conv!(result::AbstractVector, ::Type{<:CartesianGeometry{1}}, fs::AbstractVector, gs::AbstractVector, dx::Real=1; mode::Symbol=:fft, kwargs...)

Evaluate a one-dimensional convolution in real or Fourier space (depending on the value of `mode`, which can be `:direct` or `:fft`).

Elements of `fs` and `gs` can be scalar or `SVector`s.
`kwargs` are forwarded to the low-level convolution methods.

See also [`conv_1d_direct!`](@ref), [`conv_1d_fft!`](@ref).
"""
function conv!(result::AbstractVector{T}, ::Type{<:CartesianGeometry{1}}, fs::AbstractVector{T}, gs::AbstractVector{T}, dx::Real=1; mode::Symbol=:fft, kwargs...) where {T<:AbstractFloat}
    mode == :fft ? conv_1d_fft!(result, fs, gs, dx; kwargs...) : conv_1d_direct!(result, fs, gs, dx)
end

function conv!(result::AbstractVector{Vec}, ::Type{Geom}, fs::AbstractVector{T}, g⃗s::AbstractVector{Vec}, dx::Real=1; kwargs...) where {T<:AbstractFloat,Vec<:SVector{1,T},Geom<:CartesianGeometry{1}}
    # The "vectorial" quantities only have one element, so they can be reinterpreted as vectors of scalars
    conv!(reinterpret(T, result), Geom, fs, reinterpret(T, g⃗s), dx; kwargs...)
end

conv!(result::AbstractVector{Vec}, ::Type{Geom}, f⃗s::AbstractVector{Vec}, gs::AbstractVector{T}, dx::Real=1; kwargs...) where {T<:AbstractFloat,Vec<:SVector{1,T},Geom<:CartesianGeometry{1}} = conv!(result, Geom, gs, f⃗s, dx; kwargs...)

function conv!(result::AbstractVector{T}, ::Type{Geom}, f⃗s::AbstractVector{Vec}, g⃗s::AbstractVector{Vec}, dx::Real=1; kwargs...) where {T<:AbstractFloat,Vec<:SVector{1,T},Geom<:CartesianGeometry{1}}
    conv!(result, Geom, reinterpret(T, f⃗s), reinterpret(T, g⃗s), dx; kwargs...)
end

"""
    ks_axes(::Type{<:CartesianGeometry{D}}, rs_axes::NTuple{D,<:AbstractVector})

Return the Cartesian axes in Fourier space, which correspond to the `D`-dimensional Cartesian real-space axes `rs_axes`.
"""
function ks_axes(::Type{Geom}, rs_axes::NTuple{D,<:AbstractVector}) where {D,Geom<:CartesianGeometry{D}}
    NTuple{D}((rfftfreq(length(rs_axes[1]), 1 / (rs_axes[1][2] - rs_axes[1][1])), (fftfreq(length(rs_axes[d]), 1 / (rs_axes[d][2] - rs_axes[d][1])) for d in 2:D)...))
end

"""
    k⃗s_mesh(::Type{<:CartesianGeometry{D}}, rs_axes::NTuple{D,<:AbstractVector})

Return an iterator over the Cartesian mesh of ``\\vec{k}`` vectors in Fourier space, which correspond to the `D`-dimensional Cartesian real-space axes `rs_axes`.
"""
function k⃗s_mesh(::Type{Geom}, rs_axes::NTuple{D,<:AbstractVector{T}}) where {D,T,Geom<:CartesianGeometry{D}}
    Iterators.map(SVector{D,T}, Iterators.product(ks_axes(Geom, rs_axes)...))
end

function fft(::Type{Geom}, fs::AbstractArray{T,D}, dims=1:D) where {D,T<:AbstractFloat,Geom<:CartesianGeometry{D}}
    rfft(fs, dims)
end

function ifft(::Type{Geom}, f̃s::AbstractArray{<:Complex,D}, dim1::Int, dims=1:D) where {D,Geom<:CartesianGeometry{D}}
    irfft(f̃s, dim1, dims)
end

function fft(::Type{Geom}, f⃗s::AbstractArray{Vec,D}, dims=1:D) where {D,T<:AbstractFloat,Vec<:SVector{D,T},Geom<:CartesianGeometry{D}}
    fs = reinterpret(reshape, T, f⃗s)
    reinterpret(reshape, SVector{D,Complex{T}}, rfft(fs, dims.+1))
end

function ifft(::Type{Geom}, f̃⃗s::AbstractArray{ComplexVec,D}, dim1::Int, dims=1:D) where {D,T<:AbstractFloat,ComplexVec<:SVector{D,Complex{T}},Geom<:CartesianGeometry{D}}
    f̃s = reinterpret(reshape, Complex{T}, f̃⃗s)
    reinterpret(reshape, SVector{D,T}, irfft(f̃s, dim1, dims.+1))
end

"""
    conv!(result::AbstractArray, ::Type{<:CartesianGeometry{D}}, fs::AbstractArray, gs::AbstractArray, dr::Real=1)

Evaluate the convolution of the functions `fs` and `gs` given on a uniform `D`-dimensional Cartesian grid with discretization volume `dr`.

Elements of `fs` and `gs` can be scalar or `SVector`s.
"""
function conv!(result::AbstractArray{T,D}, ::Type{<:CartesianGeometry{D}}, fs::AbstractArray{T,D}, gs::AbstractArray{T,D}, dr::Real=1; convplan_scalar=Convplan(fs), _...) where {D,T<:AbstractFloat}
    f̃s = convplan_scalar.f̃s
    g̃s = convplan_scalar.g̃s
    mul!(f̃s, convplan_scalar.rfft_plan, fs)
    mul!(g̃s, convplan_scalar.rfft_plan, gs)
    f̃s .*= g̃s
    mul!(result, convplan_scalar.irfft_plan, f̃s)
    result .*= dr
    eps_to_zero!(result)
    nothing
end

function conv!(result::AbstractArray{Vec,D}, ::Type{<:CartesianGeometry{D}}, fs::AbstractArray{T,D}, g⃗s::AbstractArray{Vec,D}, dr::Real=1; convplan_scalar=Convplan(fs), convplan_vector=Convplan(g⃗s)) where {D,T<:AbstractFloat,Vec<:SVector{D,T}}
    ComplexVec = SVector{D,Complex{T}}
    f̃s = convplan_scalar.f̃s
    g̃s = convplan_vector.g̃s
    mul!(f̃s, convplan_scalar.rfft_plan, fs)
    mul!(g̃s, convplan_vector.rfft_plan, reinterpret(reshape, T, g⃗s))
    reinterpret(reshape, ComplexVec, g̃s) .*= f̃s
    mul!(reinterpret(reshape, T, result), convplan_vector.irfft_plan, g̃s)
    result .*= dr
    eps_to_zero!(reinterpret(reshape, T, result))
    nothing
end

conv!(result::AbstractArray{<:SVector{D,T},D}, ::Type{Geom}, f⃗s::AbstractArray{<:SVector{D,T},D}, gs::AbstractArray{T,D}, dr::Real=1; kwargs...) where {D,T<:AbstractFloat,Geom<:CartesianGeometry{D}} = conv(Geom, gs, f⃗s, dr; kwargs...)

function conv!(result::AbstractArray{T,D}, ::Type{<:CartesianGeometry{D}}, f⃗s::AbstractArray{Vec,D}, g⃗s::AbstractArray{Vec,D}, dr::Real=1; convplan_scalar=Convplan(similar(f⃗s, T)), convplan_vector=Convplan(f⃗s)) where {D,T<:AbstractFloat,Vec<:SVector{D,T}}
    ComplexVec = SVector{D,Complex{T}}
    f̃s = convplan_vector.f̃s
    g̃s = convplan_vector.g̃s
    result_Fourier = convplan_scalar.f̃s
    mul!(f̃s, convplan_vector.rfft_plan, reinterpret(reshape, T, f⃗s))
    mul!(g̃s, convplan_vector.rfft_plan, reinterpret(reshape, T, g⃗s))
    result_Fourier .= reinterpret(reshape, ComplexVec, g̃s) .⋅ reinterpret(reshape, ComplexVec, f̃s)
    mul!(result, convplan_scalar.irfft_plan, result_Fourier)
    result .*= dr
    eps_to_zero!(result)
    nothing
end

"""
    conv!(result::AbstractVector, ::Type{<:SphericalShellGeometry}, fs::AbstractVector, ḡs::AbstractVector, rs::AbstractVector; kwargs...)

Evaluate the convolution of `fs`, a spherically symmetric function given on a radial grid `rs`, with `ḡs`, a spherically symmetric function integrated out over two of the three Cartesian axes, i.e. projected onto `rs`.
The projection-slice theorem is used, which allows a reformulation in terms of conventional (one-dimensional) convolutions.
An advantage of convolutions in [`SphericalShellGeometry`](@ref) over those in [`SphericalGeometry`](@ref) is that `rs` does not need to start at the origin.

Elements of `fs` can be scalar (for scalar functions ``f(r)``) or `SVector`s (for vectorial functions ``\\vec{f}(r) = f(r) \\hat{e}_r``).
Similarly, for `ḡs`, elements can be scalar (``\\bar{g}(z)``) or `SVector`s (``\\bar{\\vec{g}}(z) = \\bar{g}(z) \\hat{e}_z``).

`kwargs` are forwarded to the one-dimensional convolution method.

See also [`SphericalShellGeometry`](@ref).
"""
function conv!(result::AbstractVector, ::Type{<:SphericalShellGeometry}, fs::AbstractVector{<:AbstractFloat}, ḡs::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real}; kwargs...)
    dr = rs[2] - rs[1]
    offset = 0
    if rs[1] < 2 * dr
        offset = length(rs)
        fs = vcat(reverse(fs), fs)
        ḡs = vcat(ḡs[1:end÷2], zeros(eltype(ḡs), offset), ḡs[end÷2+1:end])
        rs = vcat(-reverse(rs), rs)
    end
    buffer = similar(fs)
    conv!(buffer, CartesianGeometry{1}, rs .* fs, ḡs, dr; kwargs...)
    buffer ./= rs
    result .= @view(buffer[offset+1:end])
    nothing
end

function _conv_spherical_shell_vectorial_part!(Pg⃗s::AbstractVector{<:SVector}, ḡ⃗s::AbstractVector{<:SVector}, dr::Real)
    # calculates $\int_z^\infty dz' \bar{g}(z')$, whereby $\bar{g}(z) = P(\vec{g})(z) \cdot \hat{e}_z$ is the projection of a spherically symmetric radial function $\vec{g}(r) = g(r) \hat{e}_r$
    # this is required in the convolution with vectorial functions
    Pg⃗s[2:end] .-= cumsum(@view(ḡ⃗s[1:end-1]))
    # again for flipped direction to avoid half-bin artifacts
    Pg⃗s[2:end] .+= cumsum(Iterators.reverse(@view(ḡ⃗s[2:end])))
    Pg⃗s .*= 0.5 * dr
    Pg⃗s .-= [Pg⃗s[end÷2]] # correct offset, the function should be zero in the middle
end

function conv!(result::AbstractVector, ::Type{<:SphericalShellGeometry}, fs::AbstractVector{<:AbstractFloat}, ḡ⃗s::AbstractVector{<:SVector}, rs::AbstractVector{<:Real}; kwargs...)
    dr = rs[2] - rs[1]
    Pg⃗s = zero(ḡ⃗s)
    _conv_spherical_shell_vectorial_part!(Pg⃗s, ḡ⃗s, dr)
    offset = 0
    if rs[1] < 2 * dr
        offset = length(rs)
        fs = vcat(reverse(fs), fs)
        ḡ⃗s = vcat(ḡ⃗s[1:end÷2], zeros(eltype(ḡ⃗s), offset), ḡ⃗s[end÷2+1:end])
        Pg⃗s = vcat(Pg⃗s[1:end÷2], zeros(eltype(Pg⃗s), offset), Pg⃗s[end÷2+1:end])
        rs = vcat(-reverse(rs), rs)
    end
    buffer = similar(ḡ⃗s)
    rfs = rs .* fs
    conv!(buffer, CartesianGeometry{1}, rfs, ḡ⃗s, dr; kwargs...)
    result .= @view(buffer[offset+1:end])
    conv!(buffer, CartesianGeometry{1}, rfs, Pg⃗s, dr; kwargs...)
    buffer ./= rs
    result .+= @view(buffer[offset+1:end])
    result ./= @view(rs[offset+1:end])
    nothing
end

function conv!(result::AbstractVector, ::Type{<:SphericalShellGeometry}, f⃗s::AbstractVector{<:SVector{1,T}}, ḡ⃗s::AbstractVector{<:SVector{1,T}}, rs::AbstractVector{<:Real}; kwargs...) where {T<:Real}
    dr = rs[2] - rs[1]
    Pg⃗s = zero(ḡ⃗s)
    _conv_spherical_shell_vectorial_part!(Pg⃗s, ḡ⃗s, dr)
    offset = 0
    if rs[1] < 2 * dr
        offset = length(rs)
        f⃗s = vcat(-reverse(f⃗s), f⃗s)
        ḡ⃗s = vcat(ḡ⃗s[1:end÷2], zeros(eltype(ḡ⃗s), offset), ḡ⃗s[end÷2+1:end])
        Pg⃗s = vcat(Pg⃗s[1:end÷2], zeros(eltype(Pg⃗s), offset), Pg⃗s[end÷2+1:end])
        rs = vcat(-reverse(rs), rs)
    end
    buffer = similar(f⃗s, T)
    rf⃗s = rs .* f⃗s
    conv!(buffer, CartesianGeometry{1}, rf⃗s, ḡ⃗s, dr; kwargs...)
    result .= @view(buffer[offset+1:end])
    conv!(buffer, CartesianGeometry{1}, f⃗s, Pg⃗s, dr; kwargs...)
    result .-= @view(buffer[offset+1:end])
    result ./= @view(rs[offset+1:end])
    nothing
end

"""
    ks_axes(::Type{<:SphericalGeometry}, rs::AbstractVector{<:Real})

Return the radial grid in Fourier space that corresponds to the radial real-space grid `rs = dr/2:dr:R`, where `dr` is the discretization interval and `R` is the outer radius.
"""
ks_axes(::Type{<:SphericalGeometry}, rs::AbstractVector{<:Real}) = rfftfreq(2*length(rs), 1 / (2 * rs[1]))
ks_axes(::Type{<:SphericalGeometry}, rs_axes::NTuple{1,<:AbstractVector{<:Real}}) = NTuple{1}(ks_axes(SphericalGeometry, rs_axes[1]),)

"""
    fft(::Type{<:SphericalGeometry}, fs::AbstractVector, rs::AbstractVector, ks::AbstractVector=ks_axes(SphericalGeometry, rs))

Evaluate the Fourier transform of the spherically symmetric function `fs` given on the radial grid `rs` starting at the origin at half-bin intervals (`dr/2`, `3dr/2`, ..., `R-dr/2`, with discretization `dr` and outer radius `R`).
The result is given on the corresponding radial grid in Fourier space, see [`ks_axes`](@ref).
This transform is also known as: spherical Bessel transform, Fourier-Bessel transform, Hankel transform of order 1/2

Elements of `fs` can be scalar (for scalar functions ``f(r)``) or `SVector`s (for vectorial functions ``\\vec{f}(r) = f(r) \\hat{e}_r``).
"""
function fft(::Type{<:SphericalGeometry}, fs::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real}, ks::AbstractVector{<:Real}=ks_axes(SphericalGeometry, rs))
    f̃s = zero(ks)
    dr = rs[2] - rs[1]
    rfs = rs .* fs
    f̃s[2:end] .= FFTW.r2r(rfs, FFTW.RODFT10) .* dr
    f̃s ./= ks
    f̃s[1] = 0
    f̃s
end

function ifft(::Type{<:SphericalGeometry}, f̃s::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real}, ks::AbstractVector{<:Real}=ks_axes(SphericalGeometry, rs))
    dk = ks[2] - ks[1]
    kf̃s = ks .* f̃s
    fs = FFTW.r2r(@view(kf̃s[2:end]), FFTW.RODFT01) ./ rs .* dk
    fs
end

function fft(::Type{<:SphericalGeometry}, f⃗s::AbstractVector{Vec}, rs::AbstractVector{<:Real}, ks::AbstractVector{<:Real}=ks_axes(SphericalGeometry, rs)) where {T<:AbstractFloat,Vec<:SVector{1,T}}
    fs = reinterpret(T, f⃗s)
    dr = rs[2] - rs[1]
    if̃s = zero(ks)
    if̃s[1:end-1] .-= FFTW.r2r(fs .* rs, FFTW.REDFT10)
    if̃s[2:end] .+= FFTW.r2r(fs, FFTW.RODFT10) ./ @view(ks[2:end]) ./ (2π)
    if̃s ./= ks
    if̃s[1] = 0
    if̃s .*= dr
    reinterpret(Vec, if̃s)
end

function ifft(::Type{<:SphericalGeometry}, if̃⃗s::AbstractVector{Vec}, rs::AbstractVector{<:Real}, ks::AbstractVector{<:Real}=ks_axes(SphericalGeometry, rs)) where {T<:AbstractFloat,Vec<:SVector{1,T}}
    if̃s = reinterpret(T, if̃⃗s)
    dk = ks[2] - ks[1]
    fs = zero(rs)
    kif̃s = ks .* if̃s
    fs .-= FFTW.r2r(@view(kif̃s[1:end-1]), FFTW.REDFT01)
    fs .+= FFTW.r2r(@view(if̃s[2:end]), FFTW.RODFT01) ./ rs ./ (2π)
    fs ./= rs
    fs .*= dk
    reinterpret(Vec, fs)
end

"""
    conv!(result::AbstractVector, ::Type{<:SphericalGeometry}, fs::AbstractVector, gs::AbstractVector, rs::AbstractVector; kwargs...)

Evaluate the convolution of spherically symmetric functions `fs` and `gs` that are given on the radial grid `rs` at half-bin sample points starting at the origin (`dr/2`, `3dr/2`, ..., `R-dr/2`, with discretization `dr` and outer radius `R`).
The convolution is evaluated in Fourier space using the convolution theorem.

Elements of both `fs` and `gs` can be scalar (for scalar functions ``a(r)``) or `SVector`s (for vectorial functions ``\\vec{a}(r) = a(r) \\hat{e}_r``).

See also [`SphericalGeometry`](@ref).
"""
function conv!(result::AbstractVector, ::Type{Geom}, fs::AbstractVector, gs::AbstractVector, rs::AbstractVector{<:Real}) where {Geom<:SphericalGeometry}
    result .= ifft(Geom, fft(Geom, fs, rs) .* fft(Geom, gs, rs), rs)
    nothing
end

function conv!(result::AbstractVector, ::Type{Geom}, f⃗s::AbstractVector{<:SVector{1}}, g⃗s::AbstractVector{<:SVector{1}}, rs::AbstractVector{<:Real}) where {Geom<:SphericalGeometry}
    result .= .-ifft(Geom, fft(Geom, f⃗s, rs) .⋅ fft(Geom, g⃗s, rs), rs)
    nothing
end
