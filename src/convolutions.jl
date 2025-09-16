using FFTW
using LinearAlgebra
using StaticArrays

"""
Many useful identities and numerical tricks for Fourier transformations and convolutions in various coordinate systems can be found in:
R. Stierle et al., [Fluid Ph. Equilib. **504** (2020), 112306](https://doi.org/10.1016/j.fluid.2019.112306)
"""

"""
    conv_1d_direct(fs::AbstractVector{<:AbstractFloat}, gs::AbstractVector{<:AbstractFloat}, dx::Real=1)

Evaluate a one-dimensional convolution via explicit integration in real space.

`fs` and `gs` are assumed to be given on a grid of discretization `dx` and to be periodic, so suitable padding has to be applied before calling this function.
"""
function conv_1d_direct(fs::AbstractVector{<:AbstractFloat}, gs::AbstractVector{<:AbstractFloat}, dx::Real=1; _...)
    result = zero(fs)
    l = length(fs)
    for i in eachindex(fs), j in eachindex(gs)
        result[mod1(i + j - 1, l)] += fs[i] * gs[j]
    end
    result .* dx
end

"""
    Convplan(fs::AbstractVector{<:AbstractFloat})

Plan a one-dimensional FFT convolution for functions matching the shape and type of `fs`, i.e. plan `rfft` and `irfft` and preallocate intermediate and result buffers.

See also [`conv_1d_fft`](@ref).
"""
struct Convplan{P1<:FFTW.Plan,P2<:FFTW.Plan,T<:AbstractFloat,Ac<:AbstractArray{<:Complex{T}},Ar<:AbstractArray{T}}
    rfftP::P1
    irfftP::P2
    f̃s::Ac
    g̃s::Ac
    result::Ar
end

function Convplan(fs::AbstractVector{<:AbstractFloat})
    rfftP = plan_rfft(copy(fs)) # just to be safe, allegedly plan_fft might overwrite f
    f̃s = zeros(complex(eltype(fs)), length(fs) ÷ 2 + 1)
    g̃s = copy(f̃s)
    irfftP = plan_irfft(f̃s, length(fs))
    result = zero(fs)
    Convplan(rfftP, irfftP, f̃s, g̃s, result)
end

"""
    conv_1d_fft(fs::AbstractVector{<:AbstractFloat}, gs::AbstractVector{<:AbstractFloat}, dx::Real=1; convplan=Convplan(fs))

Evaluate a one-dimensional convolution via the convolution theorem in Fourier space.

`fs` and `gs` are assumed to be given on a grid of discretization `dx` and to be periodic, so suitable padding has to be applied before calling this function.
For performance, a `convplan` can be provided.

See also [`Convplan`](@ref).
"""
function conv_1d_fft(fs::AbstractVector{<:AbstractFloat}, gs::AbstractVector{<:AbstractFloat}, dx::Real=1; convplan=Convplan(fs))
    # Use in-place functions throughout to avoid allocations
    mul!(convplan.f̃s, convplan.rfftP, fs)
    mul!(convplan.g̃s, convplan.rfftP, gs)
    convplan.f̃s .*= convplan.g̃s
    mul!(convplan.result, convplan.irfftP, convplan.f̃s)
    convplan.result .*= dx
    # Setting values close to the floating point threshold to zero helps numerical stability
    eps_to_zero!(convplan.result)
    convplan.result
end

"""
    conv_1d(fs::AbstractVector, gs::AbstractVector, dx::Real=1; mode::Symbol=:fft, kwargs...)

Evaluate a one-dimensional convolution in real or Fourier space (depending on the value of `mode`, which can be `:direct` or `:fft`).

Elements of `fs` and `gs` can be scalar or `SVector`s.
`kwargs` are forwarded to the low-level convolution methods.

See also [`conv_1d_direct`](@ref), [`conv_1d_fft`](@ref).
"""
function conv_1d(fs::AbstractVector{<:AbstractFloat}, gs::AbstractVector{<:AbstractFloat}, dx::Real=1; mode::Symbol=:fft, kwargs...)
    mode == :fft ? conv_1d_fft(fs, gs, dx; kwargs...) : conv_1d_direct(fs, gs, dx; kwargs...)
end

function conv_1d(fs::AbstractVector{<:AbstractFloat}, g⃗s::AbstractVector{Vec}, dx::Real=1; kwargs...) where {T<:AbstractFloat,Vec<:SVector{1,T}}
    # The "vectorial" quantities only have one element, so they can be reinterpreted as vectors of scalars
    reinterpret(Vec, conv_1d(fs, reinterpret(T, g⃗s), dx; kwargs...))
end

conv_1d(f⃗s::AbstractVector{<:SVector{1}}, gs::AbstractVector{<:AbstractFloat}, dx::Real=1; kwargs...) = conv_1d(gs, f⃗s, dx; kwargs...)

function conv_1d(f⃗s::AbstractVector{Vec}, g⃗s::AbstractVector{Vec}, dx::Real=1; kwargs...) where {T<:AbstractFloat,Vec<:SVector{1,T}}
    conv_1d(reinterpret(T, f⃗s), reinterpret(T, g⃗s), dx; kwargs...)
end

"""
    ks_axes_Cartesian(rs::NTuple{D,<:AbstractVector{T}})

Return the Cartesian axes in Fourier space, which correspond to the Cartesian real-space axes `rs`.
"""
function ks_axes_Cartesian(rs::NTuple{D,<:AbstractVector{T}}) where {D,T<:Real}
    NTuple{D}(rfftfreq(length(rsd), 1 / (rsd[2] - rsd[1])) for rsd in rs)
end

"""
    k⃗s_Cartesian(rs::NTuple{D,<:AbstractVector{T}})

Return an iterator over the Cartesian mesh of ``\\vec{k}`` vectors in Fourier space, which correspond to the Cartesian real-space axes `rs`.
"""
function k⃗s_Cartesian(rs::NTuple{D,<:AbstractVector{T}}) where {D,T<:Real}
    Iterators.map(SVector, Iterators.product(ks_axes_Cartesian(rs)...))
end

function fft_Cartesian(fs::AbstractArray{<:AbstractFloat,D}, rs::NTuple{D,<:AbstractVector}) where {D}
    dr = prod((rsd[2] - rsd[1] for rsd in rs))
    rfft(fs) .* dr
end

function ifft_Cartesian(f̃s::AbstractArray{<:Complex{T},D}, rs::NTuple{D,<:AbstractVector}) where {D,T<:AbstractFloat}
    ks_axes = ks_axes_Cartesian(rs)
    dk⃗ = SVector{D}((ksd[2] - ksd[1] for ksd in ks_axes)...)
    dk = prod(dk⃗)
    irfft(f̃s, length(rs[1])) .* dk
end

function fft_Cartesian(f⃗s::AbstractArray{Vec,D}, rs::NTuple{D,<:AbstractVector}) where {D,T<:AbstractFloat,Vec<:SVector{D,T}}
    dr = prod((rsd[2] - rsd[1] for rsd in rs))
    fs = reinterpret(reshape, T, f⃗s)
    reinterpret(reshape, SVector{D,Complex{T}}, rfft(fs, 2:D)) .* dr
end

function ifft_Cartesian(f̃⃗s::AbstractArray{ComplexVec,D}, rs::NTuple{D,<:AbstractVector}) where {D,T<:AbstractFloat,ComplexVec<:SVector{D,Complex{T}}}
    ks_axes = ks_axes_Cartesian(rs)
    dk⃗ = SVector{D}((ksd[2] - ksd[1] for ksd in ks_axes)...)
    dk = prod(dk⃗)
    f̃s = reinterpret(reshape, Complex{T}, f̃⃗s)
    reinterpret(reshape, SVector{D,T}, irfft(f̃s, length(rs[1]), 2:D)) .* dk
end

"""
    conv_Cartesian(fs::AbstractArray, gs::AbstractArray, rs::NTuple{D,<:AbstractVector}; convplan=Convplan(f))

Evaluate the convolution of the functions `fs` and `gs` given on a uniform Cartesian grid with axes `rs`.

Elements of `fs` and `gs` can be scalar or `SVector`s.

"""
function conv_nd(fs::AbstractArray, gs::AbstractArray, rs::NTuple{D,<:AbstractVector}; convplan=Convplan(fs)) where {D}
    ifft_Cartesian(fft_Cartesian(fs, rs) .* fft_Cartesian(gs, rs), rs)
end

function conv_nd(fs::AbstractArray{Vec}, gs::AbstractArray{Vec}, rs::NTuple{D,<:AbstractVector}; convplan=Convplan(fs)) where {D,Vec<:SVector{D}}
    ifft_Cartesian(fft_Cartesian(fs, rs) .⋅ fft_Cartesian(gs, rs), rs)
end

"""
    conv_spherical_shell(fs::AbstractVector, ḡs::AbstractVector, rs::AbstractVector; kwargs...)

Evaluate the convolution of `fs`, a spherically symmetric function given on a radial grid `rs`, with `ḡs`, a spherically symmetric function integrated out over two of the three Cartesian axes, i.e. projected onto `rs`.
The projection-slice theorem is used, which allows a reformulation in terms of conventional (one-dimensional) convolutions.
An advantage of this method over [`conv_spherical`](@ref) is that `rs` does not need to start at the origin.

Elements of `fs` can be scalar (for scalar functions ``f(r)``) or `SVector`s (for vectorial functions ``\\vec{f}(r) = f(r) \\hat{e}_r``).
Similarly, for `ḡs`, elements can be scalar (``\\bar{g}(z)``) or `SVector`s (``\\bar{\\vec{g}}(z) = \\bar{g}(z) \\hat{e}_z``).

`kwargs` are forwarded to the one-dimensional convolution method.

See also [`SphericalShellGeometry`](@ref), [`conv_1d`](@ref), [`conv_spherical`](@ref).
"""
function conv_spherical_shell(fs::AbstractVector{<:AbstractFloat}, ḡs::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real}; kwargs...)
    dr = rs[2] - rs[1]
    conv_1d(rs .* fs, ḡs, dr; kwargs...) ./ rs
end

function _conv_spherical_shell_vectorial_part(ḡ⃗s::AbstractVector{<:SVector}, dr::Real)
    # calculates $\int_z^\infty dz' \bar{g}(z')$, whereby $\bar{g}(z) = P(\vec{g})(z) \cdot \hat{e}_z$ is the projection of a spherically symmetric radial function $\vec{g}(r) = g(r) \hat{e}_r$
    # this is required in the convolution with vectorial functions
    Pg⃗s = zero(ḡ⃗s)
    Pg⃗s[2:end] .-= cumsum(@view(ḡ⃗s[1:end-1])) .* dr
    # again for flipped direction to avoid half-bin artifacts
    Pg⃗s[2:end] .+= cumsum(Iterators.reverse(@view(ḡ⃗s[2:end]))) .* dr
    Pg⃗s ./= 2
    Pg⃗s .-= [Pg⃗s[end÷2]] # correct offset, the function should be zero in the middle
    Pg⃗s
end

function conv_spherical_shell(fs::AbstractVector{<:AbstractFloat}, ḡ⃗s::AbstractVector{<:SVector}, rs::AbstractVector{<:Real}; kwargs...)
    dr = rs[2] - rs[1]
    rfs = rs .* fs
    Pg⃗s = _conv_spherical_shell_vectorial_part(ḡ⃗s, dr)
    result = similar(ḡ⃗s)
    result .= conv_1d(rfs, ḡ⃗s, dr; kwargs...)
    result .+= conv_1d(rfs, Pg⃗s, dr; kwargs...) ./ rs
    result ./= rs
    result
end

function conv_spherical_shell(f⃗s::AbstractVector{<:SVector{1,T}}, ḡ⃗s::AbstractVector{<:SVector{1,T}}, rs::AbstractVector{<:Real}; kwargs...) where {T<:Real}
    dr = rs[2] - rs[1]
    Pg⃗s = _conv_spherical_shell_vectorial_part(ḡ⃗s, dr)
    result = zeros(T, length(rs))
    result .= conv_1d(rs .* f⃗s, ḡ⃗s, dr; kwargs...)
    result .-= conv_1d(f⃗s, Pg⃗s, dr; kwargs...)
    result ./= rs
    result
end

"""
    ks_spherical(rs::AbstractVector{<:Real})

Return the radial grid in Fourier space that corresponds to the radial real-space grid `rs = dr/2:dr:R`, where `dr` is the discretization interval and `R` is the outer radius.
"""
ks_spherical(rs::AbstractVector{<:Real}) = rfftfreq(2*length(rs), 1 / (2 * rs[1]))

"""
    fft_spherical(fs::AbstractVector, rs::AbstractVector)

Evaluate the Fourier transform of the spherically symmetric function `fs` given on the radial grid `rs` starting at the origin at half-bin intervals (`dr/2`, `3dr/2`, ..., `R-dr/2`, with discretization `dr` and outer radius `R`).
The result is given on the corresponding radial grid in Fourier space, see [`ks_spherical`](@ref).
This transform is also known as: spherical Bessel transform, Fourier-Bessel transform, Hankel transform of order 1/2

Elements of `fs` can be scalar (for scalar functions ``f(r)``) or `SVector`s (for vectorial functions ``\\vec{f}(r) = f(r) \\hat{e}_r``).
"""
function fft_spherical(fs::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real})
    ks = ks_spherical(rs)
    f̃s = zero(ks)
    dr = rs[2] - rs[1]
    rfs = rs .* fs
    f̃s[2:end] .= FFTW.r2r(rfs, FFTW.RODFT10) ./ @view(ks[2:end]) .* dr
    f̃s[1] = 0
    f̃s
end

"""
    ifft_spherical(fs::AbstractVector, rs::AbstractVector)

Compute the inverse transform of [`fft_spherical`](@ref).
"""
function ifft_spherical(f̃s::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real})
    ks = ks_spherical(rs)
    dk = ks[2] - ks[1]
    kf̃s = ks .* f̃s
    fs = FFTW.r2r(@view(kf̃s[2:end]), FFTW.RODFT01) ./ rs .* dk
    fs
end

function fft_spherical(f⃗s::AbstractVector{Vec}, rs::AbstractVector{<:Real}) where {T<:AbstractFloat,Vec<:SVector{1,T}}
    fs = reinterpret(T, f⃗s)
    ks = ks_spherical(rs)
    dr = rs[2] - rs[1]
    if̃s = zero(ks)
    if̃s[1:end-1] .-= FFTW.r2r(fs .* rs, FFTW.REDFT10) ./ @view(ks[1:end-1]) .* dr
    if̃s[1] = 0
    if̃s[2:end] .+= FFTW.r2r(fs, FFTW.RODFT10) ./ @view(ks[2:end]) .^ 2 .* dr ./ (2π)
    reinterpret(Vec, if̃s)
end

function ifft_spherical(if̃⃗s::AbstractVector{Vec}, rs::AbstractVector{<:Real}) where {T<:AbstractFloat,Vec<:SVector{1,T}}
    if̃s = reinterpret(T, if̃⃗s)
    ks = ks_spherical(rs)
    dk = ks[2] - ks[1]
    fs = zero(rs)
    kif̃s = ks .* if̃s
    fs .-= FFTW.r2r(@view(kif̃s[1:end-1]), FFTW.REDFT01) ./ rs .* dk
    fs .+= FFTW.r2r(@view(if̃s[2:end]), FFTW.RODFT01) ./ rs .^ 2 .* dk ./ (2π)
    reinterpret(Vec, fs)
end

"""
    conv_spherical(fs::AbstractVector, gs::AbstractVector, rs::AbstractVector; kwargs...)

Evaluate the convolution of spherically symmetric functions `fs` and `gs` that are given on the radial grid `rs` at half-bin sample points starting at the origin (`dr/2`, `3dr/2`, ..., `R-dr/2`, with discretization `dr` and outer radius `R`).
The convolution is evaluated in Fourier space using the convolution theorem.

Elements of both `fs` and `gs` can be scalar (for scalar functions ``a(r)``) or `SVector`s (for vectorial functions ``\\vec{a}(r) = a(r) \\hat{e}_r``).

See also [`SphericalGeometry`](@ref), [`conv_1d`](@ref), [`conv_spherical_shell`](@ref), [`fft_spherical`](@ref).
"""
function conv_spherical(fs::AbstractVector, gs::AbstractVector, rs::AbstractVector{<:Real})
    ifft_spherical(fft_spherical(fs, rs) .* fft_spherical(gs, rs), rs)
end

function conv_spherical(f⃗s::AbstractVector{<:SVector{1}}, g⃗s::AbstractVector{<:SVector{1}}, rs::AbstractVector{<:Real})
    -ifft_spherical(fft_spherical(f⃗s, rs) .⋅ fft_spherical(g⃗s, rs), rs)
end
