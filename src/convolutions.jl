using FFTW
using LinearAlgebra
using StaticArrays

"""
    conv_1d_direct(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1)

Evaluate a one-dimensional convolution via explicit integration in real space.

`f` and `g` are assumed to be given on a grid of discretization `dx` and to be periodic, so suitable padding has to be applied before calling this function.
"""
function conv_1d_direct(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1; _...)
    result = zero(f)
    l = length(f)
    for i in eachindex(f), j in eachindex(g)
        result[mod1(i + j - 1, l)] += f[i] * g[j]
    end
    result .* dx
end

struct Convplan{P1<:FFTW.Plan,P2<:FFTW.Plan,Vc<:Vector{<:Complex},Vr<:Vector{<:AbstractFloat}}
    rfftP::P1
    irfftP::P2
    f̃::Vc
    g̃::Vc
    result::Vr
end

"""
    Convplan(f::AbstractVector{<:AbstractFloat})

Plan a one-dimensional FFT convolution for functions matching the shape and type of `f`, i.e. plan `rfft` and `irfft` and preallocate buffers.

See also [`conv_1d_fft`](@ref).
"""
function Convplan(f::AbstractVector{<:AbstractFloat})
    rfftP = plan_rfft(copy(f)) # just to be safe, plan_fft might overwrite f
    f̃ = zeros(complex(eltype(f)), length(f) ÷ 2 + 1)
    irfftP = plan_irfft(f̃, length(f))
    result = zero(f)
    Convplan(rfftP, irfftP, zero(f̃), zero(f̃), result)
end

"""
    conv_1d_fft(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1; convplan=Convplan(f))

Evaluate a one-dimensional convolution via the convolution theorem in Fourier space.

`f` and `g` are assumed to be given on a grid of discretization `dx` and to be periodic, so suitable padding has to be applied before calling this function.
For performance, a `convplan` can be provided.

See also [`Convplan`](@ref).
"""
function conv_1d_fft(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1; convplan=Convplan(f))
    # Use in-place functions throughout to avoid allocations
    mul!(convplan.f̃, convplan.rfftP, f)
    mul!(convplan.g̃, convplan.rfftP, g)
    convplan.f̃ .*= convplan.g̃
    mul!(convplan.result, convplan.irfftP, convplan.f̃)
    convplan.result .*= dx
    # Setting values close to the floating point threshold to zero helps numerical stability
    eps_to_zero!(convplan.result)
end

"""
    conv_1d(f::AbstractVector, g::AbstractVector, dx::Real=1; mode::Symbol=:fft, kwargs...)

Evaluate a one-dimensional convolution in real or Fourier space (depending on the value of `mode`, which can be `:direct` or `:fft`).

Elements of `f` and `g` can be scalar or `SVector`s.
`kwargs` are forwarded to the low-level convolution methods.

See also [`conv_1d_direct`](@ref), [`conv_1d_fft`](@ref).
"""
function conv_1d(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1; mode::Symbol=:fft, kwargs...)
    mode == :fft ? conv_1d_fft(f, g, dx; kwargs...) : conv_1d_direct(f, g, dx; kwargs...)
end

function conv_1d(f::AbstractVector{<:AbstractFloat}, g⃗::AbstractVector{Vec}, dx::Real=1; kwargs...) where {T<:AbstractFloat,Vec<:SVector{1,T}}
    # The "vectorial" quantities only have one element, so they can be reinterpreted as vectors of scalars
    reinterpret(Vec, conv_1d(f, reinterpret(T, g⃗), dx; kwargs...))
end

conv_1d(f⃗::AbstractVector{<:SVector{1}}, g::AbstractVector{<:AbstractFloat}, dx::Real=1; kwargs...) = conv_1d(g, f⃗, dx; kwargs...)

function conv_1d(f⃗::AbstractVector{Vec}, g⃗::AbstractVector{Vec}, dx::Real=1; kwargs...) where {T<:AbstractFloat,Vec<:SVector{1,T}}
    conv_1d(reinterpret(T, f⃗), reinterpret(T, g⃗), dx; kwargs...)
end

"""
    conv_nd(f::AbstractArray, g::AbstractArray, dr⃗::SVector; convplan=Convplan(f))

TODO
"""
function conv_nd(f::AbstractArray, g::AbstractArray, dr⃗::SVector; convplan=Convplan(f))
    error("to be implemented")
end

"""
    conv_spherical_shell(f::AbstractVector, ḡ::AbstractVector, rs::AbstractVector; kwargs...)

Evaluate the convolution of `f`, a spherically symmetric function given on a radial grid `rs`, with `ḡ`, a spherically symmetric function integrated out over two of the three Cartesian axes (i.e. projected onto one axis).
The projection-slice theorem is used, which allows a reformulation in terms of conventional (one-dimensional) convolutions.
An advantage of this method over [`conv_spherical`](@ref) is that `rs` does not need to start at the origin.

Elements of `f` can be scalar (for scalar functions ``f(r)``) or `SVector`s (for vectorial functions ``\\vec{f}(r) = f(r) \\hat{e}_r``).
Similarly, for `ḡ`, elements can be scalar (``\\bar{g}(z)``) or `SVector`s (``\\bar{\\vec{g}}(z) = \\bar{g}(z) \\hat{e}_z``).

`kwargs` are forwarded to the one-dimensional convolution method.

See also [`SphericalShellGeometry`](@ref), [`conv_1d`](@ref), [`conv_spherical`](@ref).
"""
function conv_spherical_shell(f::AbstractVector{<:AbstractFloat}, ḡ::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real}; kwargs...)
    dr = rs[2] - rs[1]
    conv_1d(rs .* f, ḡ, dr; kwargs...) ./ rs
end

function _conv_spherical_shell_vectorial_part(ḡ⃗::AbstractVector{<:SVector}, dr::Real)
    # calculates $\int_z^\infty dz' \bar{g}(z')$, whereby $\bar{g}(z) = P(\vec{g})(z) \cdot \hat{e}_z$ is the projection of a spherically symmetric radial function $\vec{g}(r) = g(r) \hat{e}_r$
    # this is required in the convolution with vectorial functions
    Pg⃗ = zero(ḡ⃗)
    Pg⃗[2:end] .-= cumsum(ḡ⃗[1:end-1]) .* dr
    # again for flipped direction to avoid half-bin artifacts
    Pg⃗[2:end] .+= cumsum(reverse(ḡ⃗)[1:end-1]) .* dr
    Pg⃗ ./= 2
    Pg⃗ .-= [Pg⃗[end÷2]] # correct offset, the function should be zero in the middle
    Pg⃗
end

function conv_spherical_shell(f::AbstractVector{<:AbstractFloat}, ḡ⃗::AbstractVector{<:SVector}, rs::AbstractVector{<:Real}; kwargs...)
    dr = rs[2] - rs[1]
    Pg⃗ = _conv_spherical_shell_vectorial_part(ḡ⃗, dr)
    (conv_1d(rs .* f, ḡ⃗, dr; kwargs...) .+ conv_1d(rs .* f, Pg⃗, dr; kwargs...) ./ rs) ./ rs
end

function conv_spherical_shell(f⃗::AbstractVector{<:SVector}, ḡ⃗::AbstractVector{<:SVector}, rs::AbstractVector{<:Real}; kwargs...)
    dr = rs[2] - rs[1]
    Pg⃗ = _conv_spherical_shell_vectorial_part(ḡ⃗, dr)
    (conv_1d(rs .* f⃗, ḡ⃗, dr; kwargs...) .- conv_1d(f⃗, Pg⃗, dr; kwargs...)) ./ rs
end

"""
    ks_spherical(rs::AbstractVector{<:Real})

Return the radial grid in Fourier space that corresponds to the radial real-space grid `rs = dr/2:dr:R`, where `dr` is the discretization interval and `R` is the outer radius.
"""
ks_spherical(rs::AbstractVector{<:Real}) = rfftfreq(2*length(rs), 1 / (2 * rs[1]))

"""
    fft_spherical(f::AbstractVector, rs::AbstractVector)

Evaluate the Fourier transform of the spherically symmetric function `f` given on the radial grid `rs` starting at the origin at half-bin intervals (`dr/2`, `3dr/2`, ..., `R-dr/2`, with discretization `dr` and outer radius `R`).
The result is given on the corresponding radial grid in Fourier space, see [`ks_spherical`](@ref).
This transform is also known as: spherical Bessel transform, Fourier-Bessel transform, Hankel transform of order 1/2

Elements of `f` can be scalar (for scalar functions ``f(r)``) or `SVector`s (for vectorial functions ``\\vec{f}(r) = f(r) \\hat{e}_r``).
"""
function fft_spherical(f::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real})
    ks = ks_spherical(rs)
    dr = rs[2] - rs[1]
    f̃ = FFTW.r2r(f .* rs, FFTW.RODFT10) ./ ks[2:end] .* dr
    f̃ = vcat([0.0], f̃)
    f̃
end

"""
    ifft_spherical(f::AbstractVector, rs::AbstractVector)

Compute the inverse transform of [`fft_spherical`](@ref).
"""
function ifft_spherical(f̃::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real})
    ks = ks_spherical(rs)
    dk = ks[2] - ks[1]
    f = FFTW.r2r(f̃[2:end] .* ks[2:end], FFTW.RODFT01) ./ rs .* dk
    f
end

function fft_spherical(f⃗::AbstractVector{Vec}, rs::AbstractVector{<:Real}) where {T<:AbstractFloat,Vec<:SVector{1,T}}
    f = reinterpret(T, f⃗)
    ks = ks_spherical(rs)
    dr = rs[2] - rs[1]
    if̃ = zero(ks)
    if̃[1:end-1] .-= FFTW.r2r(f .* rs, FFTW.REDFT10) ./ ks[1:end-1] .* dr
    if̃[1] = 0.0
    if̃[2:end] .+= FFTW.r2r(f, FFTW.RODFT10) ./ ks[2:end] .^ 2 .* dr ./ (2π)
    reinterpret(Vec, if̃)
end

function ifft_spherical(if̃⃗::AbstractVector{Vec}, rs::AbstractVector{<:Real}) where {T<:AbstractFloat,Vec<:SVector{1,T}}
    if̃ = reinterpret(T, if̃⃗)
    ks = ks_spherical(rs)
    dk = ks[2] - ks[1]
    f = zero(rs)
    f .-= FFTW.r2r(if̃[1:end-1] .* ks[1:end-1], FFTW.REDFT01) ./ rs .* dk
    f .+= FFTW.r2r(if̃[2:end], FFTW.RODFT01) ./ rs .^ 2 .* dk ./ (2π)
    reinterpret(Vec, f)
end

"""
    conv_spherical(f::AbstractVector, g::AbstractVector, rs::AbstractVector; kwargs...)

Evaluate the convolution of spherically symmetric functions `f` and `g` that are given on the radial grid `rs` at half-bin sample points starting at the origin (`dr/2`, `3dr/2`, ..., `R-dr/2`, with discretization `dr` and outer radius `R`).
The convolution is evaluated in Fourier space using the convolution theorem.

Elements of both `f` and `g` can be scalar (for scalar functions ``a(r)``) or `SVector`s (for vectorial functions ``\\vec{a}(r) = a(r) \\hat{e}_r``).

See also [`SphericalGeometry`](@ref), [`conv_1d`](@ref), [`conv_spherical_shell`](@ref), [`fft_spherical`](@ref).
"""
function conv_spherical(f::AbstractVector, g::AbstractVector, rs::AbstractVector{<:Real})
    ifft_spherical(fft_spherical(f, rs) .* fft_spherical(g, rs), rs)
end

function conv_spherical(f⃗::AbstractVector{<:SVector{1}}, g⃗::AbstractVector{<:SVector{1}}, rs::AbstractVector{<:Real})
    -ifft_spherical(fft_spherical(f⃗, rs) .⋅ fft_spherical(g⃗, rs), rs)
end
