using FFTW
using StaticArrays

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
    conv1d_direct(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1)

Evaluate a one-dimensional convolution via explicit integration in real space.

`f` and `g` are assumed to be given on a grid of discretization `dx` and to be periodic, so suitable padding has to be applied before calling this function.
"""
function conv1d_direct(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1; _...)
    result = similar(f)
    for i in 1:length(f)
        result[i] = mapreduce(*, +, f, circshift(g, i - 1))
    end
    dx .* result
end

struct Convplan{P1<:FFTW.Plan,P2<:FFTW.Plan,Vc<:Vector{<:Complex},Vr<:Vector{<:AbstractFloat}}
    rfftP::P1
    irfftP::P2
    f̃::Vc
    g̃::Vc
    result::Vr
end

"""
    plan_conv1d_fft(f::AbstractVector{<:AbstractFloat})

Plan a one-dimensional FFT convolution, i.e. plan `rfft` and `irfft` and preallocate buffers.

See also [`conv1d_fft`](@ref).
"""
function plan_conv1d_fft(f::AbstractVector{<:AbstractFloat})
    rfftP = plan_rfft(f)
    f̃ = Vector{complex(eltype(f))}(undef, length(f) ÷ 2 + 1)
    irfftP = plan_irfft(f̃, length(f))
    result = similar(f)
    Convplan(rfftP, irfftP, similar(f̃), similar(f̃), result)
end

"""
    conv1d_fft(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1; convplan=plan_conv1d_fft(f))

Evaluate a one-dimensional convolution via the convolution theorem in Fourier space.

`f` and `g` are assumed to be given on a grid of discretization `dx` and to be periodic, so suitable padding has to be applied before calling this function.
For performance, a `convplan` can be provided.

See also [`plan_conv1d_fft`](@ref).
"""
function conv1d_fft(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1; convplan=plan_conv1d_fft(f))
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
    conv1d(f::AbstractVector, g::AbstractVector, dx::Real=1; fft::Bool=true, kwargs...)

Wrapper for evaluating one-dimensional convolutions in real or Fourier space (depending on the value of `fft`).

Elements of `f` and `g` can be scalar or `SVector`s.
`kwargs` are forwarded to the low-level convolution methods.

See also [`conv1d_direct`](@ref), [`conv1d_fft`](@ref).
"""
function conv1d(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1; fft::Bool=true, kwargs...)
    fft ? conv1d_fft(f, g, dx; kwargs...) : conv1d_direct(f, g, dx; kwargs...)
end

# The "vectorial" quantities only have one entry, so they can be reinterpreted as vectors of scalars

function conv1d(f::AbstractVector{<:AbstractFloat}, g⃗::AbstractVector{<:SVector}, dx::Real=1; kwargs...)
    reinterpret(eltype(g⃗), conv1d(f, reinterpret(eltype(g⃗[1]), g⃗), dx; kwargs...))
end

conv1d(f⃗::AbstractVector{<:SVector}, g::AbstractVector{<:AbstractFloat}, dx::Real=1; kwargs...) = conv1d(g, f⃗, dx; kwargs...)

function conv1d(f⃗::AbstractVector{<:SVector}, g⃗::AbstractVector{<:SVector}, dx::Real=1; kwargs...)
    conv1d(reinterpret(eltype(f⃗[1]), f⃗), reinterpret(eltype(g⃗[1]), g⃗), dx; kwargs...)
end

"""
    conv_spherical_shell(f::AbstractVector, g::AbstractVector, rs::AbstractVector; kwargs...)

Wrapper for evaluating convolutions of functions in spherical geometry that were integrated out over the solid angle ``\\Omega`` and that are given on the radial grid `rs` in a shell sufficiently far away from the origin.

Elements of `f` and `g` can be scalar (for scalar functions ``a(r)``) or `SVector`s (for vectorial functions ``\\vec{a}(r) = a(r) \\hat{e}_r``).
When integrating out vectorial functions of the latter form over ``\\Omega``, two contributions arise, which are defined to be the components of the `SVector`.
`kwargs` are forwarded to the one-dimensional convolution method.

See also [`SphericalShellGeometry`](@ref), [`conv1d`](@ref).
"""
function conv_spherical_shell(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real}; kwargs...)
    dr = rs[2] - rs[1]
    result = rs .* f
    conv1d(result, g, dr; kwargs...) ./ rs
end

function conv_spherical_shell(f::AbstractVector{<:AbstractFloat}, g⃗::AbstractVector{<:SVector}, rs::AbstractVector{<:Real}; kwargs...)
    result = [similar(g⃗[1]) for _ in g⃗]
    dr = rs[2] - rs[1]
    rf = rs .* f
    setindex!.(result, (conv1d(rf, getindex.(g⃗, 1), dr; kwargs...) + conv1d(rf, getindex.(g⃗, 2), dr; kwargs...) ./ rs) ./ rs, 1)
    setindex!.(result, 0, 2)
    result
end

function conv_spherical_shell(f⃗::AbstractVector{<:SVector}, g⃗::AbstractVector{<:SVector}, rs::AbstractVector{<:Real}; kwargs...)
    getindex.(conv_spherical_shell(getindex.(f⃗, 1), g⃗, rs; kwargs...), 1)
end

ksradial(rs::AbstractVector{<:Real}) = rfftfreq(2 * length(rs), 1 / (rs[2] - rs[1]))[2:end]

function fftradial(f::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real})
    dr = rs[2] - rs[1]
    ks = ksradial(rs)
    f̃ = FFTW.r2r(f .* rs, FFTW.RODFT10) .* dr ./ ks
    eps_to_zero!(f̃)
end

function ifftradial(f̃::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real})
    ks = ksradial(rs)
    dk = ks[2] - ks[1]
    f = FFTW.r2r(f̃ .* ks, FFTW.RODFT01) .* dk ./ rs
    eps_to_zero!(f)
end

function fftradial(f⃗::AbstractVector{<:SVector}, rs::AbstractVector{<:Real})
    f = getindex.(f⃗, 1)
    dr = rs[2] - rs[1]
    ks = ksradial(rs)
    sinpart = FFTW.r2r(f, FFTW.RODFT10) ./ ks
    cospart = FFTW.r2r(f .* rs, FFTW.REDFT10)
    f̃ = (sinpart .- cospart) .* dr ./ ks
    eps_to_zero!(f̃)
    eltype(f⃗)[[e] for e in f̃]
end

function ifftradial(f̃⃗::AbstractVector{<:SVector}, rs::AbstractVector{<:Real})
    f̃ = getindex.(f̃⃗, 1)
    ks = ksradial(rs)
    dk = ks[2] - ks[1]
    sinpart = FFTW.r2r(f̃, FFTW.RODFT01) ./ rs
    cospart = FFTW.r2r(f̃ .* ks, FFTW.REDFT01)
    f = (sinpart .- cospart) .* dk ./ rs
    eps_to_zero!(f)
    eltype(f̃⃗)[[e] for e in f]
end

function conv_spherical(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real})
    f̃g̃ = fftradial(f, rs) .* fftradial(g, rs)
    ifftradial(f̃g̃, rs)
end

function conv_spherical(f::AbstractVector{<:AbstractFloat}, g⃗::AbstractVector{<:SVector}, rs::AbstractVector{<:Real})
    result = conv_spherical(f, getindex.(g⃗, 1), rs)
    eltype(g⃗)[[r] for r in result]
end

function conv_spherical(f⃗::AbstractVector{<:SVector}, g⃗::AbstractVector{<:SVector}, rs::AbstractVector{<:Real})
    conv_spherical(getindex.(f⃗, 1), getindex.(g⃗, 1), rs)
end
