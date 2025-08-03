using FFTW
using LinearAlgebra
using StaticArrays

dirac(x, dx) = x == 1 ? 1 / dx : 0

function heaviside(x, x0=0.5)
    if x == 0
        return x0
    end
    if x > 0
        return 1.0
    end
    return 0.0
end

function epstozero!(a, epsval=eps(10 * norm(a, Inf)))
    replace!(x -> abs(x) < epsval ? 0 : x, a)
end

"""
    conv1d_direct(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1)

Evaluate a one-dimensional convolution via explicit integration in real space.

`f` and `g` are assumed to be given on a grid of discretization `dx` and to be periodic, so suitable padding has to be applied before calling this function.
"""
function conv1d_direct(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1; _...)
    result = similar(f)
    for i in 1:length(f)
        result[i] = reduce(+, f .* circshift(g, i - 1))
    end
    dx .* result
end

struct Convplan{P<:FFTW.Plan,Vc<:Vector{<:Complex},Vr<:Vector{<:AbstractFloat}}
    rfftP::P
    fftbuffer1::Vc
    fftbuffer2::Vc
    resultbuffer::Vr
end

"""
    plan_conv1d_fft(f::AbstractVector{<:AbstractFloat})

Plan a one-dimensional FFT convolution, i.e. plan the real FFT and preallocate buffers.

See also [`conv1d_fft`](@ref).
"""
function plan_conv1d_fft(f::AbstractVector{<:AbstractFloat})
    rfftP = plan_rfft(f)
    fftbuffer = Vector{complex(eltype(f))}(undef, div(length(f), 2) + 1)
    resultbuffer = similar(f)
    Convplan(rfftP, similar(fftbuffer), similar(fftbuffer), resultbuffer)
end

"""
    conv1d_fft(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1; convplan=plan_conv1d_fft(f))

Evaluate a one-dimensional convolution via the convolution theorem in Fourier space.

`f` and `g` are assumed to be given on a grid of discretization `dx` and to be periodic, so suitable padding has to be applied before calling this function.
A `convplan` can be provided for performance to plan the real FFT and preallocate buffers.

See also [`plan_conv1d_fft`](@ref).
"""
function conv1d_fft(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, dx::Real=1; convplan=plan_conv1d_fft(f))
    mul!(convplan.fftbuffer1, convplan.rfftP, f)
    mul!(convplan.fftbuffer2, convplan.rfftP, g)
    convplan.fftbuffer1 .*= convplan.fftbuffer2
    ldiv!(convplan.resultbuffer, convplan.rfftP, convplan.fftbuffer1)
    convplan.resultbuffer .*= dx
    epstozero!(convplan.resultbuffer)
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
    convradial(f::AbstractVector, g::AbstractVector, rs::AbstractVector; kwargs...)

Wrapper for evaluating convolutions of radial functions that were integrated out over the solid angle ``\\Omega`` and that are given on the radial grid `rs`.

Elements of `f` and `g` can be scalar (for scalar functions ``a(r)``) or `SVector`s (for vectorial functions ``\\vec{a}(r) = a(r) \\hat{e}_r``).
When integrating out vectorial functions of the latter form over ``\\Omega``, two contributions arise, which are defined to be the components of the `SVector`.
`kwargs` are forwarded to the one-dimensional convolution method.

See also [`SphericalGeometry`](@ref), [`conv1d`](@ref).
"""
function convradial(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real}; kwargs...)
    dr = rs[2] - rs[1]
    result = rs .* f
    result .= conv1d(result, g, dr; kwargs...) ./ rs
    for i in keys(rs)
        if rs[i] == 0.0
            result[i] = 0
        end
    end
    result
end

function convradial(f::AbstractVector{<:AbstractFloat}, g⃗::AbstractVector{<:SVector}, rs::AbstractVector{<:Real}; kwargs...)
    result = [similar(g⃗[1]) for _ in g⃗]
    dr = rs[2] - rs[1]
    rf = rs .* f
    setindex!.(result, (conv1d(rf, getindex.(g⃗, 1), dr; kwargs...) + conv1d(rf, getindex.(g⃗, 2), dr; kwargs...) ./ rs) ./ rs, 1)
    setindex!.(result, 0, 2)
    for i in keys(rs)
        if rs[i] == 0.0
            result[i] .= 0
        end
    end
    result
end

function convradial(f⃗::AbstractVector{<:SVector}, g⃗::AbstractVector{<:SVector}, rs::AbstractVector{<:Real}; kwargs...)
    getindex.(convradial(getindex.(f⃗, 1), g⃗, rs; kwargs...), 1)
end


# Experimental, currently not used

function fftradial_native(f::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real})
    dr = rs[2] - rs[1]
    rf = rs .* f
    logicalrf = vcat(rf, -reverse(rf)[1:end-1])
    ks = rfftfreq(length(logicalrf), float(1 / dr))
    result = -imag(rfft(logicalrf)) ./ ks
    result[1] = 4π * sum(f .* rs .* rs)
    result * dr
end

ifftradial_native(f::AbstractVector{<:AbstractFloat}, ks::AbstractVector{<:Real}) = fftradial_native(f, ks)

function fftradial_native(f⃗::AbstractVector{<:SVector}, rs::AbstractVector{<:Real})
    dr = rs[2] - rs[1]
    f = getindex.(f⃗, 1)
    rf = rs .* f
    logicalf = vcat(f, reverse(f)[1:end-1])
    logicalrf = vcat(rf, reverse(rf)[1:end-1])
    ks = rfftfreq(length(logicalf), float(1 / dr))
    sinpart = -imag(rfft(logicalf)) ./ (ks .* ks)
    cospart = real(rfft(logicalrf)) ./ ks
    result = cospart - sinpart
    result[1] = 0
    [[e] for e in result]
end

ifftradial_native(f⃗::AbstractVector{<:SVector}, ks::AbstractVector{<:Real}) = -fftradial_native(f⃗, ks)

function convradial_native(f::AbstractVector{<:AbstractFloat}, g::AbstractVector{<:AbstractFloat}, rs::AbstractVector{<:Real})
    dr = rs[2] - rs[1]
    ks = rfftfreq(2 * (length(f) - 1), float(1 / dr))
    result = ifftradial_native(fftradial_native(f, rs) .* fftradial_native(g, rs), ks)
    epstozero!(result)
end
