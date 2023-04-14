using FFTW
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

function epstozero!(a, epsval=nothing)
    if isnothing(epsval)
        epsval = 10 * maximum(abs.(a))
    end
    replace!(x -> abs(x) < eps(epsval) ? 0 : x, a)
end

function conv1d_direct(f::Vector{<:AbstractFloat}, g::Vector{<:AbstractFloat}, dx::Number=1)
    result = zero(f)
    for i in 1:length(f)
        result[i] = sum(f .* circshift(g, i - 1))
    end
    dx * result
end

function conv1d_fft(f::Vector{<:AbstractFloat}, g::Vector{<:AbstractFloat}, dx::Number=1)
    result = dx * irfft(rfft(f) .* rfft(g), length(f))
    epstozero!(result)
end

function conv1d(f::Vector{<:AbstractFloat}, g::Vector{<:AbstractFloat}, dx::Number=1; fft::Bool=true)
    fft ? conv1d_fft(f, g, dx) : conv1d_direct(f, g, dx)
end

function conv1d(f::Vector{<:AbstractFloat}, g⃗::Vector{<:SVector}, dx::Number=1; fft::Bool=true)
    result = [similar(g⃗[i]) for i in keys(g⃗)]
    for i in keys(g⃗[1])
        setindex!.(result, conv1d(f, getindex.(g⃗, i), dx; fft), i)
    end
    result
end

conv1d(f⃗::Vector{<:SVector}, g::Vector{<:AbstractFloat}, dx::Number=1; fft::Bool=true) = conv1d(g, f⃗, dx; fft)

function conv1d(f⃗::Vector{<:SVector}, g⃗::Vector{<:SVector}, dx::Number=1; fft::Bool=true)
    result = zeros(size(f⃗))
    for i in keys(f⃗[1])
        result .+= conv1d(getindex.(f⃗, i), getindex.(g⃗, i), dx; fft)
    end
    result
end

function fftradial(f::Vector{<:AbstractFloat}, rs::Vector{<:AbstractFloat})
    dr = rs[2] - rs[1]
    rf = rs .* f
    logicalrf = vcat(rf, -reverse(rf)[1:end-1])
    ks = rfftfreq(length(logicalrf), float(1 / dr))
    result = -imag(rfft(logicalrf)) ./ ks
    result[1] = 4π * sum(f .* rs .* rs)
    result * dr
end

ifftradial(f::Vector{<:AbstractFloat}, ks::Vector{<:AbstractFloat}) = fftradial(f, ks)

function fftradial(f⃗::Vector{Vector{T}} where {T<:AbstractFloat}, rs::Vector{<:AbstractFloat})
    dr = rs[2] - rs[1]
    f = getindex.(f⃗, 1)
    rf = rs .* f
    logicalf = vcat(f, reverse(f)[1:end-1])
    logicalrf = vcat(rf, reverse(rf)[1:end-1])
    ks = rfftfreq(length(logicalf), float(1 / dr))
    sinpart = -imag(rfft(logicalf)) ./ ks .^ 2
    cospart = real(rfft(logicalrf)) ./ ks
    result = cospart - sinpart
    result[1] = 0
    [[e] for e in result]
end

ifftradial(f⃗::Vector{Vector{T}} where T<:AbstractFloat, ks::Vector{<:AbstractFloat}) = -fftradial(f⃗, ks)

function convradial(f::Vector{<:AbstractFloat}, g::Vector{<:AbstractFloat}, rs::Vector{<:AbstractFloat})
    dr = rs[2] - rs[1]
    ks = rfftfreq(2 * (length(f) - 1), float(1 / dr))
    result = ifftradial(fftradial(f, rs) .* fftradial(g, rs), ks)
    epstozero!(result)
end

function convradial_integratedout(f::Vector{<:AbstractFloat}, g::Vector{<:AbstractFloat}, rs::Vector{<:AbstractFloat}; fft::Bool=true)
    dr = rs[2] - rs[1]
    conv1d(rs .* f, g, dr; fft) ./ rs
end

function convradial_integratedout(f::Vector{<:AbstractFloat}, g⃗::Vector{Vector{T}} where {T<:AbstractFloat}, rs::Vector{<:AbstractFloat}; fft::Bool=true)
    dr = rs[2] - rs[1]
    rf = rs .* f
    (conv1d(rf, getindex.(g⃗, 1), dr; fft) + conv1d(rf, getindex.(g⃗, 2), dr; fft) ./ rs) ./ rs
end
