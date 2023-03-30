using FFTW

function conv1d_direct(f::Vector{<:Real}, g::Vector{<:Real}, dz::Number=1)
    result = zero(f)
    for i in 1:length(f)
        result[i] = sum(f .* circshift(g, i - 1))
    end
    dz * result
end

function conv1d_fft(f::Vector{<:Real}, g::Vector{<:Real}, dz::Number=1)
    dz * irfft(rfft(f) .* rfft(g), length(f))
end

function conv1d(f::Vector{<:Real}, g::Vector{<:Real}, dz::Number=1; fft::Bool=true)
    fft ? conv1d_fft(f, g, dz) : conv1d_direct(f, g, dz)
end

function conv1d(f::Vector{<:Real}, v⃗::Vector{Vector{T}} where T<:Real, dz::Number=1; fft::Bool=true)
    result = [similar(v⃗[i]) for i in keys(v⃗)]
    for i in keys(v⃗[1])
        setindex!.(result, conv1d(f, getindex.(v⃗, i), dz; fft), i)
    end
    result
end

conv1d(v⃗::Vector{Vector{T}} where T<:Real, g::Vector{<:Real}, dz::Number=1; fft::Bool=true) = conv1d(g, v⃗, dz; fft)

function convdot_func(conv::Function)
    function (v⃗, w⃗)
        result = zeros(size(v⃗))
        for i in keys(v⃗[1])
            result .+= conv(getindex.(v⃗, i), getindex.(w⃗, i))
        end
        result
    end
end
