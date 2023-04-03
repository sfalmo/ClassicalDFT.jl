using FFTW

function centraldifference(f::Vector{<:Real}, dx::Number=1)
    fdiff = diff(f)
    dx * [fdiff[1], 0.5(fdiff[2:end].+fdiff[1:end-1])..., fdiff[end]]
end

function conv1d_direct(f::Vector{<:Real}, g::Vector{<:Real}, dx::Number=1)
    result = zero(f)
    for i in 1:length(f)
        result[i] = sum(f .* circshift(g, i - 1))
    end
    dx * result
end

function conv1d_fft(f::Vector{<:Real}, g::Vector{<:Real}, dx::Number=1)
    result = dx * irfft(rfft(f) .* rfft(g), length(f))
    resmax = maximum(abs.(result))
    replace!(x -> abs(x) < eps(10*resmax) ? 0 : x, result)
end

function conv1d(f::Vector{<:Real}, g::Vector{<:Real}, dx::Number=1; fft::Bool=true)
    fft ? conv1d_fft(f, g, dx) : conv1d_direct(f, g, dx)
end

function conv1d(f::Vector{<:Real}, v⃗::Vector{Vector{T}} where T<:Real, dx::Number=1; fft::Bool=true)
    result = [similar(v⃗[i]) for i in keys(v⃗)]
    for i in keys(v⃗[1])
        setindex!.(result, conv1d(f, getindex.(v⃗, i), dx; fft), i)
    end
    result
end

conv1d(v⃗::Vector{Vector{T}} where T<:Real, g::Vector{<:Real}, dx::Number=1; fft::Bool=true) = conv1d(g, v⃗, dx; fft)

function convdot_func(conv::Function)
    function (v⃗, w⃗)
        result = zeros(size(v⃗))
        for i in keys(v⃗[1])
            result .+= conv(getindex.(v⃗, i), getindex.(w⃗, i))
        end
        result
    end
end
