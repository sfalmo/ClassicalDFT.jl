using FFTW

function conv1d_direct(f, g, dz=1)
    result = zero(f)
    for i in 1:length(f)
        result[i] = sum(f .* circshift(g, i - 1))
    end
    dz * result
end

function conv1d_fft(f, g, dz=1)
    dz * irfft(rfft(f) .* rfft(g), length(f))
end
