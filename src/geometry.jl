import Base: similar, zero, one

function zero(geom::AbstractGeometry)
    a = similar(geom)
    fill(a, 0)
end

function one(geom::AbstractGeometry)
    a = similar(geom)
    fill(a, 0)
end

struct PlanarGeometry <: AbstractGeometry
    zs::Vector{<:Real}
    dz::Real
    fftconv::Bool
    function PlanarGeometry(L::Number, dz::Rational; fftconv=true)
        zs = float(collect(dz//2:dz:L-dz//2))
        new(zs, dz, fftconv)
    end
end

function conv_func(geom::PlanarGeometry)
    (f, g) -> conv1d(f, g, geom.dz; fft=geom.fftconv)
end

function integrate_func(geom::PlanarGeometry)
    (f) -> geom.dz * sum(f)
end

similar(geom::PlanarGeometry) = similar(geom.zs)

ρ_plot(geom::PlanarGeometry, ρ::AbstractArray) = scatter(x=geom.zs, y=ρ)
