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
    zs::AbstractArray
    integrate::Function
    conv::Function
    function PlanarGeometry(L::Number, dz::Rational; usefft=true)
        if numerator(dz) != 1
            ArgumentError("Please use a fraction of 1 for dz (e.g. 1//100)")
        end
        zs = float(collect(dz//2:dz:L-dz//2))
        conv = usefft ? (f, g) -> conv1d_fft(f, g, dz) : (f, g) -> conv1d_direct(f, g, dz)
        integrate(f) = dz * sum(f)
        new(zs, integrate, conv)
    end
end

similar(geom::PlanarGeometry) = similar(geom.zs)

ρ_plot(geom::PlanarGeometry, ρ::AbstractArray) = scatter(x=geom.zs, y=ρ)
