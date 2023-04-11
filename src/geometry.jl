import Base: similar, zero

function zero(geom::AbstractGeometry)
    a = similar(geom)
    fill!(a, 0)
end

function Vextinf(geom::AbstractGeometry)
    falses(length(similar(geom)))
end

function mask!(a::AbstractArray, geom::AbstractGeometry)
    a
end

"""
    PlanarGeometry(L::Number, dz::Rational, periodic=true; fftconv=true)
"""
struct PlanarGeometry <: AbstractGeometry
    zs::Vector{<:Real}
    dz::Real
    periodic::Bool
    fftconv::Bool
    function PlanarGeometry(L::Number, dz::Rational, periodic=true; fftconv=true)
        zs = collect(dz//2:dz:L-dz//2)
        new(zs, dz, periodic, fftconv)
    end
end

conv_func(geom::PlanarGeometry) = (f, g) -> conv1d(f, g, geom.dz; fft=geom.fftconv)

integrate_func(geom::PlanarGeometry) = (f) -> geom.dz * sum(f)

similar(geom::PlanarGeometry) = convert(Vector{Float64}, similar(geom.zs))

ρ_plot(geom::PlanarGeometry, ρ::AbstractArray) = scatter(x=geom.zs, y=ρ)

function Vextinf(geom::PlanarGeometry)
    result = falses(length(geom.zs))
    if !geom.periodic
        L = geom.zs[end] + geom.dz // 2
        result = geom.zs .< 1 .|| geom.zs .> L - 1
    end
    result
end

function mask!(a::AbstractArray, geom::PlanarGeometry)
    if !geom.periodic
        L = geom.zs[end] + geom.dz // 2
        a[geom.zs.<0.5.||geom.zs.>L-0.5] .= [zero(a[1])]
    end
    a
end

"""
    SphericalGeometryIntegratedOut(Rmax::Number, dr::Rational, Rsolute=true; fftconv=true)
"""
struct SphericalGeometryIntegratedOut <: AbstractGeometry
    rs::Vector{<:Real}
    dr::Real
    Rsolute::Real
    fftconv::Bool
    function SphericalGeometryIntegratedOut(Rmax::Number, dr::Rational, Rsolute::Number=1; fftconv=true)
        rs = collect(Rsolute-1:dr:Rmax+Rsolute)
        new(rs, dr, Rsolute, fftconv)
    end
end

conv_func(geom::SphericalGeometryIntegratedOut) = (f, g) -> convradial_integratedout(f, g, geom.rs; fft=geom.fftconv)

integrate_func(geom::SphericalGeometryIntegratedOut) = (f) -> 4π * geom.dr * sum(f .* geom.rs .^ 2)

similar(geom::SphericalGeometryIntegratedOut) = convert(Vector{Float64}, similar(geom.rs))

ρ_plot(geom::SphericalGeometryIntegratedOut, ρ::AbstractArray) = scatter(x=geom.rs, y=ρ)

Vextinf(geom::SphericalGeometryIntegratedOut) = geom.rs .< geom.Rsolute .|| geom.rs .> geom.rs[end] - 1

function mask!(a::Vector{<:Real}, geom::SphericalGeometryIntegratedOut)
    a[geom.rs.<geom.Rsolute-0.5.||geom.rs.>geom.rs[end]-0.5] .= [zero(a[1])]
    a
end
