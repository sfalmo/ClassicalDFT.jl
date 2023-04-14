import Base: similar, zero

"""
    zero(geom::AbstractGeometry)

Return an array that conforms with `geom` and that is filled with zeros.
"""
function zero(geom::AbstractGeometry)
    a = similar(geom)
    fill!(a, 0)
end

"""
    Vextinf(geom::AbstractGeometry)

Return a boolean array which is `true` in regions of infinite external potential.
"""
function Vextinf(geom::AbstractGeometry)
    falses(length(similar(geom)))
end

"""
    mask!(a::Array, geom::AbstractGeometry)

Set `a` to zero in invalid regions.
"""
function mask!(a::Array, geom::AbstractGeometry)
    a
end

"""
    conv_func(geom::AbstractGeometry)

Return the convolution function for the geometry `geom`.
"""
conv_func(geom::AbstractGeometry) = error("Not implemented for this geometry")

"""
    integrate_func(geom::AbstractGeometry)

Return the integration function for the geometry `geom`.
"""
integrate_func(geom::AbstractGeometry) = error("Not implemented for this geometry")

"""
    similar(geom::AbstractGeometry)

Return an array with a shape that conforms with `geom`.
"""
similar(geom::AbstractGeometry) = error("Not implemented for this geometry")

"""
    plot_profile(geom::AbstractGeometry, a::Array)

Plot the one-body quantity `a` in the given geometry `geom`.
"""
plot_profile(geom::AbstractGeometry, a::Array) = error("Not implemented for this geometry")

"""
    PlanarGeometry(L::Number, dz::Rational; periodic=true, fftconv=true)

Construct a planar coordinate system with length `L` and discretization `dz` that may be `periodic`.
`fftconv` determines if convolutions are evaluated in Fourier space.
"""
struct PlanarGeometry <: AbstractGeometry
    zs::Vector
    dz::Real
    periodic::Bool
    fftconv::Bool
    function PlanarGeometry(L::Number, dz::Rational; periodic=true, fftconv=true)
        @assert numerator(dz) == 1 "dz must comply with the unit length"
        zs = collect(dz//2:dz:L-dz//2)
        new(zs, dz, periodic, fftconv)
    end
end

conv_func(geom::PlanarGeometry) = (f, g) -> conv1d(f, g, geom.dz; fft=geom.fftconv)

integrate_func(geom::PlanarGeometry) = (f) -> geom.dz * sum(f)

similar(geom::PlanarGeometry) = convert(Vector{Float64}, similar(geom.zs))

plot_profile(geom::PlanarGeometry, a::Array) = scatter(x=geom.zs, y=a)

function Vextinf(geom::PlanarGeometry)
    result = falses(length(geom.zs))
    if !geom.periodic
        L = geom.zs[end] + geom.dz // 2
        result = geom.zs .< 1 .|| geom.zs .> L - 1
    end
    result
end

function mask!(a::Vector, geom::PlanarGeometry)
    if !geom.periodic
        L = geom.zs[end] + geom.dz // 2
        a[geom.zs.<0.5.||geom.zs.>L-0.5] .= [zero(a[1])]
    end
    a
end

"""
    SphericalGeometry(Rmax::Number, dr::Rational; Rsolute=true, fftconv=true)

Constructs a spherical coordinate system with maximum radius `Rmax` and discretization `dr` around a solute of radius `Rsolute`.
`fftconv` determines if convolutions are evaluated in Fourier space.
"""
struct SphericalGeometry <: AbstractGeometry
    rs::Vector
    dr::Real
    Rsolute::Real
    fftconv::Bool
    function SphericalGeometry(Rmax::Number, dr::Rational; Rsolute::Number=1, fftconv=true)
        @assert numerator(dr) == 1 "dr must comply with the unit length"
        rs = collect(Rsolute-1:dr:Rmax+Rsolute)
        new(rs, dr, Rsolute, fftconv)
    end
end

conv_func(geom::SphericalGeometry) = (f, g) -> convradial_integratedout(f, g, geom.rs; fft=geom.fftconv)

integrate_func(geom::SphericalGeometry) = (f) -> 4π * geom.dr * sum(f .* geom.rs .^ 2)

similar(geom::SphericalGeometry) = convert(Vector{Float64}, similar(geom.rs))

plot_profile(geom::SphericalGeometry, a::Array) = scatter(x=geom.rs, y=a)

Vextinf(geom::SphericalGeometry) = geom.rs .< geom.Rsolute .|| geom.rs .> geom.rs[end] - 1

function mask!(a::Vector, geom::SphericalGeometry)
    a[geom.rs.<geom.Rsolute-0.5.||geom.rs.>geom.rs[end]-0.5] .= [zero(a[1])]
    a
end
