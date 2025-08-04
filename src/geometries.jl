"""
    floattype(geom)

Return the type used for floating-point data and calculations.
"""
floattype(::Type{<:AbstractGeometry{T}}) where T = T
floattype(geom::AbstractGeometry) = floattype(typeof(geom))

"""
    coordinates(geom::AbstractGeometry)

Return an array with the coordinates of `geom`.
"""
coordinates(geom::AbstractGeometry)

"""
    integrate_func(geom::AbstractGeometry)

Return the integration function of the geometry `geom`.
"""
integrate_func(geom::AbstractGeometry)

"""
    conv_func(geom::AbstractGeometry; fft=true)

Return the convolution function of the geometry `geom`.

`fft` determines if convolutions are evaluated in Fourier space.
"""
conv_func(geom::AbstractGeometry; fft=true)

"""
    boundary(geom::AbstractGeometry, x)

Check if the coordinate `x` is within a region controlled by the boundary conditions of the geometry `geom`.
"""
boundary(geom::AbstractGeometry, x) = x -> false

"""
    ensurepadding!(geom::AbstractGeometry, pad::Real)

Ensure that the geometry `geom` has at least a padding `pad` at the boundaries.
"""
ensurepadding!(geom::AbstractGeometry, pad::Real) = nothing

function set_zero_in_boundary(geom::AbstractGeometry, a::AbstractArray)
    map!((v, x) -> boundary(geom, x) ? 0 : v, a, a, coordinates(geom))
end

"""
    volume(geom::AbstractGeometry)

Return volume of domain, thereby excluding boundary regions.
"""
function volume(geom::AbstractGeometry)
    a = map(x -> boundary(geom, x) ? zero(floattype(geom)) : one(floattype(geom)), coordinates(geom))
    integrate_func(geom)(a)
end

"""
    PlanarGeometry(L::Real, dz::Real; boundary=:periodic)

Construct a planar coordinate system with length `L`, discretization `dz` and boundary conditions `boundary` (one of `:periodic`, `:walls`).
All quantities are assumed to depend only on the direction ``z`` and to be integrated out over the lateral directions ``x`` and ``y``.
"""
struct PlanarGeometry{T} <: AbstractGeometry{T}
    L::T
    zs::Vector{T}
    dz::T
    boundary::Symbol
    function PlanarGeometry(L::Real, dz::Real; boundary=:periodic)
        L, dz = promote(L, dz)
        boundaries = [:periodic, :walls]
        boundary ∈ boundaries || throw(ArgumentError("boundary must be ∈ $(boundaries)"))
        zs = typeof(L).(dz/2:dz:L-dz/2)
        isinteger(1 / dz) && isinteger(L / dz) || throw(ArgumentError("dz must comply with the unit length and L"))
        new{typeof(L)}(L, zs, dz, boundary)
    end
end

coordinates(geom::PlanarGeometry) = geom.zs

function integrate_func(geom::PlanarGeometry)
    f -> geom.dz * sum(f)
end

function conv_func(geom::PlanarGeometry; fft=true)
    zs = copy(geom.zs)
    convplan = fft ? plan_conv1d_fft(zs) : nothing
    (f, g) -> conv1d(f, g, geom.dz; fft, convplan)
end

boundary(geom::PlanarGeometry, z::Real) = z < 0 || z > geom.L

function ensurepadding!(geom::PlanarGeometry, pad::Real)
    if abs(geom.zs[1]) >= pad || geom.boundary == :periodic
        return
    end
    dz = geom.dz
    empty!(geom.zs)
    push!(geom.zs, (dz/2:dz:geom.L-dz/2)...)
    pushfirst!(geom.zs, (-pad+dz/2:dz:-dz/2)...)
    push!(geom.zs, ((dz/2:dz:pad-dz/2) .+ geom.L)...)
end

"""
    SphericalGeometry(R::Real, dr::Real, Rsolute::Real=1; boundary=:walls)

Construct a spherical coordinate system with maximum radius `R+Rsolute` and discretization `dr` around a solute of radius `Rsolute` with boundary conditions `boundary` (one of `:walls`).
All quantities are assumed to depend only on the radial distance ``r`` and to be integrated out over the solid angle ``\\Omega``.
"""
struct SphericalGeometry{T} <: AbstractGeometry{T}
    R::T
    Rsolute::T
    rs::Vector{T}
    dr::T
    boundary::Symbol
    function SphericalGeometry(R::Real, dr::Real, Rsolute::Real=1; boundary=:walls)
        R, dr, Rsolute = promote(R, dr, Rsolute)
        Rsolute >= 1 || throw(ArgumentError("Rsolute must be ≥ 1"))
        boundaries = [:walls]
        boundary ∈ boundaries || throw(ArgumentError("boundary must be ∈ $(boundaries)"))
        rs = typeof(R).(Rsolute:dr:R+Rsolute)
        Rsolute + 1 ∈ rs && R + Rsolute ∈ rs || throw(ArgumentError("dr must comply with the unit length and R"))
        new{typeof(R)}(R, Rsolute, rs, dr, boundary)
    end
end

coordinates(geom::SphericalGeometry) = geom.rs

function integrate_func(geom::SphericalGeometry)
    rs = copy(geom.rs)
    rssquared = rs .* rs
    f -> 4π * geom.dr * sum(f .* rssquared)
end

function conv_func(geom::SphericalGeometry; fft=true)
    rs = copy(geom.rs)
    convplan = fft ? plan_conv1d_fft(rs) : nothing
    (f, g) -> convradial(f, g, rs; fft, convplan)
end

boundary(geom::SphericalGeometry, r::Real) = r < geom.Rsolute || r > geom.Rsolute + geom.R

function ensurepadding!(geom::SphericalGeometry, pad::Real)
    if abs(geom.Rsolute - geom.rs[1]) >= pad
        return
    end
    dr = geom.dr
    empty!(geom.rs)
    push!(geom.rs, ((0:dr:geom.R) .+ geom.Rsolute)...)
    pushfirst!(geom.rs, ((-pad:dr:-dr) .+ geom.Rsolute)...)
    push!(geom.rs, ((dr:dr:pad) .+ geom.Rsolute .+ geom.R)...)
end
