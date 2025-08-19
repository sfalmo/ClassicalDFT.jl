"""
    floattype(geom)

Return the type used for floating-point data and calculations.
"""
floattype(::Type{<:AbstractGeometry{T}}) where {T} = T
floattype(geom::AbstractGeometry) = floattype(typeof(geom))

function init_array(f::AbstractArray, geom::AbstractGeometry)
    size(f) == size(coordinates(geom)) || throw(ArgumentError("array must match the coordinates of the geometry"))
    floattype(geom).(f)
end

init_array(f::Function, geom::AbstractGeometry) = floattype(geom).(f.(coordinates(geom)))

"""
    total_dims(geom::AbstractGeometry)

Return the number of dimensions of the underlying geometry.
"""
total_dims(geom::AbstractGeometry)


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
    conv_func(geom::AbstractGeometry; fft::Bool)

Return the convolution function of the geometry `geom`.

`fft` determines if convolutions are evaluated in Fourier space.
"""
conv_func(geom::AbstractGeometry; fft::Bool)

"""
    isboundary(geom::AbstractGeometry, x)

Check if the coordinate `x` is within a region controlled by the boundary conditions of the geometry `geom`.
"""
isboundary(geom::AbstractGeometry, x) = x -> false

"""
    ensure_padding!(geom::AbstractGeometry, pad::Real)

Ensure that the geometry `geom` has at least a padding `pad` at the boundaries.
"""
ensure_padding!(geom::AbstractGeometry, pad::Real) = nothing

"""
    set_boundary!(a::AbstractArray, geom::AbstractGeometry, boundary_func::Function=(x, v) -> zero(v))

Sets values of `a` within the boundary of the geometry `geom` to values as specified by `boundary_func` (which by default sets all boundary values to zero).
"""
function set_boundary!(a::AbstractArray, geom::AbstractGeometry, boundary_func::Function=(x, v) -> zero(v))
    map!((x, v) -> isboundary(geom, x) ? boundary_func(x, v) : v, a, coordinates(geom), a)
end

"""
    volume(geom::AbstractGeometry)

Return the volume of the domain, thereby excluding boundary regions.
"""
function volume(geom::AbstractGeometry)
    a = ones(floattype(geom), size(coordinates(geom)))
    set_boundary!(a, geom)
    integrate_func(geom)(a)
end

"""
    OneDimensionalGeometry(L::Real, dx::Real; boundary=:periodic)

Construct a one-dimensional coordinate system with length `L`, discretization `dx` and boundary conditions `boundary` (one of `:periodic`, `:walls`).

!!! note
    This constructs a truly one-dimensional system.
    For reduced geometries in 3D, refer to [`PlanarGeometry`](@ref) or [`SphericalShellGeometry`](@ref).
"""
struct OneDimensionalGeometry{T} <: AbstractGeometry{T}
    L::T
    xs::Vector{T}
    dx::T
    boundary::Symbol
    function OneDimensionalGeometry(L::Real, dx::Real; boundary=:periodic)
        L, dx = promote(L, dx)
        boundaries = [:periodic, :walls]
        boundary ∈ boundaries || throw(ArgumentError("boundary must be ∈ $(boundaries)"))
        xs = typeof(L).(dx/2:dx:L)
        isinteger(1 / dx) && isinteger(L / dx) || throw(ArgumentError("dx must comply with the unit length and L"))
        new{typeof(L)}(L, xs, dx, boundary)
    end
end

total_dims(geom::OneDimensionalGeometry) = 1

coordinates(geom::OneDimensionalGeometry) = geom.xs

function integrate_func(geom::OneDimensionalGeometry)
    f -> geom.dx * sum(f)
end

function conv_func(geom::OneDimensionalGeometry; fft=true)
    xs = copy(geom.xs)
    convplan = fft ? plan_conv1d_fft(xs) : nothing
    (f, g) -> conv1d(f, g, geom.dx; fft, convplan)
end

isboundary(geom::OneDimensionalGeometry, x::Real) = x < 0 || x > geom.L

function ensure_padding!(geom::OneDimensionalGeometry, pad::Real)
    if abs(geom.xs[1]) >= pad || geom.boundary == :periodic
        return
    end
    dx = geom.dx
    empty!(geom.xs)
    append!(geom.xs, -pad+dx/2:dx:geom.L+pad)
end

"""
    PlanarGeometry(L::Real, dz::Real; boundary=:periodic)

Construct a planar three-dimensional coordinate system with length `L`, discretization `dz` and boundary conditions `boundary` (one of `:periodic`, `:walls`).
All quantities are assumed to depend only on the coordinate ``z`` and to be integrated out over the lateral directions ``x`` and ``y``.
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
        zs = typeof(L).(dz/2:dz:L)
        isinteger(1 / dz) && isinteger(L / dz) || throw(ArgumentError("dz must comply with the unit length and L"))
        new{typeof(L)}(L, zs, dz, boundary)
    end
end

total_dims(geom::PlanarGeometry) = 3

coordinates(geom::PlanarGeometry) = geom.zs

function integrate_func(geom::PlanarGeometry)
    f -> geom.dz * sum(f)
end

function conv_func(geom::PlanarGeometry; fft=true)
    zs = copy(geom.zs)
    convplan = fft ? plan_conv1d_fft(zs) : nothing
    (f, g) -> conv1d(f, g, geom.dz; fft, convplan)
end

isboundary(geom::PlanarGeometry, z::Real) = z < 0 || z > geom.L

function ensure_padding!(geom::PlanarGeometry, pad::Real)
    if abs(geom.zs[1]) >= pad || geom.boundary == :periodic
        return
    end
    dz = geom.dz
    empty!(geom.zs)
    append!(geom.zs, -pad+dz/2:dz:geom.L+pad)
end

"""
    SphericalShellGeometry(R::Real, dr::Real, Rsolute::Real=1; boundary=:walls)

Construct a spherical three-dimensional coordinate system around a solute in a shell between `Rsolute` and `R+Rsolute` with discretization `dr` and boundary conditions `boundary` (one of `:walls`).
All quantities are assumed to depend only on the radial coordinate ``r`` and to be integrated out over the solid angle ``\\Omega``.
"""
struct SphericalShellGeometry{T} <: AbstractGeometry{T}
    R::T
    Rsolute::T
    rs::Vector{T}
    dr::T
    boundary::Symbol
    function SphericalShellGeometry(R::Real, dr::Real, Rsolute::Real=1; boundary=:walls)
        R, dr, Rsolute = promote(R, dr, Rsolute)
        Rsolute >= 1 || throw(ArgumentError("Rsolute must be ≥ 1"))
        boundaries = [:walls]
        boundary ∈ boundaries || throw(ArgumentError("boundary must be ∈ $(boundaries)"))
        rs = typeof(R).(Rsolute+dr/2:dr:R+Rsolute)
        isinteger(1 / dr) && isinteger(R / dr) || throw(ArgumentError("dr must comply with the unit length and R"))
        new{typeof(R)}(R, Rsolute, rs, dr, boundary)
    end
end

total_dims(geom::SphericalShellGeometry) = 3

coordinates(geom::SphericalShellGeometry) = geom.rs

function integrate_func(geom::SphericalShellGeometry)
    rs = copy(geom.rs)
    rssquared = rs .* rs
    f -> 4π * geom.dr * sum(f .* rssquared)
end

function conv_func(geom::SphericalShellGeometry; fft=true)
    rs = copy(geom.rs)
    convplan = fft ? plan_conv1d_fft(rs) : nothing
    (f, g) -> conv_spherical_shell(f, g, rs; fft, convplan)
end

isboundary(geom::SphericalShellGeometry, r::Real) = r < geom.Rsolute || r > geom.Rsolute + geom.R

function ensure_padding!(geom::SphericalShellGeometry, pad::Real)
    pad <= geom.Rsolute || throw(ArgumentError("pad must be ≤ Rsolute"))
    if geom.Rsolute - geom.rs[begin] >= pad
        return
    end
    dr = geom.dr
    empty!(geom.rs)
    append!(geom.rs, -pad+geom.Rsolute+dr/2:dr:geom.R+geom.Rsolute+pad)
end

"""
    SphericalGeometry(R::Real, dr::Real; boundary=:reflective)

Construct a spherical three-dimensional coordinate system from the origin to `R` with discretization `dr` and boundary conditions `boundary` (one of `:reflective`).
All quantities are assumed to depend only on the radial coordinate ``r``.
"""
struct SphericalGeometry{T} <: AbstractGeometry{T}
    R::T
    rs::Vector{T}
    dr::T
    boundary::Symbol
    function SphericalGeometry(R::Real, dr::Real; boundary=:reflective)
        R, dr = promote(R, dr)
        boundaries = [:reflective]
        boundary ∈ boundaries || throw(ArgumentError("boundary must be ∈ $(boundaries)"))
        rs = typeof(R).(dr/2:dr:R)
        isinteger(1 / dr) && isinteger(R / dr) || throw(ArgumentError("dr must comply with the unit length and R"))
        new{typeof(R)}(R, rs, dr, boundary)
    end
end

total_dims(geom::SphericalGeometry) = 3

coordinates(geom::SphericalGeometry) = geom.rs

function integrate_func(geom::SphericalGeometry)
    rs = copy(geom.rs)
    rssquared = rs .* rs
    f -> 4π * geom.dr * sum(f .* rssquared)
end

function conv_func(geom::SphericalGeometry; fft=true)
    rs = copy(geom.rs)
    # TODO: convplan
    (f, g) -> conv_spherical(f, g, rs)
end

isboundary(geom::SphericalGeometry, r::Real) = false

function ensure_padding!(geom::SphericalGeometry, pad::Real)
    nothing
end

const ThreeDimensionalGeometries{T<:Real} = Union{<:PlanarGeometry{T},<:SphericalShellGeometry{T},<:SphericalGeometry{T}}
