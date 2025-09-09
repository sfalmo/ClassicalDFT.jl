"""
    floattype(geom::AbstractGeometry)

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

Return the coordinate grid of `geom`.
"""
coordinates(geom::AbstractGeometry)

"""
    coordinate_labels(geom::AbstractGeometry)

Return an array with the coordinate labels of `geom`.
"""
coordinate_labels(geom::AbstractGeometry)

"""
    integrate_func(geom::AbstractGeometry)

Return the integration function of the geometry `geom`.
"""
integrate_func(geom::AbstractGeometry)

"""
    conv_func(geom::AbstractGeometry; kwargs...)

Return the convolution function of the geometry `geom`.

Geometry-specific settings can be given in `kwargs`.
"""
conv_func(geom::AbstractGeometry; kwargs...)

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

Return the volume of the system with geometry `geom`, thereby excluding regions within the boundary as determined by [`isboundary`](@ref).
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
    For reduced geometries in 3D, refer to [`PlanarGeometry`](@ref), [`SphericalGeometry`](@ref), or [`SphericalShellGeometry`](@ref).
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

coordinate_labels(geom::OneDimensionalGeometry) = ["x"]

function integrate_func(geom::OneDimensionalGeometry)
    f -> geom.dx * sum(f)
end

function conv_func(geom::OneDimensionalGeometry; mode=:fft)
    xs = copy(geom.xs)
    convplan = mode == :fft ? Convplan(xs) : nothing
    (f, g) -> conv1d(f, g, geom.dx; mode, convplan)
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
All quantities are assumed to depend only on the coordinate ``z`` and to be translationally invariant along the lateral directions ``x`` and ``y``.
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

coordinates(geom::PlanarGeometry) = geom.zs

coordinate_labels(geom::PlanarGeometry) = ["z"]

function integrate_func(geom::PlanarGeometry)
    f -> geom.dz * sum(f)
end

function conv_func(geom::PlanarGeometry; mode=:fft)
    zs = copy(geom.zs)
    convplan = mode == :fft ? Convplan(zs) : nothing
    (f, g) -> conv1d(f, g, geom.dz; mode, convplan)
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
    SphericalGeometry(R::Real, dr::Real; boundary=:wall)

Construct a spherical three-dimensional coordinate system from the origin to the outer radius `R` with discretization `dr` and boundary conditions `boundary` (one of `:wall`).
All quantities are assumed to depend only on the radial coordinate ``r``.
"""
struct SphericalGeometry{T} <: AbstractGeometry{T}
    R::T
    rs::Vector{T}
    dr::T
    boundary::Symbol
    function SphericalGeometry(R::Real, dr::Real, boundary=:wall)
        R, dr = promote(R, dr)
        boundaries = [:wall]
        boundary ∈ boundaries || throw(ArgumentError("boundary must be ∈ $(boundaries)"))
        rs = typeof(R).(dr/2:dr:R)
        isinteger(1 / dr) && isinteger(R / dr) || throw(ArgumentError("dr must comply with the unit length and R"))
        new{typeof(R)}(R, rs, dr, boundary)
    end
end

"""
    SphericalShellGeometry(R_inner::Real, R_outer::Real, dr::Real; boundary=:walls)

Construct a spherical three-dimensional coordinate system around a solute in a shell between inner radius `R_inner` and outer radius `R_outer` with discretization `dr` and boundary conditions `boundary` (one of `:walls`).
All quantities are assumed to depend only on the radial coordinate ``r``.
"""
struct SphericalShellGeometry{T} <: AbstractGeometry{T}
    R_inner::T
    R_outer::T
    rs::Vector{T}
    dr::T
    boundary::Symbol
    function SphericalShellGeometry(R_inner::Real, R_outer::Real, dr::Real; boundary=:walls)
        R_inner, R_outer, dr = promote(R_inner, R_outer, dr)
        boundaries = [:walls]
        boundary ∈ boundaries || throw(ArgumentError("boundary must be ∈ $(boundaries)"))
        rs = typeof(R_inner).(R_inner+dr/2:dr:R_outer)
        isinteger(1 / dr) || throw(ArgumentError("dr must comply with the unit length"))
        new{typeof(R_inner)}(R_inner, R_outer, rs, dr, boundary)
    end
end

coordinates(geom::Union{<:SphericalGeometry,<:SphericalShellGeometry}) = geom.rs

coordinate_labels(geom::Union{<:SphericalGeometry,<:SphericalShellGeometry}) = ["r"]

function integrate_func(geom::Union{<:SphericalGeometry,<:SphericalShellGeometry})
    rs = copy(geom.rs)
    rssquared = rs .* rs
    f -> 4π * geom.dr * sum(f .* rssquared)
end

isboundary(geom::SphericalGeometry, r::Real) = r > geom.R

isboundary(geom::SphericalShellGeometry, r::Real) = r < geom.R_inner || r > geom.R_outer

function conv_func(geom::SphericalGeometry; _...)
    rs = copy(geom.rs)
    # TODO: convplan
    (f, g) -> conv_spherical(f, g, rs)
end

function conv_func(geom::SphericalShellGeometry; mode=:fft)
    rs = copy(geom.rs)
    convplan = mode == :fft ? Convplan(rs) : nothing
    (f, g) -> conv_spherical_shell(f, g, rs; mode, convplan)
end

function ensure_padding!(geom::SphericalGeometry, pad::Real)
    if geom.rs[end] - geom.R >= 2 * pad
        return
    end
    dr = geom.dr
    empty!(geom.rs)
    append!(geom.rs, dr/2:dr:geom.R+2*pad)
end

function ensure_padding!(geom::SphericalShellGeometry, pad::Real)
    pad <= geom.R_inner || throw(ArgumentError("pad must be ≤ R_inner"))
    if geom.R_inner - geom.rs[begin] >= pad
        return
    end
    dr = geom.dr
    empty!(geom.rs)
    append!(geom.rs, -pad+geom.R_inner+dr/2:dr:geom.R_outer+pad)
end

const ThreeDimensionalGeometries{T<:Real} = Union{<:PlanarGeometry{T},<:SphericalShellGeometry{T},<:SphericalShellGeometry{T}}

total_dims(geom::ThreeDimensionalGeometries) = 3
