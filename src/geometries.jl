"""
    floattype(geom::AbstractGeometry)

Return the type used for floating-point data and calculations.
"""
floattype(::Type{<:AbstractGeometry{T}}) where {T<:Real} = T
floattype(geom::AbstractGeometry) = floattype(typeof(geom))

"""
    total_dims(geom::AbstractGeometry)

Return the number of dimensions of the underlying geometry.
"""
total_dims(::Type{<:AbstractGeometry{T,D}}) where {T<:Real,D} = D
total_dims(geom::AbstractGeometry{T,D}) where {T<:Real,D} = total_dims(typeof(geom))

function init_array(f::AbstractArray, geom::AbstractGeometry)
    size(f) == coordinate_size(geom) || throw(ArgumentError("array must match the coordinate size of the geometry"))
    floattype(geom).(f)
end

function init_array(f::Function, geom::AbstractGeometry)
    # Convenience wrapper for geometries with only one coordinate axis.
    # This handles functions which expect the single coordinate as a scalar argument (rather than as a SVector{1}).
    function f_maybe_scalar(r⃗)
        try
            result = f(r⃗)
            if result <: Real
                return result
            end
            return only(result)
        catch
            return f(only(r⃗))
        end
    end
    f_wrapped = length(coordinate_axes(geom)) == 1 ? f_maybe_scalar : f
    floattype(geom).(f_wrapped.(coordinate_mesh(geom)))
end

"""
    coordinate_axes(geom::AbstractGeometry)

Return the coordinate axes of `geom`.
"""
coordinate_axes(geom::AbstractGeometry)

"""
    coordinate_size(geom::AbstractGeometry)

Return the size of the coordinate mesh of `geom`.
"""
function coordinate_size(geom::AbstractGeometry)
    length.(coordinate_axes(geom))
end

"""
    coordinate_mesh(geom::AbstractGeometry)

Return an iterator over the coordinate mesh of `geom`.

If only the size of the mesh is required, use [`coordinate_size`](@ref).
To obtain the coordinate axes, see [`coordinate_axes`](@ref).
"""
function coordinate_mesh(geom::AbstractGeometry)
    rs_axes = coordinate_axes(geom)
    Iterators.map(SVector, Iterators.product(rs_axes...))
end

"""
    coordinate_labels(geom::AbstractGeometry)

Return a tuple with the coordinate labels of `geom`.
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
    isboundary(geom::AbstractGeometry, r⃗)

Check if the coordinate `r⃗` is within a region controlled by the boundary conditions of the geometry `geom`.
"""
isboundary(geom::AbstractGeometry, r⃗) = r⃗ -> false

"""
    ensure_padding!(geom::AbstractGeometry, pad::Real)

Ensure that the geometry `geom` has at least a padding `pad` at the boundaries.
"""
ensure_padding!(geom::AbstractGeometry, pad::Real) = nothing

"""
    set_boundary!(a::AbstractArray, geom::AbstractGeometry, boundary_func::Function=(r⃗, v) -> zero(v))

Sets values of `a` within the boundary of the geometry `geom` to values as specified by `boundary_func` (which by default sets all boundary values to zero).
"""
function set_boundary!(a::AbstractArray, geom::AbstractGeometry, boundary_func::Function=(r⃗, v) -> zero(v))
    for (r⃗, i) in zip(coordinate_mesh(geom), eachindex(a))
        if isboundary(geom, r⃗)
            a[i] = boundary_func(r⃗, a[i])
        end
    end
end

"""
    volume(geom::AbstractGeometry)

Return the volume of the system with geometry `geom`, thereby excluding regions within the boundary as determined by [`isboundary`](@ref).
"""
function volume(geom::AbstractGeometry)
    a = ones(floattype(geom), coordinate_size(geom))
    set_boundary!(a, geom)
    integrate_func(geom)(a)
end

struct CartesianGeometry{D,T} <: AbstractGeometry{T,D}
    L⃗::SVector{D,T}
    dr⃗::SVector{D,T}
    rs::NTuple{D,Vector{T}}
    boundary::NTuple{D,Symbol}
    """
        CartesianGeometry{D}(L⃗::SVector{D,<:Real}, dr⃗::SVector{D,<:Real}; boundary::Union{<:Symbol,<:AbstractVector{<:Symbol},<:NTuple{D,<:Symbol}}=:periodic)

    Construct a `D`-dimensional Cartesian coordinate system with box size `L⃗`, discretization `dr⃗` and boundary conditions `boundary`.
    If `boundary <: Symbol`, the given boundary condition applies along all axes, otherwise the elements of `boundary` are assigned to each axes individually.
    """
    function CartesianGeometry{D}(L⃗::SVector{D,<:Real}, dr⃗::SVector{D,<:Real}; boundary::Union{<:Symbol,<:AbstractVector{<:Symbol},<:NTuple{D,<:Symbol}}=:periodic) where {D}
        L⃗, dr⃗ = promote(L⃗, dr⃗)
        if boundary isa Symbol
            boundary = fill(boundary, D)
        end
        boundary = tuple(boundary...)
        length(boundary) == D || throw(ArgumentError("length(boundary) must == $D"))
        allowed_boundaries = [:periodic, :walls]
        all([boundary[d] ∈ allowed_boundaries for d in 1:D]) || throw(ArgumentError("elements of boundary must be ∈ $allowed_boundaries"))
        all([isinteger(1 / dr⃗[d]) && isinteger(L⃗[d] / dr⃗[d]) for d in 1:D]) || throw(ArgumentError("dr⃗ must comply with the unit length and L⃗"))
        rs = tuple((dr⃗[d]/2:dr⃗[d]:L⃗[d] for d in 1:D)...)
        new{D,eltype(L⃗)}(L⃗, dr⃗, rs, boundary)
    end
    """
        CartesianGeometry{D}(L⃗::AbstractVector, dr::Real; boundary=:periodic)

    Construct a `D`-dimensional Cartesian coordinate system with box size `L` and discretization `dr` along all axes.
    """
    CartesianGeometry{D}(L::Real, dr::Real; boundary=:periodic) where {D} = CartesianGeometry{D}(SVector{D}(L), SVector{D}(dr); boundary)
end

"""
    CartesianGeometry(L⃗::AbstractVector, dr⃗::AbstractVector; boundary=:periodic)

Construct a Cartesian coordinate system with box size `L⃗`, discretization `dr⃗` and boundary conditions `boundary` (one of `:periodic`, `:walls`).
The dimension is determined from `length(L⃗)`, which must match `length(dr⃗)`.

!!! note
    For reduced geometries in 3D, refer to [`PlanarGeometry`](@ref), [`SphericalGeometry`](@ref), or [`SphericalShellGeometry`](@ref).
"""
function CartesianGeometry(L⃗::AbstractVector{<:Real}, dr⃗::AbstractVector{<:Real}; boundary=:periodic)
    D = length(L⃗)
    length(L⃗) == length(dr⃗) && length(L⃗) == D || throw(ArgumentError("length(L⃗) and length(dr⃗) must be == $D"))
    CartesianGeometry{D}(SVector{D}(L⃗), SVector{D}(dr⃗); boundary)
end

"""
    CartesianGeometry(L⃗::AbstractVector, dr::Real; boundary=:periodic)

Construct a Cartesian coordinate system with box size `L⃗`, discretization `dr` along all axes and boundary conditions `boundary` (one of `:periodic`, `:walls`).
The dimension is determined from `length(L⃗)`.
"""
function CartesianGeometry(L⃗::AbstractVector{<:Real}, dr::Real; boundary=:periodic)
    D = length(L⃗)
    CartesianGeometry{D}(SVector{D}(L⃗), SVector{D}(fill(dr, D)); boundary)
end

coordinate_axes(geom::CartesianGeometry) = geom.rs

coordinate_labels(geom::CartesianGeometry{1}) = ("x",)
coordinate_labels(geom::CartesianGeometry{2}) = ("x", "y")
coordinate_labels(geom::CartesianGeometry{3}) = ("x", "y", "z")

function integrate_func(geom::CartesianGeometry)
    f -> prod(geom.dr⃗) * sum(f)
end

function conv_func(geom::CartesianGeometry)
    convplan = Convplan(coordinate_mesh(geom))
    (f, g) -> conv_nd(f, g, geom.dr⃗; convplan)
end

function conv_func(geom::CartesianGeometry{1}; mode=:fft)
    convplan = mode == :fft ? Convplan(geom.rs[1]) : nothing
    (f, g) -> conv_1d(f, g, geom.dr⃗[1]; mode, convplan)
end

isboundary(geom::CartesianGeometry{D}, r⃗::SVector{D}) where {D} = any(r⃗ .< 0) || any(r⃗ .> geom.L⃗)

function ensure_padding!(geom::CartesianGeometry{D}, pad::Real) where {D}
    for d in 1:D
        if abs(geom.rs[d][1]) >= pad || geom.boundary[d] == :periodic
            continue
        end
        empty!(geom.rs[d])
        append!(geom.rs[d], -pad+geom.dr⃗[d]/2:geom.dr⃗[d]:geom.L⃗[d]+pad)
    end
end

"""
    PlanarGeometry(L::Real, dz::Real; boundary=:periodic)

Construct a planar three-dimensional coordinate system with length `L`, discretization `dz` and boundary conditions `boundary` (one of `:periodic`, `:walls`).
All quantities are assumed to depend only on the coordinate ``z`` and to be translationally invariant along the lateral directions ``x`` and ``y``.
"""
struct PlanarGeometry{T} <: AbstractGeometry{T,3}
    L::T
    dz::T
    zs::Vector{T}
    boundary::Symbol
    function PlanarGeometry(L::Real, dz::Real; boundary=:periodic)
        L, dz = promote(L, dz)
        allowed_boundaries = [:periodic, :walls]
        boundary ∈ allowed_boundaries || throw(ArgumentError("boundary must be ∈ $allowed_boundaries"))
        isinteger(1 / dz) && isinteger(L / dz) || throw(ArgumentError("dz must comply with the unit length and L"))
        zs = dz/2:dz:L
        new{typeof(L)}(L, dz, zs, boundary)
    end
end

coordinate_axes(geom::PlanarGeometry) = (geom.zs,)

coordinate_labels(geom::PlanarGeometry) = ("z",)

function integrate_func(geom::PlanarGeometry)
    f -> geom.dz * sum(f)
end

function conv_func(geom::PlanarGeometry; mode=:fft)
    convplan = mode == :fft ? Convplan(geom.zs) : nothing
    (f, g) -> conv_1d(f, g, geom.dz; mode, convplan)
end

isboundary(geom::PlanarGeometry, r⃗::SVector{1}) = r⃗[1] < 0 || r⃗[1] > geom.L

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
struct SphericalGeometry{T} <: AbstractGeometry{T,3}
    R::T
    dr::T
    rs::Vector{T}
    boundary::Symbol
    function SphericalGeometry(R::Real, dr::Real, boundary=:wall)
        R, dr = promote(R, dr)
        allowed_boundaries = [:wall]
        boundary ∈ allowed_boundaries || throw(ArgumentError("boundary must be ∈ $allowed_boundaries"))
        isinteger(1 / dr) && isinteger(R / dr) || throw(ArgumentError("dr must comply with the unit length and R"))
        rs = dr/2:dr:R
        new{typeof(R)}(R, dr, rs, boundary)
    end
end

"""
    SphericalShellGeometry(R_inner::Real, R_outer::Real, dr::Real; boundary=:walls)

Construct a spherical three-dimensional coordinate system around a solute in a shell between inner radius `R_inner` and outer radius `R_outer` with discretization `dr` and boundary conditions `boundary` (one of `:walls`).
All quantities are assumed to depend only on the radial coordinate ``r``.
"""
struct SphericalShellGeometry{T} <: AbstractGeometry{T,3}
    R_inner::T
    R_outer::T
    dr::T
    rs::Vector{T}
    boundary::Symbol
    function SphericalShellGeometry(R_inner::Real, R_outer::Real, dr::Real; boundary=:walls)
        R_inner, R_outer, dr = promote(R_inner, R_outer, dr)
        allowed_boundaries = [:walls]
        boundary ∈ allowed_boundaries || throw(ArgumentError("boundary must be ∈ $allowed_boundaries"))
        isinteger(1 / dr) || throw(ArgumentError("dr must comply with the unit length"))
        rs = R_inner+dr/2:dr:R_outer
        new{typeof(R_inner)}(R_inner, R_outer, dr, rs, boundary)
    end
end

coordinate_axes(geom::Union{<:SphericalGeometry,<:SphericalShellGeometry}) = (geom.rs,)

coordinate_labels(geom::Union{<:SphericalGeometry,<:SphericalShellGeometry}) = ("r",)

function integrate_func(geom::Union{<:SphericalGeometry,<:SphericalShellGeometry})
    f -> 4π * geom.dr * sum(f .* geom.rs .^ 2)
end

isboundary(geom::SphericalGeometry, r⃗::SVector{1}) = r⃗[1] > geom.R

isboundary(geom::SphericalShellGeometry, r⃗::SVector{1}) = r⃗[1] < geom.R_inner || r⃗[1] > geom.R_outer

function conv_func(geom::SphericalGeometry)
    # TODO: convplan
    (f, g) -> conv_spherical(f, g, geom.rs)
end

function conv_func(geom::SphericalShellGeometry; mode=:fft)
    convplan = mode == :fft ? Convplan(geom.rs) : nothing
    (f, g) -> conv_spherical_shell(f, g, geom.rs; mode, convplan)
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
