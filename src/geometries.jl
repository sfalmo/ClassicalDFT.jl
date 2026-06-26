"""
    floattype(::Type{<:AbstractGeometry})
    floattype(geom::AbstractGeometry)

Return the type used for floating-point data and calculations.
"""
floattype(::Type{<:AbstractGeometry{T}}) where {T<:Real} = T
floattype(geom::AbstractGeometry) = floattype(typeof(geom))

"""
    total_dims(::Type{<:AbstractGeometry})
    total_dims(geom::AbstractGeometry)

Return the number of dimensions of the underlying geometry.
"""
total_dims(::Type{<:AbstractGeometry{T,D}}) where {T<:Real,D} = D
total_dims(geom::AbstractGeometry) = total_dims(typeof(geom))

function init_array(f::Real, geom::AbstractGeometry)
    fill(floattype(geom)(f), coordinate_size(geom))
end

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
The iterator will visit every coordinate `r⃗` in the system (including those within the boundary regions).

If only the size of the mesh is required, use [`coordinate_size`](@ref).
To obtain the individual coordinate axes, which make up the components of the mesh, see [`coordinate_axes`](@ref).
"""
function coordinate_mesh(geom::AbstractGeometry{T}) where {T}
    rs_axes = coordinate_axes(geom)
    Iterators.map(SVector{length(rs_axes),T}, Iterators.product(rs_axes...))
end

"""
    coordinate_labels(::Type{<:AbstractGeometry})

Return a tuple with the coordinate labels of the given geometry type.
"""
coordinate_labels(::Type{<:AbstractGeometry})
coordinate_labels(geom::AbstractGeometry) = coordinate_labels(typeof(geom))

"""
    volume_element(geom::AbstractGeometry)

Return the volume element of the geometry `geom`, which may be a constant number or a one-body field consistent with the coordinate mesh.
"""
volume_element(geom::AbstractGeometry)

"""
    integrate_func(geom::AbstractGeometry; with_boundary=true)

Return the integration function of the geometry `geom`, which may exclude the boundary regions depending on `with_boundary`.
"""
function integrate_func(geom::AbstractGeometry; with_boundary=true)
    dV = volume_element(geom)
    buffer = zeros(coordinate_size(geom))
    function integrate(fs)
        buffer .= fs .* dV
        sum(geom, buffer; with_boundary)
    end
end

integrate(geom::AbstractGeometry, fs; kwargs...) = integrate_func(geom; kwargs...)(fs)

"""
    conv!_func(geom::AbstractGeometry; kwargs...)

Return the convolution function of the geometry `geom`.

Geometry-specific settings can be given in `kwargs`.
"""
conv!_func(geom::AbstractGeometry; kwargs...)

"""
    isboundary(geom::AbstractGeometry, r⃗)

Check if the coordinate `r⃗` is within a region controlled by the boundary conditions of the geometry `geom`.
"""
isboundary(geom::AbstractGeometry, r⃗) = false

"""
    ensure_padding!(geom::AbstractGeometry, pad::Real)

Ensure that the geometry `geom` has at least a padding `pad` at the boundaries.
If there is already sufficient padding, do nothing.
"""
ensure_padding!(geom::AbstractGeometry, pad::Real) = nothing

"""
    set_boundary!(ρ::AbstractArray, geom::AbstractGeometry)
    set_boundary!(a::AbstractArray, geom::AbstractGeometry, value::Real)
    set_boundary!(boundary_func::Function, a::AbstractArray, geom::AbstractGeometry)

Set elements of the density profile `ρ` according to the boundary conditions of geometry `geom` if only those two arguments are provided.

To set all elements of some array `a` to the same value, provide the desired `value` as the third argument.
For more fine-grained control, a function `boundary_func` can be provided as the first argument, which sets elements of `a` according to this function, which should map from a coordinate `r⃗` within the boundary to a desired value.
"""
set_boundary!(ρ::AbstractArray, geom::AbstractGeometry)

function set_boundary!(boundary_func::F, a::AbstractArray, geom::AbstractGeometry) where {F<:Function}
    for (r⃗, i) in zip(coordinate_mesh(geom), eachindex(a))
        if isboundary(geom, r⃗)
            a[i] = boundary_func(r⃗)
        end
    end
end

set_boundary!(a::AbstractArray, geom::AbstractGeometry, value::Real) = set_boundary!(r⃗ -> value, a, geom)

"""
    sum(geom::AbstractGeometry, a::AbstractArray; with_boundary=true)

Sum all elements of `a` geometry `geom` and optionally exclude regions with are in the boundary depending on `with_boundary`.
"""
function sum(geom::AbstractGeometry, a::AbstractArray; with_boundary=true)
    mapreduce((r⃗, ai) -> !with_boundary && isboundary(geom, r⃗) ? zero(eltype(a)) : ai, +, coordinate_mesh(geom), a; init=zero(eltype(a)))
end

"""
    volume(geom::AbstractGeometry; with_boundary=false)

Return the volume of the system with geometry `geom`, thereby potentially excluding regions within the boundary as determined by [`isboundary`](@ref).
"""
function volume(geom::AbstractGeometry; with_boundary=false)
    a = ones(floattype(geom), coordinate_size(geom))
    integrate(geom, a; with_boundary)
end

"""
    CartesianGeometry{D}(L⃗, dr⃗; boundary=:periodic)
    CartesianGeometry{D}(L⃗::SVector{D,<:Real}, dr⃗::SVector{D,<:Real}; boundary::NTuple{D,Symbol}=:periodic)

Construct a `D`-dimensional Cartesian coordinate system with box size `L⃗`, discretization `dr⃗` and boundary conditions `boundary` (if `D` is `1`, one of `:periodic`, `:bulk`, `:walls`, otherwise one of `:periodic`, `:walls`).
Scalar arguments are interpreted to apply equally for each Cartesian axis.

!!! note
    For reduced geometries in 3D, refer to [`PlanarGeometry`](@ref), [`SphericalGeometry`](@ref), or [`SphericalShellGeometry`](@ref).
"""
struct CartesianGeometry{D,T<:Real} <: AbstractGeometry{T,D}
    L⃗::SVector{D,T}
    dr⃗::SVector{D,T}
    rs_axes::NTuple{D,Vector{T}}
    boundary::NTuple{D,Symbol}
    function CartesianGeometry{D}(L⃗::SVector{D,<:Real}, dr⃗::SVector{D,<:Real}; boundary::NTuple{D,Symbol}=:periodic) where {D}
        L⃗, dr⃗ = promote(L⃗, dr⃗)
        allowed_boundaries = D == 1 ? [:periodic, :bulk, :walls] : [:periodic, :walls]
        all([boundary[d] ∈ allowed_boundaries for d in 1:D]) || throw(ArgumentError("elements of boundary must be ∈ $allowed_boundaries"))
        all([isinteger(1 / dr⃗[d]) && isinteger(L⃗[d] / dr⃗[d]) for d in 1:D]) || throw(ArgumentError("dr⃗ must comply with the unit length and L⃗"))
        rs_axes = tuple((dr⃗[d]/2:dr⃗[d]:L⃗[d] for d in 1:D)...)
        new{D,eltype(L⃗)}(L⃗, dr⃗, rs_axes, boundary)
    end
end

function CartesianGeometry{D}(L⃗, dr⃗; boundary=:periodic) where {D}
    if L⃗ isa Real
        L⃗ = fill(L⃗, D)
    end
    if dr⃗ isa Real
        dr⃗ = fill(dr⃗, D)
    end
    if boundary isa Symbol
        boundary = fill(boundary, D)
    end
    length(L⃗) == D && length(dr⃗) == D && length(boundary) == D || throw(ArgumentError("one of L⃗, dr⃗ or boundary has length != $D"))
    CartesianGeometry{D}(SVector{D}(L⃗), SVector{D}(dr⃗); boundary=NTuple{D,Symbol}(boundary))
end

coordinate_axes(geom::CartesianGeometry) = geom.rs_axes

coordinate_labels(::Type{<:CartesianGeometry{1}}) = ("x",)
coordinate_labels(::Type{<:CartesianGeometry{2}}) = ("x", "y")
coordinate_labels(::Type{<:CartesianGeometry{3}}) = ("x", "y", "z")

volume_element(geom::CartesianGeometry) = prod(geom.dr⃗)

function conv!_func(geom::CartesianGeometry{1}; mode=:fft)
    dx = geom.dr⃗[1]
    convplan = mode == :fft ? Convplan(geom.rs_axes[1]) : nothing
    (result, fs, gs) -> conv!(result, CartesianGeometry{1}, fs, gs, dx; mode, convplan)
end

function conv!_func(geom::Geom; plan_fft_flags=FFTW.ESTIMATE) where {D,T,Geom<:CartesianGeometry{D,T}}
    dr = prod(geom.dr⃗)
    r⃗s = collect(coordinate_mesh(geom))
    convplan_vector = Convplan(r⃗s; plan_fft_flags)
    convplan_scalar = Convplan(similar(r⃗s, T); plan_fft_flags)
    (result, fs, gs) -> conv!(result, Geom, fs, gs, dr; convplan_scalar, convplan_vector)
end

isboundary(geom::CartesianGeometry{D}, r⃗::SVector{D}) where {D} = any(r⃗ .< 0) || any(r⃗ .> geom.L⃗)

function set_boundary!(ρ::AbstractArray, geom::CartesianGeometry{1})
    if geom.boundary[1] == :bulk
        pad = geom.rs_axes[1][end] + geom.dr⃗[1] / 2 - geom.L⃗[1]
        firstvalidindex = round(Int, pad / geom.dr⃗[1])
        lastvalidindex = round(Int, (geom.L⃗[1] + pad) / geom.dr⃗[1])
        leftvalue = ρ[firstvalidindex]
        rightvalue = ρ[lastvalidindex]
        set_boundary!(r⃗ -> r⃗[1] < 0 ? leftvalue : rightvalue, ρ, geom)
    end
    if geom.boundary[1] == :walls
        set_boundary!(ρ, geom, zero(eltype(ρ)))
    end
end

function set_boundary!(ρ::AbstractArray, geom::CartesianGeometry{D}) where {D}
    walls_dims = findall(==(:walls), geom.boundary)
    if !isempty(walls_dims)
        set_boundary!(ρ, geom) do r⃗
            for d in walls_dims
                if r⃗[d] < 0 || r⃗[d] > geom.L⃗[d]
                    return zero(eltype(ρ))
                end
            end
        end
    end
end

function ensure_padding!(geom::CartesianGeometry{D}, pad::Real) where {D}
    for d in 1:D
        if abs(geom.rs_axes[d][1]) >= pad || geom.boundary[d] == :periodic
            continue
        end
        empty!(geom.rs_axes[d])
        append!(geom.rs_axes[d], -pad+geom.dr⃗[d]/2:geom.dr⃗[d]:geom.L⃗[d]+pad)
    end
end

"""
    PlanarGeometry(L::Real, dz::Real; boundary=:periodic)

Construct a planar three-dimensional coordinate system with length `L`, discretization `dz` and boundary conditions `boundary` (one of `:periodic`, `:bulk`, `:walls`).
All quantities are assumed to depend only on the coordinate ``z`` and to be translationally invariant along the lateral directions ``x`` and ``y``.
"""
struct PlanarGeometry{T<:Real} <: AbstractGeometry{T,3}
    L::T
    dz::T
    zs::Vector{T}
    boundary::Symbol
    function PlanarGeometry(L::Real, dz::Real; boundary=:periodic)
        L, dz = promote(L, dz)
        allowed_boundaries = [:periodic, :bulk, :walls]
        boundary ∈ allowed_boundaries || throw(ArgumentError("boundary must be ∈ $allowed_boundaries"))
        isinteger(1 / dz) && isinteger(L / dz) || throw(ArgumentError("dz must comply with the unit length and L"))
        zs = dz/2:dz:L
        new{typeof(L)}(L, dz, zs, boundary)
    end
end

coordinate_axes(geom::PlanarGeometry) = (geom.zs,)

coordinate_labels(::Type{<:PlanarGeometry}) = ("z",)

volume_element(geom::PlanarGeometry) = geom.dz

function conv!_func(geom::PlanarGeometry; mode=:fft)
    dz = geom.dz
    convplan = mode == :fft ? Convplan(geom.zs) : nothing
    (result, fs, gs) -> conv!(result, CartesianGeometry{1}, fs, gs, dz; mode, convplan)
end

isboundary(geom::PlanarGeometry, r⃗::SVector{1}) = r⃗[1] < 0 || r⃗[1] > geom.L

function set_boundary!(ρ::AbstractArray, geom::PlanarGeometry)
    if geom.boundary == :bulk
        pad = geom.zs[end] + geom.dz/2 - geom.L
        firstvalidindex = round(Int, pad / geom.dz)
        lastvalidindex = round(Int, (geom.L + pad) / geom.dz)
        leftvalue = ρ[firstvalidindex]
        rightvalue = ρ[lastvalidindex]
        set_boundary!(r⃗ -> r⃗[1] < 0 ? leftvalue : rightvalue, ρ, geom)
    end
    if geom.boundary == :walls
        set_boundary!(ρ, geom, zero(eltype(ρ)))
    end
end

function ensure_padding!(geom::PlanarGeometry, pad::Real)
    if abs(geom.zs[1]) >= pad || geom.boundary == :periodic
        return
    end
    dz = geom.dz
    empty!(geom.zs)
    append!(geom.zs, -pad+dz/2:dz:geom.L+pad)
end

"""
    SphericalGeometry(R::Real, dr::Real; boundary=:bulk)

Construct a spherical three-dimensional coordinate system from the origin to the outer radius `R` with discretization `dr` and boundary conditions `boundary` (one of `:bulk`, `:wall`).
All quantities are assumed to depend only on the radial coordinate ``r``.
"""
struct SphericalGeometry{T<:Real} <: AbstractGeometry{T,3}
    R::T
    dr::T
    rs::Vector{T}
    boundary::Symbol
    function SphericalGeometry(R::Real, dr::Real; boundary=:bulk)
        R, dr = promote(R, dr)
        allowed_boundaries = [:bulk, :wall]
        boundary ∈ allowed_boundaries || throw(ArgumentError("boundary must be ∈ $allowed_boundaries"))
        isinteger(1 / dr) && isinteger(R / dr) || throw(ArgumentError("dr must comply with the unit length and R"))
        rs = dr/2:dr:R
        new{typeof(R)}(R, dr, rs, boundary)
    end
end

"""
    SphericalShellGeometry(R_inner::Real, R_outer::Real, dr::Real; boundary=:bulk)

Construct a spherical three-dimensional coordinate system around a solute in a shell between inner radius `R_inner` and outer radius `R_outer` with discretization `dr` and boundary conditions `boundary` (one of `:bulk`, `:walls`).
All quantities are assumed to depend only on the radial coordinate ``r``.
"""
struct SphericalShellGeometry{T<:Real} <: AbstractGeometry{T,3}
    R_inner::T
    R_outer::T
    dr::T
    rs::Vector{T}
    boundary::Symbol
    function SphericalShellGeometry(R_inner::Real, R_outer::Real, dr::Real; boundary=:bulk)
        R_inner, R_outer, dr = promote(R_inner, R_outer, dr)
        allowed_boundaries = [:bulk, :walls]
        boundary ∈ allowed_boundaries || throw(ArgumentError("boundary must be ∈ $allowed_boundaries"))
        isinteger(1 / dr) || throw(ArgumentError("dr must comply with the unit length"))
        rs = R_inner+dr/2:dr:R_outer
        new{typeof(R_inner)}(R_inner, R_outer, dr, rs, boundary)
    end
end

coordinate_axes(geom::Union{<:SphericalGeometry,<:SphericalShellGeometry}) = (geom.rs,)

coordinate_labels(::Type{<:Union{<:SphericalGeometry,<:SphericalShellGeometry}}) = ("r",)

volume_element(geom::Union{<:SphericalGeometry,<:SphericalShellGeometry}) = 4π * geom.dr * geom.rs .^ 2

isboundary(geom::SphericalGeometry, r⃗::SVector{1}) = r⃗[1] > geom.R

isboundary(geom::SphericalShellGeometry, r⃗::SVector{1}) = r⃗[1] < geom.R_inner || r⃗[1] > geom.R_outer

function set_boundary!(ρ::AbstractArray, geom::SphericalGeometry)
    if geom.boundary == :bulk
        pad = 0.5 * (geom.rs[end] + geom.dr/2 - geom.R)
        lastvalidindex = round(Int, geom.R / geom.dr)
        outervalue = ρ[lastvalidindex]
        set_boundary!(r⃗ -> r⃗[1] < geom.R + pad ? outervalue : zero(eltype(ρ)), ρ, geom)
    end
    if geom.boundary == :wall
        set_boundary!(ρ, geom, zero(eltype(ρ)))
    end
end

function set_boundary!(ρ::AbstractArray, geom::SphericalShellGeometry)
    if geom.boundary == :bulk
        pad = 0.5 * (geom.rs[end] + geom.dr/2 - geom.R_outer)
        firstvalidindex = round(Int, (geom.R_inner - geom.rs[1] - geom.dr/2) / geom.dr)
        lastvalidindex = round(Int, (geom.R_outer - geom.rs[1] - geom.dr/2) / geom.dr)
        innervalue = ρ[firstvalidindex]
        outervalue = ρ[lastvalidindex]
        set_boundary!(ρ, geom) do r⃗
            if r⃗[1] < geom.R_inner
                return innervalue
            else
                return r⃗[1] < geom.R_outer + pad ? outervalue : zero(eltype(ρ))
            end
        end
    end
    if geom.boundary == :walls
        set_boundary!(ρ, geom, zero(eltype(ρ)))
    end
end

function conv!_func(geom::SphericalGeometry)
    rs = geom.rs
    # TODO: convplan
    (result, fs, gs) -> conv!(result, SphericalGeometry, fs, gs, rs)
end

function conv!_func(geom::SphericalShellGeometry; mode=:fft)
    rs = geom.rs
    convplan = mode == :fft ? Convplan(geom.rs[1] < geom.dr ? vcat(-reverse(rs), rs) : rs) : nothing
    (result, fs, gs) -> conv!(result, SphericalShellGeometry, fs, gs, rs; mode, convplan)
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
    if geom.rs[end] - geom.R_outer >= 2 * pad
        return
    end
    dr = geom.dr
    empty!(geom.rs)
    append!(geom.rs, max(geom.R_inner-pad, 0)+dr/2:dr:geom.R_outer+2*pad)
end
