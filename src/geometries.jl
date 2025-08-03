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
coordinates(geom::AbstractGeometry) = error("To be implemented by concrete geometries")

"""
    integrate_func(geom::AbstractGeometry)

Return the integration function of the geometry `geom`.
"""
integrate_func(geom::AbstractGeometry) = error("To be implemented by concrete geometries")

"""
    conv_func(geom::AbstractGeometry)

Return the convolution function of the geometry `geom`.
"""
conv_func(geom::AbstractGeometry) = error("To be implemented by concrete geometries")

"""
    ensurepadding!(geom::AbstractGeometry, pad::Real)

Ensure that the geometry `geom` has at least a padding `pad` at the boundaries.
"""
ensurepadding!(geom::AbstractGeometry, pad::Real) = nothing

"""
    boundarymask(geom::AbstractGeometry)

Return bool array which is `true` in regions that are controlled by the boundary conditions.
"""
boundarymask(geom::AbstractGeometry) = falses(size(coordinates(geom)))

"""
    applyboundary!(a::AbstractArray, geom::AbstractGeometry, mask=boundarymask(geom))

Apply boundary conditions of geometry `geom` to `a`.
"""
applyboundary!(a::AbstractArray, geom::AbstractGeometry, mask=boundarymask(geom)) = a

function volume(geom::AbstractGeometry)
    a = zero(coordinates(geom))
    fill!(a, 1)
    a[boundarymask(geom)] .= 0
    integrate_func(geom)(a)
end

"""
    PlanarGeometry(L::Real, dz::Real; boundary=:periodic, fftconv=true)

Construct a planar coordinate system with length `L`, discretization `dz` and boundary conditions `boundary` (one of `:periodic`, `:walls`).
All quantities are assumed to depend only on the direction ``z`` and to be integrated out over the lateral directions ``x`` and ``y``.

`fftconv` determines if convolutions are evaluated in Fourier space.
"""
struct PlanarGeometry{T} <: AbstractGeometry{T}
    L::T
    zs::Vector{T}
    dz::T
    boundary::Symbol
    fftconv::Bool
    function PlanarGeometry{T}(L::T, dz::T; boundary=:periodic, fftconv=true) where {T<:Real}
        boundaries = [:periodic, :walls]
        boundary ∈ boundaries || throw(ArgumentError("boundary must be ∈ $(boundaries)"))
        zs = T.(dz/2:dz:L-dz/2)
        isinteger(1 / dz) && isinteger(L / dz) || throw(ArgumentError("dz must comply with the unit length and L"))
        new(L, zs, dz, boundary, fftconv)
    end
end

PlanarGeometry(L::T, dz::T; kwargs...) where {T<:Real} = PlanarGeometry{T}(L, dz; kwargs...)
PlanarGeometry(L::Real, dz::Real; kwargs...) = PlanarGeometry(promote(L, dz)...; kwargs...)

coordinates(geom::PlanarGeometry) = geom.zs

function integrate_func(geom::PlanarGeometry)
    f -> geom.dz * sum(f)
end

function conv_func(geom::PlanarGeometry)
    zs = copy(geom.zs)
    fft = geom.fftconv
    convplan = fft ? plan_conv1d_fft(zs) : nothing
    (f, g) -> conv1d(f, g, geom.dz; fft, convplan)
end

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

boundarymask(geom::PlanarGeometry) = geom.zs .< 0 .|| geom.zs .> geom.L

function applyboundary!(a::AbstractVector, geom::PlanarGeometry, mask=boundarymask(geom))
    if geom.boundary == :walls
        a[mask] .= [zero(eltype(a))]
    end
    a
end

"""
    SphericalGeometry(R::Real, dr::Real, Rsolute::Real=1; boundary=:walls, fftconv=true)

Construct a spherical coordinate system with maximum radius `R+Rsolute` and discretization `dr` around a solute of radius `Rsolute` with boundary conditions `boundary` (one of `:walls`).
All quantities are assumed to depend only on the radial distance ``r`` and to be integrated out over the solid angle ``\\Omega``.

`fftconv` determines if convolutions are evaluated in Fourier space.
"""
struct SphericalGeometry{T} <: AbstractGeometry{T}
    R::T
    Rsolute::T
    rs::Vector{T}
    dr::T
    boundary::Symbol
    fftconv::Bool
    function SphericalGeometry{T}(R::T, dr::T, Rsolute::T=1; boundary=:walls, fftconv=true) where {T<:Real}
        Rsolute >= 1 || throw(ArgumentError("Rsolute must be ≥ 1"))
        boundaries = [:walls]
        boundary ∈ boundaries || throw(ArgumentError("boundary must be ∈ $(boundaries)"))
        rs = T.(Rsolute:dr:R+Rsolute)
        Rsolute + 1 ∈ rs && R + Rsolute ∈ rs || throw(ArgumentError("dr must comply with the unit length and R"))
        new(R, Rsolute, rs, dr, boundary, fftconv)
    end
end

SphericalGeometry(R::T, dr::T, Rsolute::T; kwargs...) where {T<:Real} = SphericalGeometry{T}(R, dr, Rsolute; kwargs...)
SphericalGeometry(R::Real, dr::Real, Rsolute::Real; kwargs...) = SphericalGeometry(promote(R, dr, Rsolute)...; kwargs...)

coordinates(geom::SphericalGeometry) = geom.rs

function integrate_func(geom::SphericalGeometry)
    rs = copy(geom.rs)
    rssquared = rs .* rs
    f -> 4π * geom.dr * sum(f .* rssquared)
end

function conv_func(geom::SphericalGeometry)
    rs = copy(geom.rs)
    fft = geom.fftconv
    convplan = fft ? plan_conv1d_fft(rs) : nothing
    (f, g) -> convradial(f, g, rs; fft, convplan)
end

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

boundarymask(geom::SphericalGeometry) = geom.rs .< geom.Rsolute .|| geom.rs .> geom.Rsolute + geom.R

function applyboundary!(a::AbstractVector, geom::SphericalGeometry, mask=boundarymask(geom))
    a[mask] .= [zero(eltype(a))]
    a
end
