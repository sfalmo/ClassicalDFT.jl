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
    integrate_func(geom::AbstractGeometry)

Return the convolution function of the geometry `geom`.
"""
conv_func(geom::AbstractGeometry) = error("To be implemented by concrete geometries")

"""
    ensurepadding!(geom::AbstractGeometry, pad::Number)

Ensure that the geometry `geom` has at least a padding `pad` at the boundaries.
"""
ensurepadding!(geom::AbstractGeometry, pad::Number) = nothing

"""
    boundarymask(geom::AbstractGeometry)

Return bool array which is `true` in regions that are controlled by the boundary conditions.
"""
boundarymask(geom::AbstractGeometry) = falses(size(coordinates(geom)))

"""
    applyboundary!(a::Array, geom::AbstractGeometry, mask=boundarymask(geom))

Apply boundary conditions of geometry `geom` to `a`.
"""
applyboundary!(a::Array, geom::AbstractGeometry, mask=boundarymask(geom)) = a

function volume(geom::AbstractGeometry)
    a = zero(coordinates(geom))
    fill!(a, 1)
    a[boundarymask(geom)] .= 0
    integrate_func(geom)(a)
end

"""
    plot_profile(geom::AbstractGeometry, a::Array)

Plot the one-body quantity `a` in the given geometry `geom`.
"""
plot_profile(geom::AbstractGeometry, a::Array) = scatter(x=coordinates(geom), y=a)

"""
    PlanarGeometry(L::Number, dz::Rational; boundary=:periodic, fftconv=true)

Construct a planar coordinate system with length `L` and discretization `dz` with boundary conditions `boundary` (one of `:periodic`, `:walls`).

`fftconv` determines if convolutions are evaluated in Fourier space.
All quantities are assumed to depend only on the direction ``z`` and to be integrated out over the lateral directions ``x`` and ``y``.
"""
struct PlanarGeometry <: AbstractGeometry
    L::Number
    zs::Vector
    dz::Number
    boundary::Symbol
    fftconv::Bool
    function PlanarGeometry(L::Number, dz::Rational; boundary=:periodic, fftconv=true)
        @assert boundary ∈ [:periodic, :walls]
        zs = float(collect(dz//2:dz:L-dz//2))
        @assert isinteger(1//dz) && isinteger(L//dz) "dz must comply with the unit length and L"
        new(L, zs, dz, boundary, fftconv)
    end
end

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

function ensurepadding!(geom::PlanarGeometry, pad::Number)
    if abs(geom.zs[1]) >= pad || geom.boundary == :periodic
        return
    end
    dz = geom.dz
    empty!(geom.zs)
    push!(geom.zs, (dz//2:dz:geom.L-dz//2)...)
    pushfirst!(geom.zs, (-pad+dz//2:dz:-dz//2)...)
    push!(geom.zs, ((dz//2:dz:pad-dz//2) .+ geom.L)...)
end

boundarymask(geom::PlanarGeometry) = geom.zs .< 0 .|| geom.zs .> geom.L

function applyboundary!(a::Vector, geom::PlanarGeometry, mask=boundarymask(geom))
    if geom.boundary == :walls
        a[mask] .= [zero(a[1])]
    end
    a
end

"""
    SphericalGeometry(R::Number, dr::Rational, Rsolute::Number=1; boundary=:walls, fftconv=true)

Construct a spherical coordinate system with maximum radius `R+Rsolute` and discretization `dr` around a solute of radius `Rsolute` with boundary conditions `boundary` (one of `:walls`).

`fftconv` determines if convolutions are evaluated in Fourier space.
All quantities are assumed to depend only on the radial distance ``r`` and to be integrated out over the solid angle ``\\Omega``.
"""
struct SphericalGeometry <: AbstractGeometry
    R::Number
    Rsolute::Number
    rs::Vector
    dr::Rational
    boundary::Symbol
    fftconv::Bool
    function SphericalGeometry(R::Number, dr::Rational, Rsolute::Number=1; boundary=:walls, fftconv=true)
        @assert Rsolute >= 1
        @assert boundary ∈ [:walls]
        rs = float(collect(0:dr:R)) .+ Rsolute
        @assert Rsolute + 1 ∈ rs && R + Rsolute ∈ rs "dr must comply with the unit length and R"
        new(R, Rsolute, rs, dr, boundary, fftconv)
    end
end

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

function ensurepadding!(geom::SphericalGeometry, pad::Number)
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

function applyboundary!(a::Vector, geom::SphericalGeometry, mask=boundarymask(geom))
    a[mask] .= [zero(a[1])]
    a
end
