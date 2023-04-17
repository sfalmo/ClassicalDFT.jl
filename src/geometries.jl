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
    similar(geom::AbstractGeometry)

Return an array that has the same shape as the coordinates of `geom`.
"""
similar(geom::AbstractGeometry) = error("To be implemented by concrete geometries")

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

Apply the padding `pad` at the boundaries of the geometry `geom`.
"""
ensurepadding!(geom::AbstractGeometry, pad::Number) = nothing

"""
    boundarymask(geom::AbstractGeometry)

Return bool array with `true` in regions that are controlled by the boundary conditions.
"""
boundarymask(geom::AbstractGeometry) = falses(size(similar(geom)))

"""
    applyboundary!(a::Array, geom::AbstractGeometry)

Apply boundary conditions of geometry `geom` to `a`.
"""
applyboundary!(a::Array, geom::AbstractGeometry) = a

"""
    plot_profile(geom::AbstractGeometry, a::Array)

Plot the one-body quantity `a` in the given geometry `geom`.
"""
plot_profile(geom::AbstractGeometry, a::Array) = scatter(x=collect(1:length(a)), y=a)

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
        zs = float(collect(0:dz:L))
        @assert 1 ∈ zs && L ∈ zs "dz must comply with the unit length and L"
        new(L, zs, dz, boundary, fftconv)
    end
end

function integrate_func(geom::PlanarGeometry)
    f -> geom.dz * sum(f)
end

function conv_func(geom::PlanarGeometry)
    zs = copy(geom.zs)
    rfftP = geom.fftconv ? plan_rfft(zs) : nothing
    irfftP = geom.fftconv ? plan_irfft(rfft(zs), length(zs)) : nothing
    (f, g) -> conv1d(f, g, geom.dz; fft=geom.fftconv, rfftP, irfftP)
end

similar(geom::PlanarGeometry) = convert(Vector{Float64}, similar(geom.zs))

plot_profile(geom::PlanarGeometry, a::Array) = scatter(x=geom.zs, y=a)

function ensurepadding!(geom::PlanarGeometry, pad::Number)
    if abs(geom.zs[1]) >= pad || geom.boundary == :periodic
        return
    end
    dz = geom.dz
    empty!(geom.zs)
    push!(geom.zs, 0:dz:geom.L...)
    pushfirst!(geom.zs, -pad:dz:-dz...)
    push!(geom.zs, ((dz:dz:pad) .+ geom.L)...)
end

boundarymask(geom::PlanarGeometry) = geom.zs .< 0 .|| geom.zs .> geom.L

function applyboundary!(a::Vector, geom::PlanarGeometry)
    if geom.boundary == :walls
        a[boundarymask(geom)] .= [zero(a[1])]
    end
    a
end

"""
    SphericalGeometry(Rmax::Number, dr::Rational, Rsolute::Number=1; boundary=:walls, fftconv=true)

Construct a spherical coordinate system with maximum radius `Rmax+Rsolute` and discretization `dr` around a solute of radius `Rsolute` with boundary conditions `boundary` (one of `:walls`).
`fftconv` determines if convolutions are evaluated in Fourier space.

All quantities are assumed to depend only on the radial distance ``r`` and to be integrated out over the solid angle ``\\Omega``.
"""
struct SphericalGeometry <: AbstractGeometry
    Rmax::Number
    Rsolute::Number
    rs::Vector
    dr::Rational
    boundary::Symbol
    fftconv::Bool
    function SphericalGeometry(Rmax::Number, dr::Rational, Rsolute::Number=1; boundary=:walls, fftconv=true)
        @assert Rsolute >= 1
        @assert boundary ∈ [:walls]
        rs = float(collect(0:dr:Rmax)) .+ Rsolute
        @assert Rsolute + 1 ∈ rs && Rmax + Rsolute ∈ rs "dr must comply with the unit length and Rmax"
        new(Rmax, Rsolute, rs, dr, boundary, fftconv)
    end
end

function integrate_func(geom::SphericalGeometry)
    rs = copy(geom.rs)
    rssquared = rs .* rs
    f -> 4π * geom.dr * sum(f .* rssquared)
end

function conv_func(geom::SphericalGeometry)
    rs = copy(geom.rs)
    rfftP = geom.fftconv ? plan_rfft(rs) : nothing
    irfftP = geom.fftconv ? plan_irfft(rfft(rs), length(rs)) : nothing
    (f, g) -> convradial(f, g, rs; fft=geom.fftconv, rfftP, irfftP)
end

similar(geom::SphericalGeometry) = convert(Vector{Float64}, similar(geom.rs))

plot_profile(geom::SphericalGeometry, a::Array) = scatter(x=geom.rs, y=a)

function ensurepadding!(geom::SphericalGeometry, pad::Number)
    if abs(geom.Rsolute - geom.rs[1]) >= pad
        return
    end
    dr = geom.dr
    empty!(geom.rs)
    push!(geom.rs, ((0:dr:geom.Rmax) .+ geom.Rsolute)...)
    pushfirst!(geom.rs, ((-pad:dr:-dr) .+ geom.Rsolute)...)
    push!(geom.rs, ((dr:dr:pad) .+ geom.Rsolute .+ geom.Rmax)...)
end

boundarymask(geom::SphericalGeometry) = geom.rs .< geom.Rsolute .|| geom.rs .> geom.Rsolute + geom.Rmax

function applyboundary!(a::Vector, geom::SphericalGeometry)
    a[boundarymask(geom)] .= [zero(a[1])]
    a
end
