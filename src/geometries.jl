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
    bcmask(geom::AbstractGeometry)

Return bool array with `true` in regions of boundary conditions.
"""
bcmask(geom::AbstractGeometry) = falses(size(similar(geom)))

"""
    applybc!(a::Array, geom::AbstractGeometry)

Apply boundary conditions of geometry `geom` to `a`.
"""
applybc!(a::Array, geom::AbstractGeometry) = a

"""
    similar(geom::AbstractGeometry)

Return an array with a shape that conforms with `geom`.
"""
similar(geom::AbstractGeometry) = error("To be implemented by concrete geometries")

"""
    plot_profile(geom::AbstractGeometry, a::Array)

Plot the one-body quantity `a` in the given geometry `geom`.
"""
plot_profile(geom::AbstractGeometry, a::Array) = error("To be implemented by concrete geometries")

"""
    PlanarGeometry(L::Number, dz::Rational; bc=:periodic, bcpad::Rational=1, fftconv=true)

Construct a planar coordinate system with length `L` and discretization `dz` with boundary conditions `bc` (one of `:periodic`, `:walls`) and padding `bcpad`.
All quantities are assumed to depend only on the direction ``z`` and to be integrated out over the lateral directions ``x`` and ``y``.
`fftconv` determines if convolutions are evaluated in Fourier space.
"""
struct PlanarGeometry <: AbstractGeometry
    zs::Vector
    bc::Symbol
    bcpad::Number
    integrate::Function
    conv::Function
    function PlanarGeometry(L::Number, dz::Rational; bc=:periodic, bcpad::Number=1, fftconv=true)
        @assert bc ∈ [:periodic, :walls]
        if bc == :periodic
            println("Warning: setting bcpad=0 for bc=:periodic")
            bcpad = 0
        end
        zs = collect(-bcpad:dz:L+bcpad)
        integrate = (f) -> dz * sum(f)
        rfftP = fftconv ? plan_rfft(zs) : nothing
        irfftP = fftconv ? plan_irfft(rfft(zs), length(zs)) : nothing
        conv = (f, g) -> conv1d(f, g, dz; fft=fftconv, rfftP, irfftP)
        new(zs, bc, bcpad, integrate, conv)
    end
end

similar(geom::PlanarGeometry) = convert(Vector{Float64}, similar(geom.zs))

plot_profile(geom::PlanarGeometry, a::Array) = scatter(x=geom.zs, y=a)

function bcmask(geom::PlanarGeometry)
    if geom.bc == :walls
        return geom.zs .< 0 .|| geom.zs .> geom.zs[end] - geom.bcpad
    end
    falses(size(similar(geom)))
end

function applybc!(a::Vector, geom::PlanarGeometry)
    if geom.bc == :walls
        a[bcmask(geom)] .= [zero(a[1])]
    end
    a
end

"""
    SphericalGeometry(Rmax::Number, dr::Rational; Rsolute=true, fftconv=true)

Construct a spherical coordinate system with maximum radius `Rmax+Rsolute` and discretization `dr` around a solute of radius `Rsolute`.
All quantities are assumed to depend only on the radial distance ``r`` and to be integrated out over the solid angle ``\\Omega``.
`fftconv` determines if convolutions are evaluated in Fourier space.
"""
struct SphericalGeometry <: AbstractGeometry
    rs::Vector
    Rsolute::Number
    bcpad::Number
    integrate::Function
    conv::Function
    function SphericalGeometry(Rmax::Number, dr::Rational; Rsolute::Number=1, bcpad::Number=1, fftconv=true)
        @assert Rsolute >= 1
        rs = collect(Rsolute-bcpad:dr:Rmax+Rsolute+bcpad)
        integrate = (f) -> 4π * dr * sum(f .* rs .* rs)
        rfftP = fftconv ? plan_rfft(rs) : nothing
        irfftP = fftconv ? plan_irfft(rfft(rs), length(rs)) : nothing
        conv = (f, g) -> convradial(f, g, rs; fft=fftconv, rfftP, irfftP)
        new(rs, Rsolute, bcpad, integrate, conv)
    end
end

similar(geom::SphericalGeometry) = convert(Vector{Float64}, similar(geom.rs))

plot_profile(geom::SphericalGeometry, a::Array) = scatter(x=geom.rs, y=a)

bcmask(geom::SphericalGeometry) = geom.rs .< geom.Rsolute .|| geom.rs .> geom.rs[end] - geom.bcpad

function applybc!(a::Vector, geom::SphericalGeometry)
    a[bcmask(geom)] .= zero(a[1])
    a
end
