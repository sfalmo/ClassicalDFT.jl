function fill_lindep!(s, v⃗, R)
    s[0] .= s[2] ./ (4π * R^2)
    s[1] .= s[2] ./ (4π * R)
    v⃗[1] .= v⃗[2] ./ (4π * R)
    s, v⃗
end

"""
    weight_functions_projected(zs::AbstractVector{<:Real}, dz::Real, R::Real=0.5)

Construct the projected scalar and vectorial weight functions for the uniaxial grid `zs` with discretization interval `dz` and particle radius `R`.
"""
function weight_functions_projected(zs::AbstractVector{<:Real}, dz::Real=zs[2]-zs[1], R::Real=0.5)
    isinteger(R / dz) || @warn "non-optimal grid spacing $dz for R=$R"
    zs = zs .- zs[1]
    zs[end] >= 2 * R || throw(ArgumentError("zs is not large enough to construct weight functions with R=$R"))
    ω̄ = Dict{Int,Vector{eltype(zs)}}()
    ω̄⃗ = Dict{Int,Vector{SVector{1,eltype(zs)}}}()
    ω̄_funcs = Dict(
        2 => z -> 2π * R * heaviside(R - z),
        3 => z -> π * (R^2 - z^2) * heaviside(R - z)
    )
    ω̄⃗_funcs = Dict(
        2 => z -> [2π * z * heaviside(R - z)]
    )
    for a in keys(ω̄_funcs)
        ω̄[a] = ω̄_funcs[a].(zs)
        ω̄[a][2:end] += reverse(ω̄[a])[1:end-1]
    end
    for a in keys(ω̄⃗_funcs)
        ω̄⃗[a] = ω̄⃗_funcs[a].(zs)
        ω̄⃗[a][2:end] -= reverse(ω̄⃗[a])[1:end-1]
    end
    ω̄[0] = similar(ω̄[2])
    ω̄[1] = similar(ω̄[2])
    ω̄⃗[1] = similar(ω̄⃗[2])
    fill_lindep!(ω̄, ω̄⃗, R)
    return ω̄, ω̄⃗
end

"""
    weight_functions_Fourier(k⃗s::AbstractArray{<:SVector}, R::Real=0.5; p_lanczos::Real=1)

Construct the scalar and vectorial weight functions in Fourier space for the given ``\\vec{k}``-coordinate mesh `k⃗s` and particle radius `R`.
"""
function weight_functions_Fourier(k⃗s::A⃗, R::Real=0.5; p_lanczos::Real=1) where {D,T<:Real,Vec<:SVector{D,T},A⃗<:AbstractArray{Vec}}
    k⃗max = reduce((k⃗1, k⃗2) -> max.(abs.(k⃗1), abs.(k⃗2)), k⃗s)
    lanczos = [prod(sinc.(k⃗ ./ k⃗max)) .^ p_lanczos for k⃗ in k⃗s]
    ks = norm.(k⃗s)
    ω̃ = Dict{Int,typeof(ks)}()
    iω̃⃗ = Dict{Int,A⃗}()
    ω̃[2] = 4π * R^2 .* sinc.(2 * R .* ks) .* lanczos
    ω̃[3] = -2/π * R^2 .* cosc.(2 * R .* ks) ./ ks .* lanczos
    ω̃[3][1] = 4π * R^3 / 3
    iω̃⃗[2] = 2π * k⃗s .* ω̃[3]
    ω̃[0] = similar(ω̃[2])
    ω̃[1] = similar(ω̃[2])
    iω̃⃗[1] = similar(iω̃⃗[2])
    fill_lindep!(ω̃, iω̃⃗, R)
    return ω̃, iω̃⃗
end

"""
    weight_functions_radial(rs::AbstractVector{<:Real}, dr::Real, R::Real=0.5; weight_construction=:from_Fourier, kwargs...)

Construct the scalar and vectorial weight functions for the given radial grid `rs` with discretization interval `dr` and particle radius `R`.
`weight_construction` can be:
  - `:from_projected`: return the radially symmetric weight functions `ω, ω⃗` constructed from a backtransform of `ω̃, iω̃⃗`, which in turn is obtained from `ω̄, ω̄⃗` using the projection-slice theorem.
  - `:from_Fourier`: return the radially symmetric weight functions `ω, ω⃗` constructed from a backtransform of `ω̃, iω̃⃗` evaluated analytically in Fourier space.

`kwargs` are forwarded to the low-level functions [`weight_functions_projected`](@ref) or [`weight_functions_Fourier`](@ref) which evaluate the weight functions.
"""
function weight_functions_radial(rs::AbstractVector{<:Real}, dr::Real=rs[2]-rs[1], R::Real=0.5; weight_construction=:from_Fourier, kwargs...)
    isinteger(R / dr) || @warn "non-optimal grid spacing $dr for R=$R"
    allowed_weight_constructions = [:from_projected, :from_Fourier]
    weight_construction ∈ allowed_weight_constructions || throw(ArgumentError("weight_construction must be ∈ $allowed_weight_constructions"))
    rs[end] >= R || throw(ArgumentError("rs is not large enough to construct weight functions with R=$R"))
    ω̃ = Dict{Int,Vector{eltype(rs)}}()
    iω̃⃗ = Dict{Int,Vector{SVector{1,eltype(rs)}}}()
    ks = collect(ks_axes(SphericalGeometry, rs))
    if weight_construction == :from_projected
        zs = vcat(rs, rs .+ rs[end] .+ dr)
        ω̄, ω̄⃗ = weight_functions_projected(zs, R; kwargs...)
        for a in keys(ω̄)
            ω̃[a] = real(rfft(ω̄[a])) * dr
        end
        for a in keys(ω̄⃗)
            iω̃⃗[a] = reinterpret(eltype(valtype(iω̃⃗)), real(im * rfft(reinterpret(eltype(rs), ω̄⃗[a])))) * dr
        end
    end
    if weight_construction == :from_Fourier
        k⃗s = collect(reinterpret(SVector{1,eltype(ks)}, ks))
        ω̃, iω̃⃗ = weight_functions_Fourier(k⃗s, R; kwargs...)
    end
    ω = Dict{Int,Vector{eltype(rs)}}()
    ω⃗ = Dict{Int,Vector{SVector{1,eltype(rs)}}}()
    for a in keys(ω̃)
        ω[a] = ifft(SphericalGeometry, ω̃[a], rs)
    end
    for a in keys(iω̃⃗)
        ω⃗[a] = ifft(SphericalGeometry, iω̃⃗[a], rs)
    end
    return ω, ω⃗
end

function weight_functions_Cartesian(rs_axes::NTuple{D,<:AbstractVector{T}}, R::Real=0.5; kwargs...) where {D,T<:Real}
    all([rs_axes[d][end] >= R for d in 1:D]) || throw(ArgumentError("the system is not large enough to construct weight functions with R=$R"))
    k⃗s = collect(k⃗s_mesh(CartesianGeometry{D}, rs_axes))
    ω̃, iω̃⃗ = weight_functions_Fourier(k⃗s, R; kwargs...)
    ω = typeof(ω̃)()
    ω⃗ = typeof(iω̃⃗)()
    dr = prod([rs_axes[d][2] - rs_axes[d][1] for d in 1:D])
    for a in keys(ω̃)
        ω[a] = ifft(CartesianGeometry{D}, map(s -> complex(s, 0), ω̃[a]), length(rs_axes[1])) ./ dr
    end
    for a in keys(iω̃⃗)
        ω⃗[a] = ifft(CartesianGeometry{D}, map(v -> complex.(0, v), iω̃⃗[a]), length(rs_axes[1])) ./ dr
    end
    return ω, ω⃗
end

"""
Class of FMT weights for use in [`FMTFunctional`](@ref)s.
"""
struct FMTWeights{T<:Real,Geom<:AbstractGeometry{T},Tuple1,Tuple2,A<:AbstractArray{T},S,A⃗<:AbstractArray{<:SVector{S,T}}}
    geom::Geom
    σ::T  # size of hard particle
    ω::Dict{Int,A}  # scalar weigth functions
    ω⃗::Dict{Int,A⃗}  # vectorial weight functions
    linindep_keys_scalar::Tuple1  # keys of linearly independent scalar weight functions
    linindep_keys_vectorial::Tuple2  # keys of linearly independent vectorial weight functions
    δn_δρ::Dict{Int,A}  # functional derivatives of scalar weighted densities
    δn⃗_δρ::Dict{Int,A⃗}  # functional derivatives of vectorial weighted densities
end

function FMTWeights(geom::AbstractGeometry, σ::Real, args...)
    # Convenience wrapper to force type promotion of σ.
    # This avoids having to specify the type parameters in each of the specialized constructors below.
    FMTWeights(geom, floattype(geom)(σ), args...)
end

function FMTWeights(geom::CartesianGeometry{1}; σ::Real=1)
    # The following function constructs the Percus weights.
    # Note that the 1D Percus functional also follows the formal structure of FMT.
    σ = floattype(geom)(σ)
    R = σ / 2
    xs = geom.rs_axes[1] .- geom.rs_axes[1][1] # correct possible offset
    dx = geom.dr⃗[1]
    # The Dirac distribution in ω[0] is scary, so be on the safe side
    isinteger(R / dx) || throw(ArgumentError("R must be divisible by dx"))
    ω = Dict{Int,Vector{floattype(geom)}}()
    ω⃗ = Dict{Int,Vector{SVector{1,floattype(geom)}}}()
    # We adapt to the index conventions of usual FMT functionals and use ω[3] as the "volume" weight and ω[0] as the "surface" weight
    # This allows reusing the definition of Φ1(n, n⃗) = -n[0] * log(1 - n[3])
    ω_funcs = Dict(
        0 => x -> 0.5 * dirac(R - x, dx),
        3 => x -> heaviside(R - x)
    )
    for a in keys(ω_funcs)
        ω[a] = ω_funcs[a].(xs)
        ω[a][2:end] += reverse(ω[a])[1:end-1]
    end
    linindep_keys_scalar = (0, 3)
    linindep_keys_vectorial = ()
    δn_δρ = deepcopy(ω)
    δn⃗_δρ = typeof(ω⃗)()
    FMTWeights(geom, σ, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
end

function FMTWeights(geom::CartesianGeometry{3}; σ::Real=1, kwargs...)
    ω, ω⃗ = weight_functions_Cartesian(coordinate_axes(geom), σ / 2; kwargs...)
    linindep_keys_scalar = (2, 3)
    linindep_keys_vectorial = (2)
    δn_δρ = deepcopy(ω)
    δn⃗_δρ = deepcopy(ω⃗)
    FMTWeights(geom, σ, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
end

function FMTWeights(geom::PlanarGeometry; σ::Real=1, kwargs...)
    ω, ω⃗ = weight_functions_projected(geom.zs, geom.dz, σ / 2)
    linindep_keys_scalar = (2, 3)
    linindep_keys_vectorial = (2)
    δn_δρ = deepcopy(ω)
    δn⃗_δρ = deepcopy(ω⃗)
    map!(-, values(δn⃗_δρ))
    FMTWeights(geom, σ, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
end

function FMTWeights(geom::SphericalShellGeometry; σ::Real=1, kwargs...)
    ω, ω⃗ = weight_functions_projected(geom.rs, geom.dr, σ / 2; kwargs...)
    linindep_keys_scalar = (2, 3)
    linindep_keys_vectorial = (2)
    δn_δρ = deepcopy(ω)
    δn⃗_δρ = deepcopy(ω⃗)
    map!(-, values(δn⃗_δρ))
    FMTWeights(geom, σ, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
end

function FMTWeights(geom::SphericalGeometry; σ::Real=1, weight_construction=:from_Fourier, kwargs...)
    weight_constructions = [:from_Fourier, :from_projected]
    weight_construction ∈ weight_constructions || throw(ArgumentError("weight_construction must be ∈ $weight_constructions"))
    ω, ω⃗ = weight_functions_radial(geom.rs, geom.dr, σ / 2; weight_construction, kwargs...)
    linindep_keys_scalar = (2, 3)
    linindep_keys_vectorial = (2)
    δn_δρ = deepcopy(ω)
    δn⃗_δρ = deepcopy(ω⃗)
    map!(-, values(δn⃗_δρ))
    FMTWeights(geom, σ, ω, ω⃗, linindep_keys_scalar, linindep_keys_vectorial, δn_δρ, δn⃗_δρ)
end

geometry(weights::FMTWeights) = weights.geom

function weighted_densities!(n::Dict, n⃗::Dict, weights::FMTWeights, conv!::Function, ρ::AbstractArray; epssafe=eps(100 * one(floattype(geometry(weights)))))
    ω = weights.ω
    ω⃗ = weights.ω⃗
    for a in weights.linindep_keys_scalar
        conv!(n[a], ρ, ω[a])
    end
    for a in weights.linindep_keys_vectorial
        conv!(n⃗[a], ρ, ω⃗[a])
    end
    clamp!(n[3], epssafe, 1 - epssafe) # avoid invalid values in log or in fraction
    fill_lindep!(n, n⃗, weights)
    n, n⃗
end

function weighted_densities(weights::FMTWeights, conv::Function, ρ::AbstractArray; epssafe=eps(100 * one(floattype(geometry(weights)))))
    ω = weights.ω
    ω⃗ = weights.ω⃗
    n = typeof(ω)()
    n⃗ = typeof(ω⃗)()
    for a in keys(weights.ω)
        n[a] = conv(ρ, ω[a])
    end
    for a in keys(weights.ω⃗)
        n⃗[a] = conv(ρ, ω⃗[a])
    end
    n[3] = clamp.(n[3], epssafe, 1 - epssafe) # avoid invalid values in log or in fraction
    n, n⃗
end

# Make exception for Percus weights in 1D
fill_lindep!(s, v⃗, weights::FMTWeights{<:Real,<:AbstractGeometry{<:Real,1}}) = s, v⃗

fill_lindep!(s, v⃗, weights::FMTWeights) = fill_lindep!(s, v⃗, weights.σ / 2)

"""
Class of functionals that describe hard-core systems with fundamental measure theory (FMT).

The excess free energy possesses the general form
```math
\\beta F_\\mathrm{exc}[\\rho] = \\int \\mathrm{d}\\vec{r} \\Phi(\\{n_\\alpha(\\vec{r})\\})
```
with (scalar and vectorial) weighted densities ``n_\\alpha(\\vec{r}) = (\\omega_\\alpha * \\rho)(\\vec{r})`` that are obtained from convolutions of the density profile ``\\rho(\\vec{r})`` with appropriate weight functions ``\\{\\omega_\\alpha(\\vec{r})\\}``.

For constructing specific kinds of well-known FMT functionals, see also [Fundamental measure theory (FMT) functionals](@ref).
"""
struct FMTFunctional{T<:Real,Geom<:AbstractGeometry{T},Kind,Weights<:FMTWeights{T,Geom}} <: AbstractFunctional{T,Geom}
    geom::Geom
    σ::T
    weights::Weights
    function FMTFunctional{T,Geom,Kind}(geom::Geom; σ::Real=1, kwargs...) where {T<:Real,Geom<:AbstractGeometry{T},Kind}
        ensure_padding!(geom, σ)
        weights = FMTWeights(geom; σ, kwargs...)
        new{T,Geom,Kind,typeof(weights)}(geom, σ, weights)
    end
end

function Fexc_func(functional::FMTFunctional)
    weights = functional.weights
    conv! = conv!_func(geometry(functional))
    integrate = integrate_func(geometry(functional))
    n = deepcopy(weights.ω)
    n⃗ = deepcopy(weights.ω⃗)
    Φ = zeros(coordinate_size(geometry(functional)))
    function Fexc(ρ::AbstractArray, T::Real=1.0)
        weighted_densities!(n, n⃗, weights, conv!, ρ)
        Φ!(Φ, functional, n, n⃗)
        T * integrate(Φ)
    end
end

function c1!_func(functional::FMTFunctional)
    weights = functional.weights
    conv! = conv!_func(geometry(functional))
    δn_δρ = weights.δn_δρ
    δn⃗_δρ = weights.δn⃗_δρ
    n = deepcopy(weights.ω)
    n⃗ = deepcopy(weights.ω⃗)
    ∂Φ_∂n = deepcopy(n)
    ∂Φ_∂n⃗ = deepcopy(n⃗)
    conv_result = zeros(coordinate_size(geometry(functional)))
    function c1!(result::AbstractArray, ρ::AbstractArray, T::Real=1.0)
        result .= 0
        weighted_densities!(n, n⃗, weights, conv!, ρ)
        dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional, n, n⃗)
        for a in keys(∂Φ_∂n)
            conv!(conv_result, ∂Φ_∂n[a], δn_δρ[a])
            result .-= conv_result
        end
        for a in keys(∂Φ_∂n⃗)
            conv!(conv_result, ∂Φ_∂n⃗[a], δn⃗_δρ[a])
            result .-= conv_result
        end
        result
    end
end

function c1_func(functional::FMTFunctional)
    weights = functional.weights
    conv = conv_func(geometry(functional))
    δn_δρ = weights.δn_δρ
    δn⃗_δρ = weights.δn⃗_δρ
    n = deepcopy(weights.ω)
    n⃗ = deepcopy(weights.ω⃗)
    ∂Φ_∂n = deepcopy(n)
    ∂Φ_∂n⃗ = deepcopy(n⃗)
    function c1(ρ::AbstractArray, T::Real=1.0)
        result = zero(ρ)
        n, n⃗ = weighted_densities(weights, conv, ρ)
        ∂Φ_∂n, ∂Φ_∂n⃗ = dΦ(functional, n, n⃗)
        for a in keys(∂Φ_∂n)
            result = result - conv(∂Φ_∂n[a], δn_δρ[a])
        end
        for a in keys(∂Φ_∂n⃗)
            result = result - conv(∂Φ_∂n⃗[a], δn⃗_δρ[a])
        end
        result
    end
end

const PercusFunctional{T<:Real,Geom<:AbstractGeometry{T,1}} = FMTFunctional{T,Geom,:Percus}

"""
    PercusFunctional(geom::AbstractGeometry{<:Real,1}; σ::Real=1)

Construct the Percus functional [J. K. Percus, [J. Stat. Phys. **15**, 505](https://doi.org/10.1007/BF01020803) (1976)] for hard rods with size `σ` in the one-dimensional geometry `geom`.
"""
PercusFunctional(geom::Geom; σ::Real=1, kwargs...) where {T<:Real,Geom<:AbstractGeometry{T,1}} = PercusFunctional{T,Geom}(geom; σ, kwargs...)

function Φ!(Φ, functional::PercusFunctional, n, n⃗)
    @. Φ = -n[0] * log(1 - n[3])
end

function dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::PercusFunctional, n, n⃗)
    @. ∂Φ_∂n[0] = -log(1 - n[3])
    @. ∂Φ_∂n[3] = n[0] / (1 - n[3])
end

const RosenfeldFunctional{T<:Real,Geom<:AbstractGeometry{T,3}} = FMTFunctional{T,Geom,:Rosenfeld}

"""
    RosenfeldFunctional(geom::AbstractGeometry{<:Real,3}; σ::Real=1)

Construct the Rosenfeld FMT functional [Y. Rosenfeld, [Phys. Rev. Lett. **63**, 980](https://doi.org/10.1103/PhysRevLett.63.980) (1989)] for hard spheres with diameter `σ` in the geometry `geom`.
Note that the current implementation fixes a sign error [S. Phan et al., [Phys. Rev. E **48**, 618](https://doi.org/10.1103/PhysRevE.48.618) (1993)] in one of the terms of ``\\Phi(\\{n_\\alpha(\\vec{r})\\})`` in the original publication.
"""
RosenfeldFunctional(geom::Geom; σ::Real=1, kwargs...) where {T<:Real,Geom<:AbstractGeometry{T,3}} = RosenfeldFunctional{T,Geom}(geom; σ, kwargs...)

function Φ!(Φ, functional::RosenfeldFunctional, n, n⃗)
    @. Φ = -n[0] * log(1 - n[3]) +
           (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
           (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) / (24π * (1 - n[3])^2)
end

function dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::RosenfeldFunctional, n, n⃗)
    @. ∂Φ_∂n[0] = -log(1 - n[3])
    @. ∂Φ_∂n[1] = n[2] / (1 - n[3])
    @. ∂Φ_∂n[2] = n[1] / (1 - n[3]) +
                  (n[2]^2 - n⃗[2] ⋅ n⃗[2]) / (8π * (1 - n[3])^2)
    @. ∂Φ_∂n[3] = n[0] / (1 - n[3]) +
                  (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3])^2 +
                  (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) / (12π * (1 - n[3])^3)
    @. ∂Φ_∂n⃗[1] = -n⃗[2] / (1 - n[3])
    @. ∂Φ_∂n⃗[2] = -n⃗[1] / (1 - n[3]) -
                   n[2] * n⃗[2] / (4π * (1 - n[3])^2)
end

function dΦ(functional::RosenfeldFunctional, n, n⃗)
    typeof(n)(
        0 => .-log.(1 .- n[3]),
        1 => n[2] ./ (1 .- n[3]),
        2 => n[1] ./ (1 .- n[3]) .+
             (n[2] .^ 2 .- n⃗[2] .⋅ n⃗[2]) ./ (8π .* (1 .- n[3]) .^ 2),
        3 => n[0] ./ (1 .- n[3]) .+
             (n[1] .* n[2] .- n⃗[1] .⋅ n⃗[2]) ./ (1 .- n[3]) .^ 2 .+
             (n[2] .^ 3 .- 3 .* n[2] .* n⃗[2] .⋅ n⃗[2]) ./ (12π .* (1 .- n[3]) .^ 3)
    ),
    typeof(n⃗)(
        1 => .-n⃗[2] ./ (1 .- n[3]),
        2 => .-n⃗[1] ./ (1 .- n[3]) .-
             n[2] .* n⃗[2] ./ (4π .* (1 .- n[3]) .^ 2)
    )
end

const WhiteBearFunctional{T<:Real,Geom<:AbstractGeometry{T,3}} = FMTFunctional{T,Geom,:WhiteBear}

"""
    WhiteBearFunctional(geom::AbstractGeometry{<:Real,3}; σ::Real=1)

Construct the White Bear FMT functional [R. Roth et. al., [J. Phys. Condens. Matter **14**, 12063](https://doi.org/10.1088/0953-8984/14/46/313) (2002)] for hard spheres with diameter `σ` in the geometry `geom`.
"""
WhiteBearFunctional(geom::Geom; σ::Real=1, kwargs...) where {T<:Real,Geom<:AbstractGeometry{T,3}} = WhiteBearFunctional{T,Geom}(geom; σ, kwargs...)

function Φ!(Φ, functional::WhiteBearFunctional, n, n⃗)
    @. Φ = -n[0] * log(1 - n[3]) +
           (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
           (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) * (n[3] + (1 - n[3])^2 * log(1 - n[3])) / (36π * n[3]^2 * (1 - n[3])^2)
end

function dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::WhiteBearFunctional, n, n⃗)
    @. ∂Φ_∂n[0] = -log(1 - n[3])
    @. ∂Φ_∂n[1] = n[2] / (1 - n[3])
    @. ∂Φ_∂n[2] = n[1] / (1 - n[3]) +
                  (n[2]^2 - n⃗[2] ⋅ n⃗[2]) * (n[3] + (1 - n[3])^2 * log(1 - n[3])) / (12π * n[3]^2 * (1 - n[3])^2)
    @. ∂Φ_∂n[3] = n[0] / (1 - n[3]) +
                  (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3])^2 -
                  (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) * (2(1 - n[3])^3 * log(1 - n[3]) + n[3] * (2 - 5n[3] + n[3]^2)) / (36π * n[3]^3 * (1 - n[3])^3)
    @. ∂Φ_∂n⃗[1] = -n⃗[2] / (1 - n[3])
    @. ∂Φ_∂n⃗[2] = -n⃗[1] / (1 - n[3]) -
                   n[2] * n⃗[2] * (n[3] + (1 - n[3])^2 * log(1 - n[3])) / (6π * n[3]^2 * (1 - n[3])^2)
end

const WhiteBearMkIIFunctional{T<:Real,Geom<:AbstractGeometry{T,3}} = FMTFunctional{T,Geom,:WhiteBearMkII}

"""
    WhiteBearMkIIFunctional(geom::AbstractGeometry{<:Real,3}; σ::Real=1)

Construct the White Bear MkII FMT functional [H. Hansen-Goos and R. Roth, [J. Phys. Condens. Matter **18**, 8413](https://doi.org/10.1088/0953-8984/18/37/002) (2006)] for hard spheres with diameter `σ` in the geometry `geom`.
"""
WhiteBearMkIIFunctional(geom::Geom; σ::Real=1, kwargs...) where {T<:Real,Geom<:AbstractGeometry{T,3}} = WhiteBearMkIIFunctional{T,Geom}(geom; σ, kwargs...)

f2WBII(n3, logresult) = @. (2 * n3 - n3^2 + 2 * (1 - n3) * logresult) / n3
df2WBII_dn3(n3, logresult) = @. -(n3 * (2 + n3) + 2 * logresult) / n3^2

f3WBII(n3, logresult) = @. (2 * n3 - 3 * n3^2 + 2 * n3^3 + 2 * (1 - n3)^2 * logresult) / n3^2
df3WBII_dn3(n3, logresult) = @. -2 * (1 - n3) * (n3 * (2 + n3) + 2 * logresult) / n3^3

function Φ!(Φ, functional::WhiteBearMkIIFunctional, n, n⃗)
    logresult = @. log(1 - n[3])
    @. Φ = -n[0] * logresult +
           (1 + f2WBII(n[3], logresult) / 3) * (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
           (1 - f3WBII(n[3], logresult) / 3) * (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) / (24π * (1 - n[3])^2)
end

function dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::WhiteBearMkIIFunctional, n, n⃗)
    logresult = @. log(1 - n[3])
    @. ∂Φ_∂n[0] = -logresult
    @. ∂Φ_∂n[1] = (1 + f2WBII(n[3], logresult) / 3) * n[2] / (1 - n[3])
    @. ∂Φ_∂n[2] = (1 + f2WBII(n[3], logresult) / 3) * n[1] / (1 - n[3]) +
                  (1 - f3WBII(n[3], logresult) / 3) * (n[2]^2 - n⃗[2] ⋅ n⃗[2]) / (8π * (1 - n[3])^2)
    @. ∂Φ_∂n[3] = n[0] / (1 - n[3]) +
                  (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) * (df2WBII_dn3(n[3], logresult) / 3 + (1 + f2WBII(n[3], logresult) / 3) / (1 - n[3])) / (1 - n[3]) +
                  (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) * (-df3WBII_dn3(n[3], logresult) / 3 + 2(1 - f3WBII(n[3], logresult) / 3) / (1 - n[3])) / (24π * (1 - n[3])^2)
    @. ∂Φ_∂n⃗[1] = -(1 + f2WBII(n[3], logresult) / 3) * n⃗[2] / (1 - n[3])
    @. ∂Φ_∂n⃗[2] = -(1 + f2WBII(n[3], logresult) / 3) * n⃗[1] / (1 - n[3]) -
                   (1 - f3WBII(n[3], logresult) / 3) * n[2] * n⃗[2] / (4π * (1 - n[3])^2)
end
