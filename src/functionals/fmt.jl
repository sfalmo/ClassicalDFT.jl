function fill_lindep!(s, v⃗, R)
    s[0] .= s[2] ./ (4π * R^2)
    s[1] .= s[2] ./ (4π * R)
    v⃗[1] .= v⃗[2] ./ (4π * R)
    s, v⃗
end

"""
    weight_functions_projected(zs::AbstractVector{<:Real}, dz::Real, R::Real=0.5)

Construct *projected* weight functions for the uniaxial grid `zs` with discretization interval `dz` and particle radius `R`.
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

Construct weight functions in Fourier space for the given ``\\vec{k}``-coordinate mesh `k⃗s` and particle radius `R`.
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

Construct weight functions for the given radial grid `rs` with discretization interval `dr` and particle radius `R`.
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
    ω_funcs = Dict(
        0 => x -> 0.5 * dirac(R - x, dx),
        1 => x -> heaviside(R - x)
    )
    for a in keys(ω_funcs)
        ω[a] = ω_funcs[a].(xs)
        ω[a][2:end] += reverse(ω[a])[1:end-1]
    end
    linindep_keys_scalar = (0, 1)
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

function weighted_densities!(n::Dict, n⃗::Dict, weights::NTuple{Nspecies,<:FMTWeights{T}}, conv!::F, ρ::NTuple{Nspecies,<:AbstractArray}; n_buffer=deepcopy(n), n⃗_buffer=deepcopy(n⃗), epssafe=eps(100 * one(T))) where {T,Nspecies,F<:Function}
    for a in keys(n)
        fill!(n[a], zero(eltype(n[a])))
    end
    for a in keys(n⃗)
        fill!(n⃗[a], zero(eltype(n⃗[a])))
    end
    for s in 1:Nspecies
        # Using map instead of a for-loop here fixes a quirk of Enzyme when trying to use reverse mode autodiff
        map(weights[s].linindep_keys_scalar) do a
            conv!(n_buffer[a], ρ[s], weights[s].ω[a])
        end
        map(weights[s].linindep_keys_vectorial) do a
            conv!(n⃗_buffer[a], ρ[s], weights[s].ω⃗[a])
        end
        fill_lindep!(n_buffer, n⃗_buffer, weights[s])
        for a in keys(n)
            n[a] .+= n_buffer[a]
        end
        for a in keys(n⃗)
            n⃗[a] .+= n⃗_buffer[a]
        end
    end
    clamp!(n[maximum(keys(n))], epssafe, 1 - epssafe) # avoid invalid values for volume weight
    n, n⃗
end

# Make exception for Percus weights in 1D
fill_lindep!(s, v⃗, weights::FMTWeights{<:Real,<:AbstractGeometry{<:Real,1}}) = s, v⃗

fill_lindep!(s, v⃗, weights::FMTWeights) = fill_lindep!(s, v⃗, weights.σ / 2)

"""
Class of functionals that describe hard-core systems with fundamental measure theory (FMT).

The excess free energy possesses the general form
```math
\\beta F_\\mathrm{exc}[\\{\\rho_i\\}] = \\int \\mathrm{d}\\vec{r} \\Phi(\\{n_\\alpha(\\vec{r})\\})
```
with (scalar and vectorial) weighted densities ``n_\\alpha(\\vec{r}) = \\sum_i (\\omega_{\\alpha,i} * \\rho_i)(\\vec{r})`` that are obtained from convolutions of the density profiles ``\\rho_i(\\vec{r})`` with appropriate weight functions ``\\{\\omega_{\\alpha,i}(\\vec{r})\\}``.

For constructing specific kinds of well-known FMT functionals, see [`PercusFunctional`](@ref), [`RosenfeldFunctional`](@ref), [`WhiteBearFunctional`](@ref), [`WhiteBearMkIIFunctional`](@ref).
"""
struct FMTFunctional{T<:Real,Geom<:AbstractGeometry{T},Nspecies,Kind,DiffΦMode,Weights<:FMTWeights{T,Geom}} <: AbstractFunctional{T,Geom,Nspecies}
    geom::Geom
    σ::NTuple{Nspecies,T}
    weights::NTuple{Nspecies,Weights}
    function FMTFunctional{T,Geom,Nspecies,Kind,DiffΦMode}(geom, σ, weights) where {T<:Real,Geom<:AbstractGeometry{T},Nspecies,Kind,DiffΦMode}
        new{T,Geom,Nspecies,Kind,DiffΦMode,eltype(weights)}(geom, σ, weights)
    end
end

function FMTFunctional{T,Geom,Nspecies,Kind}(geom::Geom; σ=1, dΦ_mode=:analytic, kwargs...) where {T<:Real,Geom<:AbstractGeometry{T},Nspecies,Kind}
    allowed_dΦ_modes = [:analytic, :ForwardDiff]
    dΦ_mode ∈ allowed_dΦ_modes || throw(ArgumentError("dΦ_mode must be ∈ $allowed_dΦ_modes"))
    σ, = species_dependent_kwargs_to_tuples(Nspecies, 1; σ)
    ensure_padding!(geom, maximum(σ))
    weights = ntuple(s -> FMTWeights(geom; σ=σ[s], kwargs...), Val(Nspecies))
    if dΦ_mode == :ForwardDiff
        return FMTFunctional{T,Geom,Nspecies,Kind,:ForwardDiff}(geom, σ, weights)
    end
    FMTFunctional{T,Geom,Nspecies,Kind,:analytic}(geom, σ, weights)
end

dΦ_mode(::Type{<:FMTFunctional{<:Real,<:AbstractGeometry,Nspecies,Kind,DiffΦMode}}) where {Nspecies,Kind,DiffΦMode} = DiffΦMode
dΦ_mode(functional::FMTFunctional) = dΦ_mode(typeof(functional))

dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::FMTFunctional, ::Val{:ForwardDiff}, n, n⃗) = error("ForwardDiff must be installed and loaded to use dΦ_mode=:ForwardDiff")

function Fexc_func(functional::FMTFunctional, ::Val{Nspecies}) where {Nspecies}
    weights = functional.weights
    conv! = conv!_func(geometry(functional))
    integrate = integrate_func(geometry(functional))
    n = deepcopy(weights[1].ω)
    n⃗ = deepcopy(weights[1].ω⃗)
    n_buffer = deepcopy(n)
    n⃗_buffer = deepcopy(n⃗)
    Φ = zeros(coordinate_size(geometry(functional)))
    function Fexc(ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)
        weighted_densities!(n, n⃗, weights, conv!, ρ; n_buffer, n⃗_buffer)
        Φ!(Φ, functional, n, n⃗)
        T * integrate(Φ)
    end
end

function c1!_func(functional::FMTFunctional, ::Val{Nspecies}) where {Nspecies}
    weights = functional.weights
    conv! = conv!_func(geometry(functional))
    n = deepcopy(weights[1].ω)
    n⃗ = deepcopy(weights[1].ω⃗)
    n_buffer = deepcopy(n)
    n⃗_buffer = deepcopy(n⃗)
    ∂Φ_∂n = deepcopy(n)
    ∂Φ_∂n⃗ = deepcopy(n⃗)
    conv_result = zeros(coordinate_size(geometry(functional)))
    mode = dΦ_mode(functional)
    function c1!(result::NTuple{Nspecies,<:AbstractArray}, ρ::NTuple{Nspecies,<:AbstractArray}, T::Real=1.0)
        weighted_densities!(n, n⃗, weights, conv!, ρ; n_buffer, n⃗_buffer)
        dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional, Val(mode), n, n⃗)
        for s in 1:Nspecies
            result[s] .= 0.0
            map(values(∂Φ_∂n), values(weights[s].δn_δρ)) do ∂Φ_∂na, δn_δρa
                conv!(conv_result, ∂Φ_∂na, δn_δρa)
                result[s] .-= conv_result
            end
            map(values(∂Φ_∂n⃗), values(weights[s].δn⃗_δρ)) do ∂Φ_∂n⃗a, δn⃗_δρa
                conv!(conv_result, ∂Φ_∂n⃗a, δn⃗_δρa)
                result[s] .-= conv_result
            end
        end
        nothing
    end
end

const PercusFunctional{T<:Real,Geom<:AbstractGeometry{T,1},Nspecies} = FMTFunctional{T,Geom,Nspecies,:Percus}

"""
    PercusFunctional(geom::AbstractGeometry{<:Real,1}; σ=1, dΦ_mode=:analytic)

Construct the Percus functional [J. K. Percus, [J. Stat. Phys. **15**, 505](https://doi.org/10.1007/BF01020803) (1976)] for hard rods with size `σ` in the one-dimensional geometry `geom`.
"""
PercusFunctional(geom::Geom; σ::MaybeIterable{Real}=1, kwargs...) where {T<:Real,Geom<:AbstractGeometry{T,1}} = PercusFunctional{T,Geom,length(σ)}(geom; σ, kwargs...)

function Φ!(Φ, functional::PercusFunctional, n, n⃗)
    @. Φ = -n[0] * log(1 - n[1])
end

function dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::PercusFunctional, ::Val{:analytic}, n, n⃗)
    @. ∂Φ_∂n[0] = -log(1 - n[1])
    @. ∂Φ_∂n[1] = n[0] / (1 - n[1])
end

const RosenfeldFunctional{T<:Real,Geom<:AbstractGeometry{T,3},Nspecies} = FMTFunctional{T,Geom,Nspecies,:Rosenfeld}

"""
    RosenfeldFunctional(geom::AbstractGeometry{<:Real,3}; σ=1, dΦ_mode=:analytic)

Construct the Rosenfeld FMT functional [Y. Rosenfeld, [Phys. Rev. Lett. **63**, 980](https://doi.org/10.1103/PhysRevLett.63.980) (1989)] for hard spheres with diameter `σ` in the geometry `geom`.
Note that the current implementation fixes a sign error [S. Phan et al., [Phys. Rev. E **48**, 618](https://doi.org/10.1103/PhysRevE.48.618) (1993)] in one of the terms of ``\\Phi(\\{n_\\alpha(\\vec{r})\\})`` in Rosenfeld's original publication.
"""
RosenfeldFunctional(geom::Geom; σ::MaybeIterable{Real}=1, kwargs...) where {T<:Real,Geom<:AbstractGeometry{T,3}} = RosenfeldFunctional{T,Geom,length(σ)}(geom; σ, kwargs...)

function Φ!(Φ, functional::RosenfeldFunctional, n, n⃗)
    @. Φ = -n[0] * log(1 - n[3]) +
           (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
           (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) / (24π * (1 - n[3])^2)
end

function dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::RosenfeldFunctional, ::Val{:analytic}, n, n⃗)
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

const WhiteBearFunctional{T<:Real,Geom<:AbstractGeometry{T,3},Nspecies} = FMTFunctional{T,Geom,Nspecies,:WhiteBear}

"""
    WhiteBearFunctional(geom::AbstractGeometry{<:Real,3}; σ=1, dΦ_mode=:analytic)

Construct the White Bear FMT functional [R. Roth et. al., [J. Phys. Condens. Matter **14**, 12063](https://doi.org/10.1088/0953-8984/14/46/313) (2002)] for hard spheres with diameter `σ` in the geometry `geom`.
"""
WhiteBearFunctional(geom::Geom; σ::MaybeIterable{Real}=1, kwargs...) where {T<:Real,Geom<:AbstractGeometry{T,3}} = WhiteBearFunctional{T,Geom,length(σ)}(geom; σ, kwargs...)

function Φ!(Φ, functional::WhiteBearFunctional, n, n⃗)
    @. Φ = -n[0] * log(1 - n[3]) +
           (n[1] * n[2] - n⃗[1] ⋅ n⃗[2]) / (1 - n[3]) +
           (n[2]^3 - 3n[2] * n⃗[2] ⋅ n⃗[2]) * (n[3] + (1 - n[3])^2 * log(1 - n[3])) / (36π * n[3]^2 * (1 - n[3])^2)
end

function dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::WhiteBearFunctional, ::Val{:analytic}, n, n⃗)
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

const WhiteBearMkIIFunctional{T<:Real,Geom<:AbstractGeometry{T,3},Nspecies} = FMTFunctional{T,Geom,Nspecies,:WhiteBearMkII}

"""
    WhiteBearMkIIFunctional(geom::AbstractGeometry{<:Real,3}; σ=1, dΦ_mode=:analytic)

Construct the White Bear MkII FMT functional [H. Hansen-Goos and R. Roth, [J. Phys. Condens. Matter **18**, 8413](https://doi.org/10.1088/0953-8984/18/37/002) (2006)] for hard spheres with diameter `σ` in the geometry `geom`.
"""
WhiteBearMkIIFunctional(geom::Geom; σ::MaybeIterable{Real}=1, kwargs...) where {T<:Real,Geom<:AbstractGeometry{T,3}} = WhiteBearMkIIFunctional{T,Geom,length(σ)}(geom; σ, kwargs...)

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

function dΦ!(∂Φ_∂n, ∂Φ_∂n⃗, functional::WhiteBearMkIIFunctional, ::Val{:analytic}, n, n⃗)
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
