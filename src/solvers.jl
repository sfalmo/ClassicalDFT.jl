"""
    step!(ρ::NTuple{Nspecies,A}, solver::AbstractSolver, ρEL::NTuple{Nspecies,A}, ΔρEL::NTuple{Nspecies,A}) where {Nspecies,A<:AbstractArray}

Perform an iteration step which updates the species-resolved density profiles `ρ` according to the solve method `solver`.
The right-hand sides of the species-resolved Euler-Lagrange equations `ρEL` and the residuals `ΔρEL` are provided.

See also [`solve`](@ref), [Solvers](@ref).
"""
step!(ρ::NTuple{Nspecies,A}, solver::AbstractSolver, ρEL::NTuple{Nspecies,A}, ΔρEL::NTuple{Nspecies,A}) where {Nspecies,A<:AbstractArray}

"""
    PicardSolver(functional::AbstractFunctional; α::Real=0.05, adaptive::Bool=false, αmin::Real=0.001)

Construct a solver for the functional `functional` that uses Picard iteration with mixing parameter `α`.

One iteration step has the form
```math
\\rho(\\vec{r}) \\leftarrow (1 - \\alpha) \\rho(\\vec{r}) + \\alpha \\rho_\\mathrm{EL}(\\vec{r})
```
where ``\\rho_\\mathrm{EL}(\\vec{r})`` is determined by evaluating the right hand side of the Euler-Lagrange equation with ``\\rho(\\vec{r})``.

If `adaptive` is `true`, the solver will reduce ``α`` based on the value of ``\\Vert \\Delta \\rho_\\mathrm{EL}(\\vec{r}) \\Vert_\\infty`` (but no lower than `αmin`) to ensure stability.
This might be useful especially during the first few iterations, but note that the adaptation mechanism is rather heuristic.

!!! tip
    If the iteration fails, reducing the value of `α` or setting `adaptive=true` might help.
"""
struct PicardSolver{T<:Real} <: AbstractSolver{T}
    α::T
    adaptive::Bool
    αmin::T
    function PicardSolver(functional::AbstractFunctional{T}; α::Real=0.05, adaptive::Bool=false, αmin::Real=0.001) where {T<:Real}
        new{T}(α, adaptive, αmin)
    end
end

function step!(ρ::NTuple{Nspecies,A}, solver::PicardSolver, ρEL::NTuple{Nspecies,A}, ΔρEL::NTuple{Nspecies,A}) where {Nspecies,A<:AbstractArray}
    for s in 1:Nspecies
        α = solver.α
        if solver.adaptive
            α *= 1 / (maximum(abs, ΔρEL[s]) + 1)
            α += solver.αmin
        end
        ρ[s] .+= α .* ΔρEL[s]
    end
end

"""
    AndersonSolver(functional::AbstractFunctional; m::Int=10, α::Real=0.15, cond_threshold::Real=1000, rel_absmax_threshold::Real=0.1)

Construct a solver for the functional `functional` that uses Anderson acceleration with a history of at most `m` previous iterates.
`α` controls the mixing ratio of new guess and old states similar to the corresponding setting in [`PicardSolver`](@ref).
To ensure numerical stability, the matrix of previous residue differences must have a condition number of at least `cond_threshold`, otherwise old iterates are successively dropped until this threshold is reached.
Additionally, Anderson acceleration is only invoked if the relative deviation between ``\\Vert \\rho(\\vec{r}) \\Vert_\\infty`` and ``\\Vert \\rho_\\mathrm{EL}(\\vec{r}) \\Vert_\\infty`` is less than `rel_absmax_threshold` (i.e. for states sufficiently close to the solution), otherwise simple mixed Picard iterates are performed.

!!! tip
    If the iteration fails, reducing the value of `α` or tuning the threshold values might help.
"""
struct AndersonSolver{T<:Real,Nspecies,A<:AbstractArray{T},M} <: AbstractSolver{T}
    α::T
    cond_threshold::T
    rel_absmax_threshold::T
    ρs::Vector{NTuple{Nspecies,A}}
    ΔρELs::Vector{NTuple{Nspecies,A}}
    F::M
    function AndersonSolver(functional::AbstractFunctional{T,Geom,Nspecies}; m::Int=10, α::Real=0.15, cond_threshold::Real=1000, rel_absmax_threshold::Real=0.1) where {T<:Real,Geom<:AbstractGeometry{T},Nspecies}
        A = typeof(zeros(T, coordinate_size(geometry(functional))...))
        F = zeros(T, coordinate_size(geometry(functional))..., m)
        new{T,Nspecies,A,typeof(F)}(α, cond_threshold, rel_absmax_threshold, A[], A[], F)
    end
end

function _Anderson_update_F(solver::AndersonSolver, s::Int)
    mk = length(solver.ΔρELs) - 1
    F = selectdim(solver.F, ndims(solver.F), 1:mk)
    for i in 1:mk
        selectdim(F, ndims(F), i) .= solver.ΔρELs[i+1][s] .- solver.ΔρELs[i][s]
    end
    F
end

function step!(ρ::NTuple{Nspecies,A}, solver::AndersonSolver, ρEL::NTuple{Nspecies,A}, ΔρEL::NTuple{Nspecies,A}) where {Nspecies,A<:AbstractArray}
    # See https://users.wpi.edu/~walker/Papers/anderson_accn_algs_imps.pdf and https://arxiv.org/pdf/2507.11746
    if length(solver.ΔρELs) == size(solver.F)[end]
        popfirst!(solver.ρs)
        popfirst!(solver.ΔρELs)
    end
    push!(solver.ρs, deepcopy(ρ))
    push!(solver.ΔρELs, deepcopy(ΔρEL))
    for s in 1:Nspecies
        F = _Anderson_update_F(solver, s)
        while size(F)[end] > 0 && cond(F) > solver.cond_threshold
            popfirst!(solver.ρs)
            popfirst!(solver.ΔρELs)
            F = _Anderson_update_F(solver, s)
        end
        @debug "Anderson history size: $(length(solver.ΔρELs))"
        γs = F \ ΔρEL[s] # == argmin_γs(‖ΔρEL - F * γs‖₂)
        ρabsmax = maximum(abs, ρ[s])
        ρELabsmax = maximum(abs, ρEL[s])
        rel_absmax = ρabsmax / ρELabsmax
        if rel_absmax < 1
            rel_absmax = 1 / rel_absmax
        end
        rel_absmax -= 1
        ρ[s] .+= solver.α .* ΔρEL[s]
        if rel_absmax < solver.rel_absmax_threshold
            @debug "rel_absmax = $rel_absmax < $solver.rel_absmax_threshold = rel_absmax_threshold, using Anderson history"
            for i in eachindex(γs)
                ρ[s] .-= γs[i] .* (solver.ρs[i+1][s] .- solver.ρs[i][s])
                ρ[s] .-= solver.α .* γs[i] .* selectdim(F, ndims(F), i) # F[...:i] == solver.ΔρELs[i+1] .- solver.ΔρELs[i]
            end
        end
    end
end

"""
    FixedPointAccelerationJLSolver(functional::AbstractFunctional; Algorithm::Symbol=:Anderson, m::Int=10, default_kwargs=(Dampening=0.15, Dampening_With_Input=true), kwargs...)

Construct a solver for the functional `functional` which uses the package [FixedPointAcceleration](https://github.com/s-baumann/FixedPointAcceleration.jl) to perform iterations.
[`Algorithm`](https://s-baumann.github.io/FixedPointAcceleration.jl/dev/2_Algorithms/) chooses the algorithm to use and `m` sets the maximum history size of previous iterations to keep track of.
The remaining keyword arguments override the sane defaults in `default_kwargs` and are forwarded to [`FixedPointAcceleration.fixed_point_new_input`](https://s-baumann.github.io/FixedPointAcceleration.jl/stable/6_api/#FixedPointAcceleration.fixed_point_new_input).

!!! note
    [`FixedPointAcceleration`](https://github.com/s-baumann/FixedPointAcceleration.jl) must be installed and loaded to use this solver.
"""
FixedPointAccelerationJLSolver(functional; kwargs...) = error("FixedPointAcceleration must be installed and loaded to use FixedPointAccelerationJLSolver")

"""
    solve(functional::AbstractFunctional; <keyword arguments>)

Find the density profile ``\\rho_i(\\vec{r})`` of each species ``i`` from self-consistent solution of the Euler-Lagrange equations
```math
\\rho_i(\\vec{r}) = A_i \\exp\\left(-\\beta V_{\\mathrm{ext},i}(\\vec{r}) + c_{1,i}(\\vec{r}; [\\{\\rho_i\\}], T)\\right)
```
of classical DFT.
The first argument `functional` determines how to evaluate the species-resolved direct correlation functionals ``c_{1,i}(\\vec{r}; [\\{\\rho_i\\}], T)``.
The prefactors ``A_i`` are determined per species either from the chemical potential ``\\mu_i`` according to ``A_i = \\exp(\\beta \\mu_i)`` or from the target mean density ``\\bar{\\rho}_i``, in which case ``A_i`` sets the normalization.
Specify either `μ` or `ρ̄` for each species.

The function returns a NamedTuple with the following keys:

  - `ρ`: Latest state of the density profiles of all species.
  - `converged`: Convergence indicator.
  - `iteration`: Iteration count.
  - `ΔρELabsmax`: Latest species-wise residues.
  - Further settings and quantities for reproducibility: `functional`, `solver`, `T`, `Vext`, `μ`, `ρ̄`.

!!! note
    If no solution was found, `converged` is `false` and `ρ` contains the density profiles of the last iteration.
    In this case, it might help to increase `maxiter` or to change the `solver`.

# Arguments

  - `T`: Temperature. Default: `1.0`
  - `μ`: Chemical potential of each species. Can be a number or `missing`. Default: `missing` for all species
  - `ρ̄`: Mean density of each species. Can be a number or `missing`. Default: `missing` for all species
  - `Vext`: External potential of each species. Must be compatible with the underlying geometry and can be given either as a function or an array. Default: `0` for all species
  - `ρ_init`: Initial density profile of each species. Must be compatible with the underlying geometry and can be given either as a function or an array. Default: `0` for all species
  - `solver`: [Solve method](@ref Solvers). Default: [`PicardSolver`](@ref) with default keyword arguments
  - `tol`: Value of ``\\Vert \\Delta \\rho_\\mathrm{EL}(\\vec{r}) \\Vert_\\infty`` for which convergence is declared, whereby ``\\Delta \\rho_\\mathrm{EL}(\\vec{r})`` is the difference of right and left hand side of the Euler-Lagrange equation. Default: a reasonable value for the utilized floating-point precision, but no less than `1e-8`
  - `maxiter`: Maximum number of iterations. Default: `10000`
  - `c1!`: Function for evaluating ``c_{1,i}(\\vec{r}; [\\{\\rho_i\\}], T)`` in-place. Default: standard implementation as returned by [`c1!_func`](@ref) for the given `functional`
  - `iterate_logρ`: Whether to take the logarithm of the Euler-Lagrange equation and use ``\\log\\rho(\\vec{r})`` for iteration. Default: `false`
  - `boundary_to_NaN`: Whether to set the values of all output arrays to `NaN` within regions that are controlled by the boundary conditions of the considered geometry. Default: `false`
  - `callbacks`: [Callbacks](@ref) that are invoked in each iteration. Default: none

!!! tip
    Species-wise input and output quantities (e.g. `μ`, `Vext`, `ρ`, etc.) are generally handled as `Tuple`s, whereby the contained items correspond individually to the different species.
    For example, `μ=(1.0, 2.0)` sets the individual chemical potentials of a binary mixture to `1.0` and `2.0`, respectively.
    Scalar values are applied throughout all species, e.g. `μ=1.0` sets the chemical potential of each component to `1.0`.
    When only a single species is considered, all species-resolved `Tuple`s contain only a single item.
    In this case, the keyword argument `squeeze_single_species` (default: `true`) determines whether to "squeeze" out this single item for easier handling.

See also [Geometries](@ref), [Functionals](@ref), [Solvers](@ref), [Callbacks](@ref).
"""
function solve(
    functional::AbstractFunctional{<:Real,<:AbstractGeometry,Nspecies};
    T::Real = 1.0,
    μ = (missing for _ in 1:Nspecies),
    ρ̄ = (missing for _ in 1:Nspecies),
    Vext = (0 for _ in 1:Nspecies),
    ρ_init = (0 for _ in 1:Nspecies),
    solver::AbstractSolver = PicardSolver(functional),
    tol::Real = max(1e-8, eps(100 * one(floattype(functional)))),
    maxiter::Int = 10000,
    iterate_logρ::Bool = false,
    c1! = c1!_func(functional),
    boundary_to_NaN::Bool = false,
    callbacks::MaybeIterable{AbstractCallback} = ()
    ) where {Nspecies}
    # Vext and ρ_init may be given as a single array which applies to all species. However, an array is iterable and may therefore throw off the following function which normalizes all species-dependent iterables to tuples. Hence, wrap Vext and ρ_init in a tuple to be safe.
    Vext = Vext isa AbstractArray{<:Real} ? ntuple(_ -> Vext, Val(Nspecies)) : Vext
    ρ_init = ρ_init isa AbstractArray{<:Real} ? ntuple(_ -> ρ_init, Val(Nspecies)) : ρ_init
    μ, ρ̄, Vext, ρ_init = species_dependent_kwargs_to_tuples(Nspecies, 1; μ, ρ̄, Vext, ρ_init)
    for s in 1:Nspecies
        if ismissing(μ[s]) && ismissing(ρ̄[s])
            error("provide a value for either μ or ρ̄ for species $s")
        end
        if !ismissing(μ[s]) && !ismissing(ρ̄[s])
            error("specify only one of μ or ρ̄ for species $s")
        end
    end
    callbacks = (callbacks...,)
    geom = geometry(functional)
    Vext = ntuple(s -> init_array(Vext[s], geom), Val(Nspecies))
    ρ = ntuple(s -> init_array(ρ_init[s], geom), Val(Nspecies))
    for s in 1:Nspecies
        set_boundary!(ρ[s], geom)
    end
    integrate = integrate_func(geom; with_boundary=false)
    # Main iteration loop put behind function barrier for performance
    @info "starting iteration"
    iteration_loop!(ρ, functional, c1!, integrate, T, μ, ρ̄, Vext, solver, tol, maxiter, iterate_logρ, boundary_to_NaN, callbacks)
end

function solve(functional::AbstractFunctional{<:Real,<:AbstractGeometry,1}; squeeze_single_species::Bool=true, kwargs...)
    result = invoke(solve, Tuple{AbstractFunctional}, functional; kwargs...)
    squeeze_single_species ? (; (name => value isa NTuple{1} ? only(value) : value for (name, value) in pairs(result))...) : result
end

function iteration_loop!(ρ::NTuple{Nspecies,<:AbstractArray}, functional, c1!, integrate, T, μ, ρ̄, Vext, solver, tol, maxiter, iterate_logρ, boundary_to_NaN, callbacks) where {Nspecies}
    geom = geometry(functional)
    d = total_dims(geom)
    σ = lengthscales(functional)
    c1 = ntuple(s -> zero(ρ[s]), Val(Nspecies))
    ρEL = ntuple(s -> zero(ρ[s]), Val(Nspecies))
    ΔρEL = ntuple(s -> zero(ρ[s]), Val(Nspecies))
    ΔρELabsmax = ntuple(s -> Inf, Val(Nspecies))
    V = volume(geom; with_boundary=false)
    βVext = ntuple(s -> Vext[s] ./ T, Val(Nspecies))
    βμ_fix = ntuple(s -> μ[s] / T, Val(Nspecies))
    ρ̄_fix = ntuple(s -> ρ̄[s], Val(Nspecies))
    foreach(init, callbacks)
    iteration = 0
    converged = false
    while true
        # Evaluate one-body direct correlation functional and Euler-Lagrange equation
        c1!(c1, ρ, T)
        for s in 1:Nspecies
            ρEL[s] .= exp.(c1[s] .- βVext[s]) ./ σ[s]^d
            set_boundary!(ρEL[s], geom)
        end
        # Set constraints and dependent variables
        A = ntuple(Val(Nspecies)) do s
            if !ismissing(βμ_fix[s])
                return exp(βμ_fix[s])
            end
            if !ismissing(ρ̄_fix[s])
                return ρ̄_fix[s] * V / integrate(ρEL[s])
            end
        end
        μ = ntuple(s -> T * log(A[s]), Val(Nspecies))
        ρ̄ = ntuple(s -> integrate(ρ[s]) / V, Val(Nspecies))
        for s in 1:Nspecies
            ρEL[s] .*= A
            ΔρEL[s] .= ρEL[s] .- ρ[s]
        end
        ΔρELabsmax = ntuple(s -> maximum(abs, ΔρEL[s]), Val(Nspecies))
        # Run callbacks
        if !isempty(callbacks)
            callback_args = CallbackArgs(; functional, ρ, Vext, T, μ, ρ̄, ΔρEL, ΔρELabsmax, iteration)
            foreach(callback -> callback(callback_args), callbacks)
        end
        # Check termination conditions (convergence, divergence, maximum number of iterations)
        if all(<(tol), ΔρELabsmax)
            @info "converged after $iteration iterations (‖ΔρEL‖ = $(join(ΔρELabsmax, ',')) < $tol)"
            converged = true
            break
        end
        if any(!isfinite, ΔρELabsmax)
            @error "diverged after $iteration iterations (‖ΔρEL‖ = $(join(ΔρELabsmax, ',')), tol=$tol)"
            break
        end
        if iteration >= maxiter
            @warn "did not converge after $iteration iterations (‖ΔρEL‖ = $(join(ΔρELabsmax, ',')), tol=$tol)"
            break
        end
        # Update density profile
        if iterate_logρ
            for s in 1:Nspecies
                clamp!(ρ[s], eps(), Inf)
                clamp!(ρEL[s], eps(), Inf)
                ρ[s] .= log.(ρ[s])
                ρEL[s] .= log.(ρEL[s])
                ΔρEL[s] .= ρEL[s] .- ρ[s]
            end
        end
        step!(ρ, solver, ρEL, ΔρEL)
        if iterate_logρ
            for s in 1:Nspecies
                ρ[s] .= exp.(ρ[s])
            end
        end
        for s in 1:Nspecies
            clamp!(ρ[s], 0, Inf)
        end
        iteration += 1
    end
    if boundary_to_NaN
        set_boundary!(ρ, geom, NaN)
        set_boundary!(Vext, geom, NaN)
    end
    (; ρ, converged, iteration, ΔρELabsmax, tol, functional, solver, T, μ, ρ̄, Vext)
end
