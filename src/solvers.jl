"""
    step!(ρ::AbstractArray, solver::AbstractSolver, ρEL::AbstractArray, ΔρEL::AbstractArray)

Perform an iteration step which updates the density profile `ρ` according to the solve method `solver`.
The current state of the right-hand side of the Euler-Lagrange equation `ρEL` and the residual `ΔρEL` are provided.

See also [`solve`](@ref), [Solvers](@ref).
"""
step!(ρ::AbstractArray, solver::AbstractSolver, ρEL::AbstractArray, ΔρEL::AbstractArray)

"""
    PicardSolver(geom::AbstractGeometry; α=0.05, adaptive=false, αmin=0.001)

Construct a solver in the geometry `geom` that uses Picard iteration with mixing parameter `α`.

One iteration step has the form
```math
\\rho \\leftarrow (1 - \\alpha) \\rho + \\alpha \\rho_\\mathrm{EL}
```
where ``\\rho_\\mathrm{EL}`` is determined by evaluating the right hand side of the Euler-Lagrange equation with ``\\rho``.

If `adaptive` is `true`, the solver will reduce ``α`` based on the value of ``\\Vert \\Delta \\rho_\\mathrm{EL} \\Vert_\\infty`` (but no lower than `αmin`) to ensure stability.
This might be useful especially during the first few iterations, but note that the adaptation mechanism is rather heuristic.

!!! tip
    If the iteration fails, reducing the value of `α` or setting `adaptive=true` might help.
"""
struct PicardSolver{T<:Real,Geom<:AbstractGeometry{T}} <: AbstractSolver{T,Geom}
    α::T
    adaptive::Bool
    αmin::T
    function PicardSolver(geom::Geom; α::Real=0.05, adaptive::Bool=false, αmin::Real=0.001) where {T<:Real,Geom<:AbstractGeometry{T}}
        new{T,Geom}(α, adaptive, αmin)
    end
end

function step!(ρ::AbstractArray, solver::PicardSolver, ρEL::AbstractArray, ΔρEL::AbstractArray)
    α = solver.α
    if solver.adaptive
        α *= 1 / (maximum(abs, ΔρEL) + 1)
        α += solver.αmin
    end
    ρ .+= α .* ΔρEL
end

"""
    AndersonSolver(geom; m=10, α=0.15, cond_threshold=1000, rel_absmax_threshold=0.1)

Construct a solver in the geometry `geom` that uses Anderson acceleration with a history of at most `m` previous iterates.
`α` controls the mixing ratio of old states and new guess similar to [`PicardSolver`](@ref).
To ensure numerical stability, the matrix of previous residue differences must have a condition number of at least `cond_threshold`, otherwise old iterates are successively dropped until this threshold is reached.
Additionally, Anderson acceleration is only invoked if the relative deviation between ``\\Vert \\rho \\Vert_\\infty`` and ``\\Vert \\rho_\\mathrm{EL} \\Vert_\\infty`` is less than `rel_absmax_threshold` (i.e. for states sufficiently close to the solution), otherwise simple mixed Picard iterates are performed.

!!! tip
    If the iteration fails, reducing the value of `α` might help.
"""
struct AndersonSolver{T<:Real,Geom<:AbstractGeometry{T},A<:AbstractArray{T},M} <: AbstractSolver{T,Geom}
    α::T
    cond_threshold::T
    rel_absmax_threshold::T
    ρs::Vector{A}
    ΔρELs::Vector{A}
    F::M
    function AndersonSolver(geom::Geom; m::Int=10, α::Real=0.15, cond_threshold::Real=1000, rel_absmax_threshold::Real=0.1) where {T<:Real,Geom<:AbstractGeometry{T}}
        A = typeof(zeros(T, coordinate_size(geom)...))
        F = zeros(T, coordinate_size(geom)..., m)
        new{T,Geom,A,typeof(F)}(α, cond_threshold, rel_absmax_threshold, A[], A[], F)
    end
end

function _Anderson_update_F(solver::AndersonSolver)
    mk = length(solver.ΔρELs) - 1
    F = selectdim(solver.F, ndims(solver.F), 1:mk)
    for i in 1:mk
        selectdim(F, ndims(F), i) .= solver.ΔρELs[i+1] .- solver.ΔρELs[i]
    end
    F
end

function step!(ρ::AbstractArray, solver::AndersonSolver, ρEL::AbstractArray, ΔρEL::AbstractArray)
    # See https://users.wpi.edu/~walker/Papers/anderson_accn_algs_imps.pdf and https://arxiv.org/pdf/2507.11746
    if length(solver.ΔρELs) == size(solver.F)[end]
        popfirst!(solver.ρs)
        popfirst!(solver.ΔρELs)
    end
    push!(solver.ρs, copy(ρ))
    push!(solver.ΔρELs, copy(ΔρEL))
    F = _Anderson_update_F(solver)
    while size(F)[end] > 0 && cond(F) > solver.cond_threshold
        popfirst!(solver.ρs)
        popfirst!(solver.ΔρELs)
        F = _Anderson_update_F(solver)
    end
    @debug "Anderson history size: $(length(solver.ΔρELs))"
    γs = F \ ΔρEL # == argmin_γs(‖ΔρEL - F * γs‖₂)
    ρabsmax = maximum(abs, ρ)
    ρELabsmax = maximum(abs, ρEL)
    rel_absmax = ρabsmax / ρELabsmax
    if rel_absmax < 1
        rel_absmax = 1 / rel_absmax
    end
    rel_absmax -= 1
    ρ .+= solver.α .* ΔρEL
    if rel_absmax < solver.rel_absmax_threshold
        @debug "rel_absmax = $rel_absmax < $solver.rel_absmax_threshold = rel_absmax_threshold, using Anderson history"
        for i in eachindex(γs)
            ρ .-= γs[i] .* (solver.ρs[i+1] .- solver.ρs[i])
            ρ .-= solver.α .* γs[i] .* selectdim(F, ndims(F), i) # F[...:i] == solver.ΔρELs[i+1] .- solver.ΔρELs[i]
        end
    end
    ρ
end

"""
    FixedPointAccelerationJLSolver(geom; Algorithm::Symbol=:Anderson, m::Int=10, default_kwargs=(Dampening=0.15, Dampening_With_Input=true), kwargs...)

Construct a solver which uses [FixedPointAcceleration.jl](https://github.com/s-baumann/FixedPointAcceleration.jl) to perform iterations.
[`Algorithm`](https://s-baumann.github.io/FixedPointAcceleration.jl/dev/2_Algorithms/) chooses the algorithm to use and `m` sets the maximum history size of previous iterations to keep track of.
The remaining keyword arguments override the sane defaults in `default_kwargs` and are forwarded to [`FixedPointAcceleration.fixed_point_new_input`](https://s-baumann.github.io/FixedPointAcceleration.jl/stable/6_api/#FixedPointAcceleration.fixed_point_new_input).

!!! note
    [`FixedPointAcceleration`](https://github.com/s-baumann/FixedPointAcceleration.jl) must be installed and loaded to use this solver.
"""
FixedPointAccelerationJLSolver(geom; kwargs...) = error("FixedPointAcceleration must be installed and loaded to use FixedPointAccelerationJLSolver")

"""
    solve(functional::AbstractFunctional; <keyword arguments>)

Find the density profile ``\\rho(\\vec{r})`` from self-consistent solution of the Euler-Lagrange equation
```math
\\rho(\\vec{r}) = A \\exp\\left(-\\beta V_\\mathrm{ext}(\\vec{r}) + c_1(\\vec{r}; [\\rho], T)\\right)
```
of classical DFT.
The direct correlation function ``c_1(\\vec{r}; [\\rho], T)`` is evaluated via the given `functional`.
The prefactor ``A`` is determined either from the chemical potential ``\\mu`` according to ``A = \\exp(\\beta \\mu)`` or from the target mean density ``\\bar{\\rho}``, in which case ``A`` sets the normalization.
Specify either `μ` or `ρ̄` as a keyword argument.

The function returns a NamedTuple with the following keys:

  - `ρ::AbstractArray`: Latest state of the density profile
  - `converged::Bool`: Convergence indicator
  - `iteration::Int`: Iteration count
  - `ΔρELabsmax::Real`: Latest residue
  - Further settings and quantities for reproducibility: `functional`, `solver`, `T`, `Vext`, `μ`, `ρ̄`

!!! note
    If no solution was found, `converged` is `false` and `ρ` contains the density profile of the last iteration.
    In this case, it might help to increase `maxiter` or to change the `solver`.

# Arguments

  - `T::Real=1.0`: Temperature
  - `μ::Union{<:Real,Missing}=missing`: Chemical potential
  - `ρ̄::Union{<:Real,Missing}=missing`: Mean density
  - `Vext::Union{<:Real,<:AbstractArray,<:Function}=0`: External potential (must be compatible with the underlying geometry of the functional)
  - `ρ_init::Union{<:Real,<:AbstractArray,<:Function}=0`: Initial density profile
  - `solver::AbstractSolver=PicardSolver(geometry(functional))`: Solve method
  - `tol::Real=max(1e-8, eps(100 * one(floattype(functional))))`: Value of ``\\Vert \\Delta \\rho_\\mathrm{EL} \\Vert_\\infty`` for which convergence is declared. ``\\Delta \\rho_\\mathrm{EL}`` is determined from the difference of right and left hand side of the Euler-Lagrange equation.
  - `maxiter::Int=10000`: Maximum number of iterations
  - `iterate_logρ::Bool=false`: Whether to iterate the logarithm of the Euler-Lagrange equation with left-hand side ``\\log\\rho(\\vec{r})``
  - `callbacks::Union{<:AbstractCallback,<:AbstractVector{<:AbstractCallback},<:Tuple{<:AbstractCallback}}=AbstractCallback[]`: Callbacks that are invoked in each iteration

See also [Geometries](@ref), [Functionals](@ref), [Callbacks](@ref).
"""
function solve(functional::AbstractFunctional; T::Real=1.0, μ::Union{<:Real,Missing}=missing, ρ̄::Union{<:Real,Missing}=missing, Vext::Union{<:Real,<:AbstractArray,<:Function}=0, ρ_init::Union{<:Real,<:AbstractArray,<:Function}=0, solver::AbstractSolver=PicardSolver(geometry(functional)), tol::Real=max(1e-8, eps(100 * one(floattype(functional)))), maxiter::Int=10000, iterate_logρ::Bool=false, callbacks::Union{<:AbstractCallback,<:Tuple{Vararg{AbstractCallback}},<:AbstractVector{<:AbstractCallback}}=())
    if ismissing(μ) && ismissing(ρ̄)
        error("provide a value for either μ or ρ̄")
    end
    if !ismissing(μ) && !ismissing(ρ̄)
        error("specify only one of μ or ρ̄")
    end
    if callbacks isa AbstractCallback
        callbacks = (callbacks,)
    end
    callbacks = tuple(callbacks...)
    geom = geometry(functional)
    Vext = init_array(Vext, geom)
    ρ = init_array(ρ_init, geom)
    c1! = c1!_func(functional)
    set_boundary!(ρ, geom)
    integrate = integrate_func(geom)
    @info "starting iteration"
    iteration_loop!(ρ, functional, c1!, integrate, T, μ, ρ̄, Vext, solver, tol, maxiter, iterate_logρ, callbacks)
end

function iteration_loop!(ρ, functional, c1!, integrate, T, μ, ρ̄, Vext, solver, tol, maxiter, iterate_logρ, callbacks)
    geom = geometry(functional)
    d = total_dims(geom)
    σ = functional.σ
    c1 = zero(ρ)
    ρEL = zero(ρ)
    ΔρEL = zero(ρ)
    V = volume(geom)
    βVext = Vext ./ T
    βμ_fix = μ / T
    ρ̄_fix = ρ̄
    foreach(init, callbacks)
    ΔρELabsmax = 0
    iteration = 0
    converged = false
    while true
        # Evaluate one-body direct correlation functional and Euler-Lagrange equation
        c1!(c1, ρ, T)
        ρEL .= exp.(c1 .- βVext) ./ σ^d
        set_boundary!(ρEL, geom)
        if !ismissing(βμ_fix)
            A = exp(βμ_fix)
        end
        if !ismissing(ρ̄_fix)
            A = ρ̄_fix * V / integrate(ρEL)
        end
        ρEL .*= A
        ΔρEL .= ρEL .- ρ
        ΔρELabsmax = maximum(abs, ΔρEL)
        μ = T * log(A)
        ρ̄ = integrate(ρ) / V
        # Run callbacks
        if !isempty(callbacks)
            callback_args = CallbackArgs(; functional, ρ, Vext, T, μ, ρ̄, ΔρEL, ΔρELabsmax, iteration)
            foreach(callback -> callback(callback_args), callbacks)
        end
        # Check termination conditions (convergence, divergence, maximum number of iterations)
        if ΔρELabsmax < tol
            @info "converged after $iteration iterations (‖ΔρEL‖ = $ΔρELabsmax < $tol)"
            converged = true
            break
        end
        if !isfinite(ΔρELabsmax)
            @error "diverged after $iteration iterations (‖ΔρEL‖ = $ΔρELabsmax, tol=$tol)"
            break
        end
        if iteration >= maxiter
            @warn "did not converge after $iteration iterations (‖ΔρEL‖ = $ΔρELabsmax, tol=$tol)"
            break
        end
        # Update density profile
        if iterate_logρ
            clamp!(ρ, eps(), Inf)
            clamp!(ρEL, eps(), Inf)
            ρ .= log.(ρ)
            ρEL .= log.(ρEL)
            ΔρEL .= ρEL .- ρ
        end
        step!(ρ, solver, ρEL, ΔρEL)
        if iterate_logρ
            ρ .= exp.(ρ)
        end
        clamp!(ρ, 0, Inf)
        iteration += 1
    end
    return (; ρ, converged, iteration, ΔρELabsmax, tol, functional, solver, T, μ, ρ̄, Vext)
end
