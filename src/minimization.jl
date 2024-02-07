function Vext_init(Vext::Array, geom::AbstractGeometry)
    @assert size(Vext) == size(coordinates(geom)) "Vext must match the coordinates of the geometry"
    Vext
end

Vext_init(Vext::Function, geom::AbstractGeometry) = Vext.(coordinates(geom))

"""
    update!(ρ::Array, solver::AbstractSolver, ρEL::Array)

Update the density profile `ρ` according to the solve method `solver` with given difference `Δρ` of right and left hand side of the DFT Euler-Lagrange equation.

See also [`solve`](@ref).
"""
update!(ρ::Array, solver::AbstractSolver, Δρ::Array) = error("To be implemented by concrete solver")

"""
    solve(functional::AbstractFunctional, Vext::Union{Array,Function}, T::Number=1; <keyword arguments>)

Solve the DFT Euler-Lagrange equation

``\\rho(\\vec{r}) = A \\exp\\left(-\\beta V_\\mathrm{ext}(\\vec{r}) + c_1(\\vec{r}; [\\rho])\\right)``

and return the density profile ``\\rho(\\vec{r})``.
The direct correlation function ``c_1(\\vec{r}; [\\rho])`` is evaluated via the given `functional`, the external potential ``V_\\mathrm{ext}(\\vec{r})`` is expected in `Vext` and ``\\beta = 1 / (k_B T)`` follows from the given temperature `T`.
The prefactor ``A`` is determined either from the chemical potential ``\\mu`` according to ``A = \\exp(\\beta \\mu)`` or from the target mean density ``\\rho_b``, in which case A sets the normalization of the density profile.
Specify either `μ` or `ρb` as a keyword argument.

!!! note
    `Vext` can be given as a discretized array or as a function.
    In both cases, compatibility with the geometry of the functional must be ensured.

# Arguments
- `μ::Union{Number, Nothing}`: Chemical potential
- `ρb::Union{Number, Nothing}`: Mean density
- `solver::AbstractSolver=PicardIterationSolver()`: Solve method
- `tol::Number=1e-5`: Value of ``\\Vert \\Delta \\rho \\Vert_\\infty`` for which convergence is declared. ``\\Delta \\rho`` is determined from the difference of right and left hand side of the DFT Euler-Lagrange equation.
- `maxiter::Integer=1000`: Maximum number of iterations
- `callbacks::Vector{<:AbstractCallback}=AbstractCallback[]`: Callbacks that are invoked in each iteration

See also [Geometries](@ref), [Functionals](@ref), [Callbacks](@ref).
"""
function solve(functional::AbstractFunctional, Vext::Union{Array,Function}, T::Number=1; μ::Union{Number, Nothing}=nothing, ρb::Union{Number, Nothing}=nothing, ρ_init::Function=zero, solver::AbstractSolver=PicardIterationSolver(), tol::Number=1e-5, maxiter::Integer=1000, callbacks::Vector{<:AbstractCallback}=AbstractCallback[])
    β = 1 / T
    if isnothing(μ) && isnothing(ρb)
        println("Provide a value for either μ or ρb")
        return nothing
    end
    if !isnothing(μ) && !isnothing(ρb)
        println("Specify only one of μ or ρb")
        return nothing
    end
    Vext = Vext_init(Vext, functional.geom)
    ρ = float.(ρ_init.(coordinates(functional.geom)))
    notvalid = boundarymask(functional.geom)
    applyboundary!(ρ, functional.geom, notvalid)
    ρ[Vext.==Inf] .= 0
    integrate = integrate_func(functional.geom)
    V = volume(functional.geom)
    c₁ = c₁_func(functional)
    ρEL = zero(ρ)
    Δρ = zero(ρ)
    println("Starting iteration")
    i = 0
    for callback in callbacks
        init(callback)
    end
    while true
        ρEL .= exp.(-β .* Vext .+ c₁(ρ, β))
        if !isnothing(μ)
            ρEL .*= exp.(β * μ)
        end
        if !isnothing(ρb)
            ρEL .*= ρb / integrate(ρEL) * V
        end
        Δρ .= ρEL .- ρ
        Δρ[notvalid] .= 0
        update!(ρ, solver, Δρ)
        applyboundary!(ρ, functional.geom, notvalid)
        clamp!(ρ, 0.0, Inf)
        Δρabsmax = norm(Δρ, Inf)
        callbackArgs = CallbackArgs(functional, ρ, Vext, β, μ, ρb, Δρabsmax, i)
        for callback in callbacks
            callback(callbackArgs)
        end
        if Δρabsmax < tol
            print("Solver ")
            printstyled("converged", color=:green)
            println(" after $(i) iterations (|Δρ| = $(Δρabsmax))")
            break
        end
        i += 1
        if !isfinite(Δρabsmax) || i >= maxiter
            print("Solver ")
            printstyled("did not converge", color=:red)
            println(" after $(i) iterations (|Δρ| = $(Δρabsmax) > $(tol))")
            return nothing
        end
    end
    ρ
end

"""
    PicardIterationSolver(; α=0.05, adaptive=false, αmin=0.001)

Construct a solver that uses Picard iteration with mixing parameter `α`.

One iteration step has the form

``\\rho \\leftarrow (1 - \\alpha) \\rho + \\alpha \\rho_\\mathrm{EL}``

where ``\\rho_\\mathrm{EL}`` is determined by evaluating the right hand side of the DFT Euler-Lagrange equation with ``\\rho``.

If `adaptive` is `true`, the solver will reduce `α` based on the value of ``\\Vert \\rho_\\mathrm{EL} - \\rho \\Vert_\\infty`` (but no lower than `αmin`) to ensure stability, especially during the first few iterations.
"""
struct PicardIterationSolver <: AbstractSolver
    α::AbstractFloat
    adaptive::Bool
    αmin::AbstractFloat
    function PicardIterationSolver(; α=0.05, adaptive=false, αmin=0.001)
        new(α, adaptive, αmin)
    end
end

function update!(ρ::Array, solver::PicardIterationSolver, Δρ::Array)
    α = solver.α
    if solver.adaptive
        α *= 1 / (norm(Δρ, Inf) + 1)
        α += solver.αmin
    end
    ρ .+= α .* Δρ
end
