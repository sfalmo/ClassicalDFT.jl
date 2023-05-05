"""
    NotConvergedException(iterations, Δρabsmax, ρ)

The solver did not converge after `iterations` with a remaining residue of `Δρabsmax` and density profile `ρ`.

See also [`solve`](@ref).
"""
struct NotConvergedException <: Exception
    iterations::Integer
    Δρabsmax::Number
    ρ::Vector
end

function ρ_init(geom; ρb=0.5)
    ρ = zero(coordinates(geom))
    fill!(ρ, ρb)
end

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
    solve(functional::AbstractFunctional, Vext::Union{Array,Function}, μ::Number, β::Number=1; <keyword arguments>)

Solve the DFT Euler-Lagrange equation

``\\rho(\\vec{r}) = \\exp\\left(-\\beta (V_\\mathrm{ext}(\\vec{r}) - \\mu) + c_1[\\rho](\\vec{r})\\right)``

and return the density profile ``\\rho(\\vec{r})``.
The direct correlation function ``c_1[\\rho](\\vec{r})`` is evaluated via the given `functional` and the external potential ``V_\\mathrm{ext}(\\vec{r})`` is expected in `Vext`.

!!! note
    `Vext` can be given as a discretized array or as a function.
    In both cases, compatibility with the geometry of the functional must be ensured.

Throws a [`NotConvergedException`](@ref) if convergence could not be achieved.

# Arguments
- `solver::AbstractSolver=PicardIterationSolver()`: Solve method
- `tol::Number=1e-5`: Value of ``\\Vert \\Delta \\rho \\Vert_\\infty`` for which convergence is declared. ``\\Delta \\rho`` is determined from the difference of right and left hand side of the DFT Euler-Lagrange equation.
- `maxiter::Integer=1000`: Maximum number of iterations
- `callbacks::Vector{<:AbstractCallback}=AbstractCallback[]`: Callbacks that are invoked in each iteration

See also [Geometries](@ref), [Functionals](@ref), [Callbacks](@ref).
"""
function solve(functional::AbstractFunctional, Vext::Union{Array,Function}, μ::Number, β::Number=1; solver::AbstractSolver=PicardIterationSolver(), tol::Number=1e-5, maxiter::Integer=1000, callbacks::Vector{<:AbstractCallback}=AbstractCallback[])
    ρ = ρ_init(functional.geom)
    Vext = Vext_init(Vext, functional.geom)
    notvalid = boundarymask(functional.geom)
    applyboundary!(ρ, functional.geom, notvalid)
    ρ[Vext.==Inf] .= 0
    c₁ = c₁_func(functional)
    ρEL = zero(ρ)
    Δρ = zero(ρ)
    println("Starting iteration")
    i = 0
    for callback in callbacks
        init(callback)
    end
    while true
        ρEL .= exp.(-β .* (Vext .- μ) .+ c₁(ρ, β))
        Δρ .= ρEL .- ρ
        Δρ[notvalid] .= 0
        update!(ρ, solver, Δρ)
        applyboundary!(ρ, functional.geom, notvalid)
        clamp!(ρ, 0.0, Inf)
        Δρabsmax = norm(Δρ, Inf)
        callbackArgs = CallbackArgs(functional, ρ, Vext, μ, β, Δρabsmax, i)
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
            throw(NotConvergedException(i, Δρabsmax, ρ))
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
