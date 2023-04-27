"""
    NotConvergedException(iterations, Δρabsmax)

The solver did not converge after `iterations` with a remaining residue of `Δρabsmax`.

See also [`solve`](@ref).
"""
struct NotConvergedException <: Exception
    iterations::Number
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

Update the density profile `ρ` according to the solve method `solver` with given right hand side `ρEL` of the DFT Euler-Lagrange equation.

See also [`solve`](@ref).
"""
update!(ρ::Array, solver::AbstractSolver, ρEL::Array) = error("To be implemented by concrete solver")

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
    ρ[Vext.==Inf] .= 0
    c₁ = c₁_func(functional)
    ρEL = zero(ρ)
    Δρ = zero(ρ)
    notvalid = boundarymask(functional.geom)
    println("Starting iteration")
    i = 0
    for callback in callbacks
        init(callback)
    end
    while true
        ρEL .= c₁(ρ, β)
        ρEL .= exp.(-β .* (Vext .- μ) .+ ρEL)
        update!(ρ, solver, ρEL)
        Δρ .= ρ .- ρEL
        Δρ[notvalid] .= 0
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
    PicardIterationSolver(; α=0.05)

Construct a solver that uses Picard iteration with mixing parameter `α`.

One iteration step has the form

``\\rho \\leftarrow (1 - \\alpha) \\rho + \\alpha \\rho_\\mathrm{EL}``

where ``\\rho_\\mathrm{EL}`` is determined by evaluating the right hand side of the DFT Euler-Lagrange equation with ``\\rho``.
"""
struct PicardIterationSolver <: AbstractSolver
    α
    function PicardIterationSolver(; α=0.05)
        new(α)
    end
end

function update!(ρ::Array, solver::PicardIterationSolver, ρEL::Array)
    ρ .= (1.0 .- solver.α) .* ρ .+ solver.α .* ρEL
end
