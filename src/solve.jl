function ρ_init(functional; ρb=0.5)
    ρ = similar(functional.geom)
    fill!(ρ, ρb)
end

"""
    PicardIterationSolver(; α=0.05)

Construct a solver that uses Picard iteration with mixing parameter `α`.
One iteration step has the form

``\\rho_{i+1} = (1 - \\alpha) \\rho_i + \\alpha \\rho_\\mathrm{new}``

where ``\\rho_\\mathrm{new}`` is determined by evaluating the right hand side of the DFT Euler-Lagrange equation with ``\\rho_i``.
"""
struct PicardIterationSolver <: AbstractSolver
    α
    function PicardIterationSolver(; α=0.05)
        new(α)
    end
end

"""
    solve(functional::AbstractFunctional, Vext::AbstractArray, μ::Number; <keyword arguments>)

Solve the DFT Euler-Lagrange equation

``\\rho(\\vec{r}) = \\exp\\left(-\\beta (V_\\mathrm{ext}(\\vec{r}) - \\mu) + c_1(\\vec{r}, [\\rho])\\right)``

and return the density profile ``\\rho(\\vec{r})``.
The direct correlation function ``c_1(\\vec{r}, [\\rho])`` is evaluated via the given `functional` and the external potential ``V_\\mathrm{ext}(\\vec{r})`` is expected as a discretized array in `Vext`.

# Arguments
- `solver::AbstractSolver=PicardIterationSolver()`: Solve method
- `tol::Number=1e-5`: Value of ``\\Vert \\rho_\\mathrm{new} - \\rho_\\mathrm{old} \\Vert_\\infty`` for which convergence is declared
- `maxiter::Integer=1000`: Maximum number of iterations
- `callbacks::Vector{<:AbstractCallback}=AbstractCallback[]`: Callbacks which are invoked in each iteration

See also [Functionals](@ref), [Solve methods](@ref), [Callbacks](@ref).
"""
function solve(functional::AbstractFunctional, Vext::AbstractArray, μ::Number; solver::AbstractSolver=PicardIterationSolver(), tol::Number=1e-5, maxiter::Integer=1000, callbacks::Vector{<:AbstractCallback}=AbstractCallback[])
    ρ = ρ_init(functional)
    Vext[Vextinf(functional.geom)] .= Inf
    ρ[Vext.==Inf] .= 0
    for i = 1:maxiter
        residue = update!(ρ, functional, Vext, μ; solver)
        clamp!(ρ, 0.0, Inf)
        callbackArgs = CallbackArgs(functional, ρ, Vext, μ, residue, i)
        for callback in callbacks
            callback(callbackArgs)
        end
        if residue < tol
            println("Solver converged")
            break
        end
    end
    ρ
end

function update!(ρ::AbstractArray, functional::AbstractFunctional, Vext::AbstractArray, μ::Number; solver::PicardIterationSolver)
    c₁ = c₁_func(functional)
    ρnew = exp.(-(Vext .- μ) + c₁(ρ))
    ρ .= (1.0 - solver.α) * ρ + solver.α * ρnew
    maximum(abs.((ρnew-ρ)[isfinite.(Vext)]))
end
