function ρ_init(functional; ρb=0.5)
    ρ = similar(functional.geom)
    fill!(ρ, ρb)
end

"""
    solve(functional::AbstractFunctional, Vext::Array, μ::Number, β::Number=1; <keyword arguments>)

Solve the DFT Euler-Lagrange equation

``\\rho(\\vec{r}) = \\exp\\left(-\\beta (V_\\mathrm{ext}(\\vec{r}) - \\mu) + c_1[\\rho](\\vec{r})\\right)``

and return the density profile ``\\rho(\\vec{r})``.
The direct correlation function ``c_1[\\rho](\\vec{r})`` is evaluated via the given `functional` and the external potential ``V_\\mathrm{ext}(\\vec{r})`` is expected as a discretized array in `Vext`.

# Arguments
- `solver::AbstractSolver=PicardIterationSolver()`: Solve method
- `tol::Number=1e-5`: Value of ``\\Vert \\Delta \\rho \\Vert_\\infty`` for which convergence is declared. ``\\Delta \\rho`` is determined from the difference of right and left hand side of the DFT Euler-Lagrange equation.
- `maxiter::Integer=1000`: Maximum number of iterations
- `callbacks::Vector{<:AbstractCallback}=AbstractCallback[]`: Callbacks that are invoked in each iteration

See also [Geometries](@ref), [Functionals](@ref), [Callbacks](@ref).
"""
function solve(functional::AbstractFunctional, Vext::Array, μ::Number, β::Number=1; solver::AbstractSolver=PicardIterationSolver(), tol::Number=1e-5, maxiter::Integer=1000, callbacks::Vector{<:AbstractCallback}=AbstractCallback[])
    ρ = ρ_init(functional)
    Δρ = zero(ρ)
    valid = .!bcmask(functional.geom)
    c₁ = c₁_func(functional)
    for callback in callbacks
        init(callback)
    end
    for i in 1:maxiter
        update!(ρ, Δρ, c₁, Vext, μ, β; solver)
        applybc!(ρ, functional.geom)
        clamp!(ρ, 0.0, Inf)
        Δρabsmax = maximum(abs.(Δρ[valid]))
        callbackArgs = CallbackArgs(functional, ρ, Vext, μ, β, Δρabsmax, i)
        for callback in callbacks
            callback(callbackArgs)
        end
        if Δρabsmax < tol
            println("Solver converged ($(i) iterations, |Δρ| = $(Δρabsmax))")
            break
        end
    end
    ρ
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

function update!(ρ::Array, Δρ::Array, c₁::Function, Vext::Array, μ::Number, β::Number; solver::PicardIterationSolver)
    ρnew = exp.(-β .* (Vext .- μ) .+ c₁(ρ, β))
    ρ .= (1.0 .- solver.α) .* ρ .+ solver.α .* ρnew
    Δρ .= ρnew .- ρ
end
