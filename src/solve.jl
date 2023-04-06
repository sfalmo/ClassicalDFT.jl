function ρ_init(functional; ρb=0.5)
    ρ = similar(functional.geom)
    fill!(ρ, ρb)
end

struct PicardIterationSolver <: AbstractSolver
    α
    function PicardIterationSolver(; α=0.05)
        new(α)
    end
end

function solve(functional::AbstractFunctional, Vext::AbstractArray, μ::Number; solver::AbstractSolver=PicardIterationSolver(), tol::Number=1e-5, maxiter::Integer=1000, callbacks=[])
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
    maximum(abs.((ρnew - ρ)[isfinite.(Vext)]))
end
