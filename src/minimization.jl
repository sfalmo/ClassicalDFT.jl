function Vext_init(Vext::AbstractArray, geom::AbstractGeometry)
    size(Vext) == size(coordinates(geom)) || throw(ArgumentError("Vext must match the coordinates of the geometry"))
    Vext
end

Vext_init(Vext::Function, geom::AbstractGeometry) = Vext.(coordinates(geom))

"""
    update!(ρ::AbstractArray, solver::AbstractSolver, ρEL::AbstractArray)

Update the density profile `ρ` according to the solve method `solver` with given difference `Δρ` of right and left hand side of the Euler-Lagrange equation.

See also [`solve`](@ref).
"""
update!(ρ::AbstractArray, solver::AbstractSolver, Δρ::AbstractArray) = error("To be implemented by concrete solver")

"""
    solve(functional::AbstractFunctional; <keyword arguments>)

Return the density profile ``\\rho(\\vec{r})`` from self-consistent solution of the Euler-Lagrange equation

``\\rho(\\vec{r}) = A \\exp\\left(-\\beta V_\\mathrm{ext}(\\vec{r}) + c_1(\\vec{r}; [\\rho])\\right)``

of classical DFT.
The direct correlation function ``c_1(\\vec{r}; [\\rho])`` is evaluated via the given `functional`.
The prefactor ``A`` is determined either from the chemical potential ``\\mu`` according to ``A = \\exp(\\beta \\mu)`` or from the target mean density ``\\bar{\\rho}``, in which case ``A`` sets the normalization.
Specify either `μ` or `ρ̄` as a keyword argument.

!!! note
    If no solution was found, the function returns `nothing`.
    In this case, it might help to increase `maxiter` or to change the `solver`.

# Arguments
- `Vext::Union{AbstractArray,Function}=zero`: External potential which must be compatible with the underlying geometry of the functional
- `T::Real=1.0`: Temperature
- `μ::Union{Number, Missing}`: Chemical potential
- `ρ̄::Union{Number, Missing}`: Mean density
- `solver::AbstractSolver=PicardIterationSolver()`: Solve method
- `tol::Real=1e-5`: Value of ``\\Vert \\Delta \\rho \\Vert_\\infty`` for which convergence is declared. ``\\Delta \\rho`` is determined from the difference of right and left hand side of the Euler-Lagrange equation.
- `maxiter::Integer=1000`: Maximum number of iterations
- `callbacks::Vector{<:AbstractCallback}=AbstractCallback[]`: Callbacks that are invoked in each iteration

See also [Geometries](@ref), [Functionals](@ref), [Callbacks](@ref).
"""
function solve(functional::AbstractFunctional; Vext::Union{AbstractArray,Function}=zero, T::Real=1.0, μ::Union{Number,Missing}=missing, ρ̄::Union{Number,Missing}=missing, ρ_init::Function=zero, solver::AbstractSolver=PicardIterationSolver(), tol::Real=1e-5, maxiter::Integer=1000, callbacks::Vector{<:AbstractCallback}=AbstractCallback[])
    if ismissing(μ) && ismissing(ρ̄)
        error("Provide a value for either μ or ρ̄")
    end
    if !ismissing(μ) && !ismissing(ρ̄)
        error("Specify only one of μ or ρ̄")
    end
    Vext = floattype(functional).(Vext_init(Vext, functional.geom))
    ρ = floattype(functional).(ρ_init.(coordinates(functional.geom)))
    c₁ = c₁_func(functional)
    notvalid = boundarymask(functional.geom)
    applyboundary!(ρ, functional.geom, notvalid)
    integrate = integrate_func(functional.geom)
    for callback in callbacks
        init(callback)
    end
    iteration_loop!(ρ, functional, c₁, notvalid, integrate, Vext, T, μ, ρ̄, solver, tol, maxiter, callbacks)
end

function iteration_loop!(ρ, functional, c₁, notvalid, integrate, Vext, T, μ, ρ̄, solver, tol, maxiter, callbacks)
    ρEL = zero(ρ)
    Δρ = zero(ρ)
    c₁buf = zero(ρ)
    V = volume(functional.geom)
    βVext = Vext ./ T
    βμ = μ / T
    i = 0
    println("Starting iteration")
    while true
        c₁buf .= c₁(ρ, T)
        ρEL .= exp.(c₁buf .- βVext)
        if !ismissing(μ)
            A = exp(βμ)
        end
        if !ismissing(ρ̄)
            A = ρ̄ * V / integrate(ρEL)
        end
        ρEL .*= A
        Δρ .= ρEL .- ρ
        fill!(view(Δρ, notvalid), 0)
        update!(ρ, solver, Δρ)
        applyboundary!(ρ, functional.geom, notvalid)
        clamp!(ρ, 0, Inf)
        Δρabsmax = norm(Δρ, Inf)
        callbackArgs = CallbackArgs(functional, ρ, Vext, T, μ, ρ̄, Δρ, Δρabsmax, i)
        for callback in callbacks
            callback(callbackArgs)
        end
        if Δρabsmax < tol
            print("Solver ")
            printstyled("converged", color=:green)
            println(" after $(i) iterations (‖Δρ‖ = $(Δρabsmax))")
            return ρ
        end
        i += 1
        if !isfinite(Δρabsmax) || i >= maxiter
            print("Solver ")
            printstyled("did not converge", color=:red)
            println(" after $(i) iterations (‖Δρ‖ = $(Δρabsmax) > $(tol))")
            return nothing
        end
    end
end

"""
    PicardIterationSolver(; α=0.05, adaptive=false, αmin=0.001)

Construct a solver that uses Picard iteration with mixing parameter `α`.

One iteration step has the form

``\\rho \\leftarrow (1 - \\alpha) \\rho + \\alpha \\rho_\\mathrm{EL}``

where ``\\rho_\\mathrm{EL}`` is determined by evaluating the right hand side of the Euler-Lagrange equation with ``\\rho``.

If `adaptive` is `true`, the solver will reduce ``α`` based on the value of ``\\Vert \\rho_\\mathrm{EL} - \\rho \\Vert_\\infty`` (but no lower than `αmin`) to ensure stability, especially during the first few iterations.
"""
struct PicardIterationSolver{T<:Real} <: AbstractSolver
    α::T
    adaptive::Bool
    αmin::T
    function PicardIterationSolver(; α::Real=0.05, adaptive::Bool=false, αmin::Real=0.001)
        α, αmin = promote(α, αmin)
        new{typeof(α)}(α, adaptive, αmin)
    end
end

function update!(ρ::AbstractArray, solver::PicardIterationSolver, Δρ::AbstractArray)
    α = solver.α
    if solver.adaptive
        α *= 1 / (norm(Δρ, Inf) + 1)
        α += solver.αmin
    end
    ρ .+= α .* Δρ
end
