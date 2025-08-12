using LinearAlgebra

function Vext_init(Vext::AbstractArray, geom::AbstractGeometry)
    size(Vext) == size(coordinates(geom)) || throw(ArgumentError("Vext must match the coordinates of the geometry"))
    Vext
end

Vext_init(Vext::Function, geom::AbstractGeometry) = Vext.(coordinates(geom))

"""
    update!(ρ::AbstractArray, solver::AbstractSolver, Δρ::AbstractArray)

Update the density profile `ρ` according to the solve method `solver` with given difference `Δρ` of right and left hand side of the Euler-Lagrange equation.

See also [`solve`](@ref).
"""
update!(ρ::AbstractArray, solver::AbstractSolver, Δρ::AbstractArray) = error("to be implemented by concrete solver")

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
- `μ::Union{Number, Missing}=missing`: Chemical potential
- `ρ̄::Union{Number, Missing}=missing`: Mean density
- `solver::AbstractSolver=PicardSolver(functional.geom)`: Solve method
- `tol::Real=max(1e-8, eps(100 * one(floattype(functional))))`: Value of ``\\Vert \\Delta \\rho \\Vert_\\infty`` for which convergence is declared. ``\\Delta \\rho`` is determined from the difference of right and left hand side of the Euler-Lagrange equation.
- `maxiter::Integer=10000`: Maximum number of iterations
- `callbacks::Vector{<:AbstractCallback}=AbstractCallback[]`: Callbacks that are invoked in each iteration

See also [Geometries](@ref), [Functionals](@ref), [Callbacks](@ref).
"""
function solve(functional::AbstractFunctional; Vext::Union{AbstractArray,Function}=zero, T::Real=1.0, μ::Union{Number,Missing}=missing, ρ̄::Union{Number,Missing}=missing, ρ_init::Function=zero, solver::AbstractSolver=PicardSolver(functional.geom), tol::Real=max(1e-8, eps(100 * one(floattype(functional)))), maxiter::Integer=10000, callbacks::Vector{<:AbstractCallback}=AbstractCallback[])
    if ismissing(μ) && ismissing(ρ̄)
        error("provide a value for either μ or ρ̄")
    end
    if !ismissing(μ) && !ismissing(ρ̄)
        error("specify only one of μ or ρ̄")
    end
    geom = functional.geom
    Vext = floattype(functional).(Vext_init(Vext, geom))
    ρ = floattype(functional).(ρ_init.(coordinates(geom)))
    c₁ = c₁_func(functional)
    boundary_to_zero!(ρ, geom)
    integrate = integrate_func(geom)
    @info "starting iteration"
    iteration_loop!(ρ, functional, c₁, integrate, Vext, T, μ, ρ̄, solver, tol, maxiter, callbacks)
end

function iteration_loop!(ρ, functional, c₁, integrate, Vext, T, μ, ρ̄, solver, tol, maxiter, callbacks)
    geom = functional.geom
    d = total_dims(geom)
    σ = functional.σ
    ρEL = zero(ρ)
    Δρ = zero(ρ)
    V = volume(geom)
    βVext = Vext ./ T
    βμ_fix = μ / T
    ρ̄_fix = ρ̄
    foreach(init, callbacks)
    i = 0
    while true
        ρEL .= exp.(c₁(ρ, T) .- βVext) ./ σ^d
        if !ismissing(βμ_fix)
            A = exp(βμ_fix)
        end
        if !ismissing(ρ̄_fix)
            A = ρ̄_fix * V / integrate(ρEL)
        end
        ρEL .*= A
        Δρ .= ρEL .- ρ
        μ = T * log(A)
        boundary_to_zero!(Δρ, geom)
        update!(ρ, solver, Δρ)
        boundary_to_zero!(ρ, geom)
        clamp!(ρ, 0, Inf)
        ρ̄ = integrate(ρ) / V
        Δρabsmax = norm(Δρ, Inf)
        if !isempty(callbacks)
            callback_args = CallbackArgs(functional, ρ, Vext, T, μ, ρ̄, Δρ, Δρabsmax, i)
            foreach(callback -> callback(callback_args), callbacks)
        end
        if Δρabsmax < tol
            @info "converged after $(i) iterations (‖Δρ‖ = $(Δρabsmax))"
            return ρ
        end
        i += 1
        if !isfinite(Δρabsmax) || i >= maxiter
            @error "did not converge after $(i) iterations (‖Δρ‖ = $(Δρabsmax) > $(tol))"
            return nothing
        end
    end
end

"""
    PicardSolver(geom::AbstractGeometry; α=0.05, adaptive=false, αmin=0.001)

Construct a solver in the geometry `geom` that uses Picard iteration with mixing parameter `α`.

One iteration step has the form

``\\rho \\leftarrow (1 - \\alpha) \\rho + \\alpha \\rho_\\mathrm{EL}``

where ``\\rho_\\mathrm{EL}`` is determined by evaluating the right hand side of the Euler-Lagrange equation with ``\\rho``.

If `adaptive` is `true`, the solver will reduce ``α`` based on the value of ``\\Vert \\Delta \\rho \\Vert_\\infty`` (but no lower than `αmin`) to ensure stability, which might be useful especially during the first few iterations.

!!! note
    If the iteration fails, try a lower value of `α`.
"""
struct PicardSolver{T<:Real,Geom<:AbstractGeometry{T}} <: AbstractSolver{T,Geom}
    α::T
    adaptive::Bool
    αmin::T
    function PicardSolver(geom::Geom; α::Real=0.05, adaptive::Bool=false, αmin::Real=0.001) where {T<:Real,Geom<:AbstractGeometry{T}}
        new{T,Geom}(α, adaptive, αmin)
    end
end

function update!(ρ::AbstractArray, solver::PicardSolver, Δρ::AbstractArray)
    α = solver.α
    if solver.adaptive
        α *= 1 / (norm(Δρ, Inf) + 1)
        α += solver.αmin
    end
    ρ .+= α .* Δρ
end

"""
    AndersonSolver(geom; m=10, β=0.5)

Construct a solver in the geometry `geom` that uses Anderson acceleration with maximum history size `m` and damping factor `β`.

!!! note
    If the iteration fails, try a higher value of `β`.
"""
struct AndersonSolver{T<:Real,Geom<:AbstractGeometry{T}} <: AbstractSolver{T,Geom}
    m::Int
    β::T
    ρs::Vector{<:AbstractArray{T}}
    Δρs::Vector{<:AbstractArray{T}}
    G::Matrix{T}
    function AndersonSolver(geom::Geom; m::Int=10, β::Real=0.5) where {T<:Real,Geom<:AbstractGeometry{T}}
        rs = coordinates(geom)
        new{T,Geom}(m, β, typeof(rs)[], typeof(rs)[], zeros(T, m + 1, m + 1))
    end
end

function Gij(solver::AndersonSolver, i, j, mk)
    if i == mk + 1 && j == mk + 1
        return 0.0
    end
    if i == mk + 1 || j == mk + 1
        return 1.0
    end
    mapreduce(*, +, solver.Δρs[i], solver.Δρs[j])
end

function update!(ρ::AbstractArray, solver::AndersonSolver, Δρ::AbstractArray)
    if length(solver.ρs) == solver.m
        popfirst!(solver.ρs)
        popfirst!(solver.Δρs)
    end
    push!(solver.ρs, copy(ρ))
    push!(solver.Δρs, copy(Δρ))
    mk = length(solver.ρs)
    for i in 1:mk+1, j in 1:mk+1
        solver.G[i, j] = Gij(solver, i, j, mk)
    end
    α0 = zeros(mk + 1)
    α0[mk+1] = 1.0
    αs = view(solver.G, 1:mk+1, 1:mk+1) \ α0
    fill!(ρ, zero(eltype(ρ)))
    for i in 1:mk
        ρ .+= αs[i] .* (solver.ρs[i] .+ solver.β .* solver.Δρs[i])
    end
    ρ
end
