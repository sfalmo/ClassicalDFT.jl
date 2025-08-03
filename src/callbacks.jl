using Printf

"""
    init(callback::AbstractCallback)

Initialize callback.
Called once in [`solve`](@ref) before the start of the iteration.
Does nothing by default but can be specialized for subclasses.
"""
init(callback::AbstractCallback) = nothing

"""
    SleepCallback(seconds)

Sleep for a time of `seconds` after each iteration step.
"""
struct SleepCallback <: AbstractCallback
    seconds::Real
end

function (callback::SleepCallback)(args::CallbackArgs)
    sleep(callback.seconds)
end

"""
    PrintInfoCallback(quantities::Vector{Symbol}=[:iteration, :Δρabsmax]; every::Int=10)

Print various `quantities` during minimization.

Possible symbols are `:iteration`, `:Δρabsmax`, `:Ω`.
`every` sets the interval in terms of the iteration count to print output.
"""
struct PrintInfoCallback <: AbstractCallback
    quantities::Vector{Symbol}
    every::Int
    print_funcs::Dict{Symbol,Function}
    function PrintInfoCallback(quantities::Vector{Symbol}=[:iteration, :Δρabsmax]; every::Int=10)
        print_funcs = Dict(
            :iteration => (args) -> args.iteration,
            :Δρabsmax => (args) -> args.Δρabsmax,
            :Ω => (args) -> Ω_func(args.functional)(args.ρ, args.Vext, args.μ, args.T),
        )
        new(quantities, every, print_funcs)
    end
end

function init(callback::PrintInfoCallback)
    println(Printf.format(Printf.Format("%-15s"^length(callback.quantities)), callback.quantities...))
end

function (callback::PrintInfoCallback)(args::CallbackArgs)
    if args.iteration % callback.every != 0
        return
    end
    values = []
    for q in callback.quantities
        push!(values, callback.print_funcs[q](args))
    end
    println(Printf.format(Printf.Format("%-15g"^length(values)), values...))
end

"""
    PlotCallback(; every::Int=1)

Show an interactive plot of the density profile throughout the iteration.
`every` sets the interval in terms of the iteration count to update the plot.

!!! note
    `Plots` must be installed to use this callback.
"""
PlotCallback(args...; kwargs...) = error("You must install Plots to use PlotCallback")
