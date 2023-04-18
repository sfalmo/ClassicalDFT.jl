using Printf
using PlotlyJS

function init(callback::AbstractCallback)
    # noop
end

"""
    SleepCallback(seconds)

Sleep for a time of `seconds` after each iteration step.
"""
struct SleepCallback <: AbstractCallback
    seconds::Number
end

function (callback::SleepCallback)(args::CallbackArgs)
    sleep(callback.seconds)
end

"""
    PrintInfoCallback(quantities::Vector{Symbol}=[:iteration, :Δρ]; every::Int=10)

Print various `quantities` during minimization.

Possible symbols are `:iteration`, `:Δρ`, `:Ω`.
`every` sets the interval in terms of the iteration count to print output.
"""
struct PrintInfoCallback <: AbstractCallback
    quantities::Vector{Symbol}
    every::Int
    print_funcs::Dict{Symbol,Function}
    function PrintInfoCallback(quantities::Vector{Symbol}=[:iteration, :Δρ]; every::Int=10)
        print_funcs = Dict(
            :iteration => (args) -> args.iteration,
            :Δρ => (args) -> args.Δρ,
            :Ω => (args) -> Ω_func(args.functional)(args.ρ, args.Vext, args.μ, args.β),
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
    PlotCallback(layout::Plotly.Layout=Plotly.Layout(); every::Int=1)

Show an interactive plot of the density profile.

`every` sets the interval in terms of the iteration count to update the plot.
"""
struct PlotCallback <: AbstractCallback
    layout
    p
    every::Int
    function PlotCallback(layout::Layout=Layout(); every::Int=1)
        p = plot(layout)
        new(layout, p)
    end
end

function init(callback::PlotCallback)
    display(callback.p)
end

function (callback::PlotCallback)(args::CallbackArgs)
    react!(callback.p, [plot_profile(args.functional.geom, args.ρ)], callback.layout)
end
