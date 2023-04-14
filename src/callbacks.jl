using PlotlyJS

"""
    SleepCallback(seconds)

Sleep for `seconds` after each iteration step.
"""
struct SleepCallback <: AbstractCallback
    seconds::Number
end

function (callback::SleepCallback)(args::CallbackArgs)
    sleep(callback.seconds)
end

"""
    PrintInfoCallback()

Print count and residue after each iteration step.
"""
struct PrintInfoCallback <: AbstractCallback end

function (callback::PrintInfoCallback)(args::CallbackArgs)
    println("iteration $(args.iteration)")
    println("residue = $(args.residue)")
end

struct PrintΩCallback <: AbstractCallback end

"""
    PrintΩCallback()

Print the value of the grand potential.
"""
function (callback::PrintΩCallback)(args::CallbackArgs)
    Ω = Ω_func(args.functional)
    println("Ω = $(Ω(args.ρ, args.Vext, args.μ))")
end

"""
    PlotCallback(layout::Plotly.Layout=Plotly.Layout())

Show an interactive plot of the density profile.
"""
struct PlotCallback <: AbstractCallback
    layout
    p
    function PlotCallback(layout::Layout=Layout())
        p = plot(layout)
        display(p)
        new(layout, p)
    end
end

function (callback::PlotCallback)(args::CallbackArgs)
    react!(callback.p, [plot_profile(args.functional.geom, args.ρ)], callback.layout)
end
