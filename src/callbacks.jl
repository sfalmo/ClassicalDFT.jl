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
    PrintInfoCallback(quantities::Vector{Symbol}=[:iteration, :residue]; every::Int=1)

Print various `quantities` during minimization.
Possible symbols are `:iteration`, `:residue`, `:Ω`.
`every` sets the interval in terms of the iteration count to print output.
"""
struct PrintInfoCallback <: AbstractCallback
    quantities::Vector{Symbol}
    every::Int
    print_funcs::Dict{Symbol,Function}
    function PrintInfoCallback(quantities::Vector{Symbol}=[:iteration, :residue]; every::Int=10)
        print_funcs = Dict(
            :iteration => (args) -> args.iteration,
            :residue => (args) -> args.residue,
            :Ω => (args) -> Ω_func(args.functional)(args.ρ, args.Vext, args.μ, args.β),
        )
        new(quantities, every, print_funcs)
    end
end

function init(callback::PrintInfoCallback)
    println(join(callback.quantities, "\t"))
end

function (callback::PrintInfoCallback)(args::CallbackArgs)
    if args.iteration % callback.every != 0
        return
    end
    values = []
    for q in callback.quantities
        push!(values, callback.print_funcs[q](args))
    end
    println(join(values, "\t"))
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
        new(layout, p)
    end
end

function init(callback::PlotCallback)
    display(callback.p)
end

function (callback::PlotCallback)(args::CallbackArgs)
    react!(callback.p, [plot_profile(args.functional.geom, args.ρ)], callback.layout)
end
