using PlotlyJS

struct SleepCallback <: AbstractCallback
    seconds::Number
end

function(callback::SleepCallback)(args::CallbackArgs)
    sleep(callback.seconds)
end

struct PrintInfoCallback <: AbstractCallback end

function (callback::PrintInfoCallback)(args::CallbackArgs)
    println("iteration $(args.iteration)")
    println("residue = $(args.residue)")
end

struct PrintΩCallback <: AbstractCallback end

function (callback::PrintΩCallback)(args::CallbackArgs)
    Ω = Ω_func(args.functional)
    println("Ω = $(Ω(args.ρ, args.Vext, args.μ))")
end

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
    react!(callback.p, [ρ_plot(args.functional.geom, args.ρ)], callback.layout)
end
