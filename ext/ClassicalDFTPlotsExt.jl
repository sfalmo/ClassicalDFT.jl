module ClassicalDFTPlotsExt

using Plots: Plots, plot, plot!, gui
using ClassicalDFT: ClassicalDFT, AbstractCallback, AbstractGeometry, CallbackArgs, coordinates, geometry

function Plots.plot(geom::AbstractGeometry, a::AbstractArray, args...; kwargs...)
    plot(coordinates(geom), a, args...; kwargs...)
end

function Plots.plot!(p::Plots.Plot, geom::AbstractGeometry, a::AbstractArray, args...; kwargs...)
    plot!(p, coordinates(geom), a, args...; kwargs...)
end

struct PlotCallback <: AbstractCallback
    every::Int
    plot_kwargs
end

function ClassicalDFT.PlotCallback(; every::Int=1, plot_kwargs...)
    PlotCallback(every, plot_kwargs)
end

function (callback::PlotCallback)(args::CallbackArgs)
    if args.iteration % callback.every != 0
        return
    end
    p = plot(geometry(args.functional), args.ρ; callback.plot_kwargs...)
    display(p)
end

end # module ClassicalDFTPlotsExt
