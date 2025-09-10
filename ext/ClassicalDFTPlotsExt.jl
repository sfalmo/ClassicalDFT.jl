module ClassicalDFTPlotsExt

using Plots: Plots, plot, plot!, gui
using ClassicalDFT: ClassicalDFT, AbstractCallback, AbstractGeometry, CallbackArgs, coordinate_axes, coordinate_labels, geometry

function Plots.plot!(p::Plots.Plot, geom::AbstractGeometry, a::AbstractArray, args...; kwargs...)
    if length(coordinate_axes(geom)) == 1
        return plot!(p, coordinate_axes(geom)[1], a, xlabel=coordinate_labels(geom)[1], args...; kwargs...)
    end
    throw(ArgumentError("plot! not implemented for geometries with more than one coordinate axis"))
end

function Plots.plot(geom::AbstractGeometry, a::AbstractArray, args...; kwargs...)
    p = plot()
    plot!(p, geom, a, args...; kwargs...)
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
    p = plot(geometry(args.functional), args.ρ, label="ρ"; callback.plot_kwargs...)
    display(p)
end

end # module ClassicalDFTPlotsExt
