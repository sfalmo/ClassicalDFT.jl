module ClassicalDFTPlotsExt

using Plots: Plots, plot, plot!, gui
using ClassicalDFT: ClassicalDFT, AbstractCallback, AbstractGeometry, CallbackArgs, coordinates

Plots.plot(geom::AbstractGeometry, a::AbstractArray, args...; kwargs...) = plot(coordinates(geom), a, args...; kwargs...)

Plots.plot!(p::Plots.Plot, geom::AbstractGeometry, a::AbstractArray, args...; kwargs...) = plot!(p, coordinates(geom), a, args...; kwargs...)

struct PlotCallback <: AbstractCallback
    every::Int
end

function ClassicalDFT.PlotCallback(; every::Int=1)
    PlotCallback(every)
end

function (callback::PlotCallback)(args::CallbackArgs)
    plot(args.functional.geom, args.ρ)
    gui()
end

end # module ClassicalDFTPlotsExt
