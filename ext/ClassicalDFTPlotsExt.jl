module ClassicalDFTPlotsExt

using Plots: Plots, plot, plot!, gui, heatmap!
using ClassicalDFT: ClassicalDFT, AbstractCallback, AbstractGeometry, CallbackArgs, coordinate_axes, coordinate_labels, geometry

function Plots.plot!(p::Plots.Plot, geom::AbstractGeometry, a::AbstractArray, args...; kwargs...)
    if length(coordinate_axes(geom)) == 1
        return plot!(p, coordinate_axes(geom)[1], a, args...; xlabel=coordinate_labels(geom)[1], kwargs...)
    else
        slice = :slice in keys(kwargs) ? kwargs[:slice] : (:, (1 for _ in 1:length(coordinate_axes(geom)) - 1)...)
        colon_mask = [s isa Colon for s in slice]
        n_colons = count(colon_mask)
        if n_colons == 1
            axis = findfirst(colon_mask)
            fix1 = findfirst(.!colon_mask)
            fix2 = findnext(.!colon_mask, fix1 + 1)
            xlabel = coordinate_labels(geom)[axis]
            title = "$(coordinate_labels(geom)[fix1])=$(coordinate_axes(geom)[fix1][slice[fix1]]), $(coordinate_labels(geom)[fix2])=$(coordinate_axes(geom)[fix2][slice[fix2]])"
            return plot!(p, coordinate_axes(geom)[axis], a[slice...], args...; xlabel, title, kwargs...)
        end
        if n_colons == 2
            axis1 = findfirst(colon_mask)
            axis2 = findnext(colon_mask, axis1 + 1)
            fix = findfirst(.!colon_mask)
            xlabel = coordinate_labels(geom)[axis1]
            ylabel = coordinate_labels(geom)[axis2]
            title = "$(coordinate_labels(geom)[fix])=$(coordinate_axes(geom)[fix][slice[fix]])"
            colorbar_title = :label in keys(kwargs) ? kwargs[:label] : nothing
            return heatmap!(p, coordinate_axes(geom)[axis1], coordinate_axes(geom)[axis2], a[slice...]', args...; aspect_ratio=1, xlabel, ylabel, title, colorbar_title, kwargs...)
        end
        throw(ArgumentError("the slice used for plotting must have one or two Colons"))
    end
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
    p = plot(geometry(args.functional), args.ρ; label="ρ", callback.plot_kwargs...)
    display(p)
end

end # module ClassicalDFTPlotsExt
