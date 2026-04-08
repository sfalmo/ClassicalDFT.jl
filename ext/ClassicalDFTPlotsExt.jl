module ClassicalDFTPlotsExt

using Plots: Plots, plot, plot!, gui, heatmap!
using ClassicalDFT: ClassicalDFT, AbstractCallback, AbstractGeometry, CallbackArgs, coordinate_axes, coordinate_labels, geometry

function Plots.plot!(p::Plots.Plot, geom::AbstractGeometry, a::AbstractArray, args...; kwargs...)
    if length(coordinate_axes(geom)) == 1
        return plot!(p, coordinate_axes(geom)[1], a, args...; xlabel=coordinate_labels(geom)[1], kwargs...)
    else
        kwargs = Dict(kwargs) # to make it mutable
        default_slice = (:, (l÷2 for l in length.(coordinate_axes(geom))[2:end])...)
        slice = pop!(kwargs, :slice, default_slice)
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
            colorbar_title = pop!(kwargs, :label, nothing)
            return heatmap!(p, coordinate_axes(geom)[axis1], coordinate_axes(geom)[axis2], a[slice...]', args...; aspect_ratio=1, xlabel, ylabel, title, colorbar_title, kwargs...)
        end
        throw(ArgumentError("the slice used for plotting must have one or two Colons"))
    end
end

function Plots.plot(geom::AbstractGeometry, a::AbstractArray, args...; kwargs...)
    p = plot(args...; kwargs...)
    plot!(p, geom, a, args...; kwargs...)
end

struct PlotCallback <: AbstractCallback
    every::Int
    ref_p
    plot_kwargs
end

function ClassicalDFT.PlotCallback(; every::Int=1, plot_kwargs...)
    p = plot()
    PlotCallback(every, Ref(p), plot_kwargs)
end

function ClassicalDFT.init(callback::PlotCallback)
    display(callback.ref_p[])
end

function (callback::PlotCallback)(args::CallbackArgs)
    if args.iteration % callback.every != 0
        return
    end
    # Some hacks are required if the PlotlyJS backend is used to update the plot in-place
    if callback.ref_p[].backend isa Plots.PlotlyJSBackend
        empty!(callback.ref_p[].series_list)
        callback.ref_p[].n = 0
        empty!(callback.ref_p[].subplots[1].series_list)
        callback.ref_p[].subplots[1].primary_series_count = 0
    else
        callback.ref_p[] = plot()
    end
    p = plot!(callback.ref_p[], geometry(args.functional), args.ρ[1]; label="ρ[1]", callback.plot_kwargs...)
    for s in 2:length(args.ρ)
        plot!(callback.ref_p[], geometry(args.functional), args.ρ[s]; label="ρ[$s]", callback.plot_kwargs...)
    end
    if callback.ref_p[].backend isa Plots.PlotlyJSBackend
        Plots.PlotlyJS.react!(callback.ref_p[].o, Plots.plotly_series(p) .|> Plots.PlotlyJS.PlotlyBase.GenericTrace, Plots.PlotlyJS.Layout(; Plots.plotly_layout(p)...))
    else
        display(callback.ref_p[])
    end
end

end # module ClassicalDFTPlotsExt
