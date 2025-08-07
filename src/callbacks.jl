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
    PrintCallback(quantities::Vector{<:String}=["iteration", "‖Δρ‖"]; every::Int=10, io::IO=stdout)

Print various `quantities` during minimization.

Possible elements of `quantities` are `"iteration"`, `"‖Δρ‖"`, `"Ω"`, `"μ"`, `"ρ̄"`.
`every` sets the interval in terms of the iteration count to print output.
`io` specifies the output stream to use (this is stdout by default, but could also be a writeable file stream for instance).
"""
struct PrintCallback <: AbstractCallback
    quantities::Vector{<:String}
    print_funcs::Dict{<:String,Function}
    every::Int
    io::Union{<:IO,Nothing}
    function PrintCallback(quantities::Vector{<:String}=["iteration", "‖Δρ‖"]; every::Int=10, io::IO=stdout)
        print_funcs = Dict(
            "iteration" => args -> args.iteration,
            "‖Δρ‖" => args -> args.Δρabsmax,
            "Ω" => args -> Ω_func(args.functional)(args.ρ, args.Vext, args.μ, args.T),
            "μ" => args -> args.μ,
            "ρ̄" => args -> args.ρ̄,
        )
        quantities ⊆ keys(print_funcs) || throw(ArgumentError("quantities must be ⊆ $(keys(print_funcs))"))
        new(quantities, print_funcs, every, io === stdout ? nothing : io)
    end
end

PrintCallback(quantities::String...; kwargs...) = PrintCallback(collect(quantities); kwargs...)

function init(callback::PrintCallback)
    println(isnothing(callback.io) ? stdout : callback.io, Printf.format(Printf.Format("%-15s"^length(callback.quantities)), callback.quantities...))
end

function (callback::PrintCallback)(args::CallbackArgs)
    if args.iteration % callback.every != 0
        return
    end
    values = []
    for q in callback.quantities
        push!(values, callback.print_funcs[q](args))
    end
    println(isnothing(callback.io) ? stdout : callback.io, Printf.format(Printf.Format("%-15g"^length(values)), values...))
end

"""
    PlotCallback(; every::Int=1, plot_kwargs...)

Show an interactive plot of the density profile throughout the iteration.
`every` sets the interval in terms of the iteration count to update the plot.
The remaining keyword arguments are forwarded to `plot`.

!!! note
    `Plots` must be installed to use this callback.
"""
PlotCallback(args...; kwargs...) = error("Plots must be installed to use PlotCallback")
