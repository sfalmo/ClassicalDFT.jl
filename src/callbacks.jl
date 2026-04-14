struct CallbackArgs{F,T,A,I}
    functional::F
    ρ::Tuple{A}
    Vext::Tuple{A}
    T::T
    μ::Tuple{T}
    ρ̄::Tuple{T}
    ΔρEL::Tuple{A}
    ΔρELabsmax::Tuple{T}
    iteration::I
end

CallbackArgs(; functional, ρ, Vext, T, μ, ρ̄, ΔρEL, ΔρELabsmax, iteration) = CallbackArgs(functional, ρ, Vext, T, μ, ρ̄, ΔρEL, ΔρELabsmax, iteration)

"""
    init(callback::AbstractCallback)

Initialize callback.
Called once in [`solve`](@ref) before the start of the iteration.
Does nothing by default but can be specialized for subtypes.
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
    PrintCallback(quantities::Vector{<:String}=["iteration", "‖ΔρEL‖"]; every::Int=1, colwidth::Int=15, io::IO=stdout)

Print various `quantities` during iteration.

Possible elements of `quantities` are `"iteration"`, `"‖ΔρEL‖"` (or `"ΔρELabsmax"`), `"Ω"`, `"μ"`, `"ρ̄"`.
`every` sets the interval in terms of the iteration count to print output.
`colwidth` sets the column width in terms of the number of characters.
`io` specifies the output stream to use (this is stdout by default, but could also be a writeable file stream for instance).
"""
struct PrintCallback <: AbstractCallback
    quantities::Vector{<:String}
    print_funcs::Dict{<:String,Function}
    every::Int
    colwidth::Int
    io::Union{<:IO,Nothing}
    function PrintCallback(quantities::Vector{<:String}=["iteration", "‖ΔρEL‖"]; every::Int=1, colwidth::Int=15, io::IO=stdout)
        replace!(quantities, "ΔρELabsmax" => "‖ΔρEL‖")
        print_funcs = Dict(
            "iteration" => args -> args.iteration,
            "‖ΔρEL‖" => args -> args.ΔρELabsmax,
            "Ω" => args -> Ω_func(args.functional)(args.ρ, args.Vext, args.μ, args.T),
            "μ" => args -> args.μ,
            "ρ̄" => args -> args.ρ̄,
        )
        quantities ⊆ keys(print_funcs) || throw(ArgumentError("quantities must be ⊆ $(keys(print_funcs))"))
        # This stdout cludge is necessary to make the docs build correctly: https://github.com/JuliaDocs/IOCapture.jl?tab=readme-ov-file#separately-stored-stdout-or-stderr-objects
        new(quantities, print_funcs, every, colwidth, io === stdout ? nothing : io)
    end
end

PrintCallback(quantities::String...; kwargs...) = PrintCallback(collect(quantities); kwargs...)

function init(callback::PrintCallback)
    println(isnothing(callback.io) ? stdout : callback.io, Printf.format(Printf.Format("%-$(callback.colwidth)s"^length(callback.quantities)), callback.quantities...))
end

function (callback::PrintCallback)(args::CallbackArgs)
    if args.iteration % callback.every != 0
        return
    end
    io = isnothing(callback.io) ? stdout : callback.io
    outstr = ""
    for q in callback.quantities
        value = callback.print_funcs[q](args)
        outstr *= if value isa Tuple
            w = callback.colwidth ÷ (length(value) + 1)
            join((Printf.format(Printf.Format("%-$(w)g"), v) for v in value), ",")
        else
            Printf.format(Printf.Format("%-$(callback.colwidth)g"), value)
        end
    end
    println(io, outstr)
end

"""
    PlotCallback(; every::Int=1, plot_kwargs...)

Show an interactive plot of the density profile throughout the iteration.
`every` sets the interval in terms of the iteration count to update the plot.
The remaining keyword arguments are forwarded to [`plot`](https://docs.juliaplots.org/stable/api/#RecipesBase.plot).

!!! note
    [`Plots`](https://docs.juliaplots.org/stable/) must be installed and loaded to use this callback.
    The [backends](https://docs.juliaplots.org/stable/backends/) `GR`, `PythonPlot`, and `PlotlyJS` are supported.
"""
PlotCallback(args...; kwargs...) = error("Plots must be installed and loaded to use PlotCallback")
