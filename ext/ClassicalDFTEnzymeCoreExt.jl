module ClassicalDFTEnzymeCoreExt

using EnzymeCore: EnzymeRules, ReverseMode, Const, Duplicated, Active, make_zero, make_zero!, autodiff
using EnzymeCore.EnzymeRules: AugmentedReturn, FwdConfigWidth, RevConfigWidth
using StaticArrays
using ClassicalDFT: ClassicalDFT, AbstractGeometry, AbstractFunctional, Convplan, conv!, Fexc_func, geometry, nspecies, volume_element

# We have to provide a custom rule for convolutions as these will in general use FFTs internally, which Enzyme cannot differentiate at the moment.
# All this mess below basically tells Enzyme that ∂(f ⋆ g) = ∂f ⋆ g + f ⋆ ∂g, i.e. that the product rule applies.
# The implementations need to be general enough to accept scalar- and vector-valued functions f and g and to pass on any additional (keyword) arguments that are given to conv!.

EnzymeRules.inactive_type(::Type{<:Convplan}) = true
EnzymeRules.inactive_kwarg(func::typeof(conv!), args...; kwargs...) = nothing

function EnzymeRules.forward(config::FwdConfigWidth{1}, func::Const{typeof(conv!)}, ::Type{Const{Nothing}}, result::Union{Const,Duplicated}, ::Const{Type{Geom}}, fs::Union{Const,Duplicated}, gs::Union{Const,Duplicated}, args...; kwargs...) where {Geom<:AbstractGeometry}
    if !(result isa Const)
        make_zero!(result.dval)
        if !(fs isa Const)
            func.val(result.val, Geom, fs.dval, gs.val, getproperty.(args, :val)...; kwargs...)
            result.dval .+= result.val
        end
        if !(gs isa Const)
            func.val(result.val, Geom, fs.val, gs.dval, getproperty.(args, :val)...; kwargs...)
            result.dval .+= result.val
        end
    end
    func.val(result.val, Geom, fs.val, gs.val, getproperty.(args, :val)...; kwargs...)
    nothing
end

function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(conv!)}, ::Type{Const{Nothing}}, result::Duplicated, ::Const{Type{Geom}}, fs::Duplicated, gs::Duplicated, args...; kwargs...) where {Geom<:AbstractGeometry}
    func.val(result.val, Geom, fs.val, gs.val, getproperty.(args, :val)...; kwargs...)
    AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config::RevConfigWidth{1}, func::Const{typeof(conv!)}, ::Type{Const{Nothing}}, tape, result::Duplicated, ::Const{Type{Geom}}, fs::Duplicated, gs::Duplicated, args...; kwargs...) where {Geom<:AbstractGeometry}
    dfs = similar(fs.dval)
    func.val(dfs, Geom, result.dval, gs.val, getproperty.(args, :val)...; kwargs...)
    fsign = eltype(gs.val) <: SVector ? -1.0 : 1.0
    fs.dval .+= fsign .* dfs
    dgs = similar(gs.dval)
    func.val(dgs, Geom, fs.val, result.dval, getproperty.(args, :val)...; kwargs...)
    gsign = eltype(fs.val) <: SVector ? -1.0 : 1.0
    gs.dval .+= gsign .* dgs
    make_zero!(result.dval)
    (nothing, nothing, nothing, nothing, (arg isa Active ? 0.0 : nothing for arg in args)...)
end

"""
    c1!_func(Mode::Enzyme.ReverseMode, functional::AbstractFunctional)

Return a function to evaluate the species-resolved one-body direct correlation functional ``c_{1,i}(\\vec{r}; [\\{\\rho_i\\}], T) = - \\beta \\delta F_\\mathrm{exc}([\\{\\rho_i\\}]) / \\delta \\rho_i(\\vec{r})`` according to the given `functional` using reverse-mode automatic differentiation of ``F_\\mathrm{exc}([\\{\\rho_i\\}])``.

!!! note
    [`Enzyme`](https://github.com/EnzymeAd/Enzyme.jl) must be installed and loaded to use this method.
"""
function ClassicalDFT.c1!_func(Mode::ReverseMode, functional::AbstractFunctional)
    Fexc = Fexc_func(functional)
    dV = volume_element(geometry(functional))
    function c1!(result, ρ, T::Real=1.0)
        make_zero!(result)
        autodiff(Mode, Duplicated(Fexc, make_zero(Fexc)), Active, Duplicated(ρ, result), Const(T))
        map(result isa Tuple ? result : (result,)) do r
            r ./= .-T .* dV
        end
        nothing
    end
end

end # module ClassicalDFTEnzymeCoreExt
