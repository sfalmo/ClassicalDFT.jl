module ClassicalDFTEnzymeCoreExt

using EnzymeCore: EnzymeRules, Const, Duplicated, Active, make_zero!
using EnzymeCore.EnzymeRules: AugmentedReturn, FwdConfigWidth, RevConfigWidth
using ClassicalDFT: ClassicalDFT, AbstractGeometry, conv!, Convplan

# We have to provide a custom rule for convolutions as these will in general use FFTs internally, which Enzyme cannot differentiate at the moment.
# All this mess below basically tells Enzyme that ∂(f ⋆ g) = ∂f ⋆ g + f ⋆ ∂g, i.e. the product rule.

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
    fs.dval .+= dfs
    dgs = similar(gs.dval)
    func.val(dgs, Geom, fs.val, result.dval, getproperty.(args, :val)...; kwargs...)
    gs.dval .+= dgs
    make_zero!(result.dval)
    (nothing, nothing, nothing, nothing, (arg isa Active ? 0.0 : nothing for arg in args)...)
end

end # module ClassicalDFTEnzymeCoreExt
