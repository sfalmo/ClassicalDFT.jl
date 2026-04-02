module ClassicalDFTEnzymeCoreExt

using EnzymeCore: EnzymeRules, Const, Duplicated, make_zero!
using EnzymeCore.EnzymeRules: AugmentedReturn, FwdConfig, RevConfigWidth
using ClassicalDFT: ClassicalDFT, AbstractGeometry, Convplan, conv!

function ClassicalDFT.conv!(result, ::Const{Type{Geom}}, fs, gs, args...; kwargs...) where {Geom<:AbstractGeometry}
    conv!(result, Geom, fs, gs, getproperty.(args, :val)...; kwargs...)
end

EnzymeRules.inactive(::typeof(Convplan), fs::AbstractArray, args...; kwargs...) = nothing

function EnzymeRules.forward(config::FwdConfig, func::Const{typeof(conv!)}, ::Type{Const{Nothing}}, result::Union{Const, Duplicated}, Geom, fs::Union{Const, Duplicated}, gs::Union{Const, Duplicated}, args...; kwargs...)
    if !(result isa Const)
        make_zero!(result.dval)
        if !(fs isa Const)
            func.val(result.val, Geom, fs.dval, gs.val, args...; kwargs...)
            result.dval .+= result.val
        end
        if !(gs isa Const)
            func.val(result.val, Geom, fs.val, gs.dval, args...; kwargs...)
            result.dval .+= result.val
        end
    end
    func.val(result.val, Geom, fs.val, gs.val, args...; kwargs...)
    nothing
end

function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(conv!)}, ::Type{Const{Nothing}}, result::Duplicated, ::Type{Geom}, fs::Duplicated, gs::Duplicated, args...; kwargs...) where {Geom<:AbstractGeometry}
    func.val(result.val, Geom, fs.val, gs.val, args...; kwargs...)
    AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config::RevConfigWidth{1}, func::Const{typeof(conv!)}, ::Type{Const{Nothing}}, tape, result::Duplicated, ::Type{Geom}, fs::Duplicated, gs::Duplicated, args...; kwargs...) where {Geom<:AbstractGeometry}
    buffer = similar(result.val)
    func.val(buffer, Geom, result.dval, gs.val, args...; kwargs...)
    fs.dval .+= buffer
    func.val(buffer, Geom, fs.val, result.dval, args...; kwargs...)
    gs.dval .+= buffer
    make_zero!(result.dval)
    (nothing, nothing, nothing, nothing, (nothing for _ in args)...)
end

end # module ClassicalDFTEnzymeCoreExt
