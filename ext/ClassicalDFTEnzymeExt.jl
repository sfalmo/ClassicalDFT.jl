module ClassicalDFTEnzymeExt

using Enzyme: Const, Duplicated, DuplicatedNoNeed, forward, augmented_primal, reverse, needs_primal, needs_shadow
using ClassicalDFT: conv!

function forward(config, func::Const{typeof(conv!)}, RT::Type{<:Union{Const, DuplicatedNoNeed, Duplicated}}, result::Union{Const, Duplicated}, fs::Union{Const, Duplicated}, gs::Union{Const, Duplicated})
    println("Using our general custom rule!")
end

end # module ClassicalDFTEnzymeExt
