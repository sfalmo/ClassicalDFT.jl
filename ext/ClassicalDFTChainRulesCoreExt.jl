module ClassicalDFTChainRulesCoreExt

using ChainRulesCore: ChainRulesCore
using ClassicalDFT: conv

function ChainRulesCore.frule((_, _, ḟs, ġs, _...), ::typeof(conv), Geom, fs, gs, args...; kwargs...)
    return conv(Geom, fs, gs, args...; kwargs...), conv(Geom, ḟs, gs, args...; kwargs...) .+ conv(Geom, fs, ġs, args...; kwargs...)
end

function ChainRulesCore.rrule(::typeof(conv), Geom, fs, gs, args...; kwargs...)
    ys = conv(Geom, fs, gs, args...; kwargs...)
    function conv_pullback(ȳs)
        ȳs = ChainRulesCore.unthunk(ȳs)
        f̄s = ChainRulesCore.@thunk(conv(Geom, ȳs, gs, args...; kwargs...))
        ḡs = ChainRulesCore.@thunk(conv(Geom, fs, ȳs, args...; kwargs...))
        return ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(), f̄s, ḡs, ChainRulesCore.NoTangent()...
    end
    return ys, conv_pullback
end

end # module ClassicalDFTChainRulesCoreExt
