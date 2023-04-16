module ClassicalDFT

include("types.jl")
include("utils.jl")
include("geometries.jl")
include("functionals.jl")
include("callbacks.jl")
include("minimization.jl")

export PlanarGeometry, SphericalGeometry
export CompositeFunctional,
    RosenfeldFMTFunctional, WhiteBearFMTFunctional, WhiteBearMkIIFMTFunctional,
    LennardJonesMeanFieldFunctional
export SleepCallback, PrintInfoCallback, PlotCallback
export PicardIterationSolver
export solve

end # module ClassicalDFT
