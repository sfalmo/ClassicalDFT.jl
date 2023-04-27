module ClassicalDFT

include("types.jl")
include("utils.jl")
include("geometries.jl")
include("functionals.jl")
include("callbacks.jl")
include("minimization.jl")

export PlanarGeometry, SphericalGeometry,
    coordinates
export CompositeFunctional,
    RosenfeldFMTFunctional, WhiteBearFMTFunctional, WhiteBearMkIIFMTFunctional,
    LennardJonesMeanFieldFunctional
export SleepCallback, PrintInfoCallback, PlotCallback
export PicardIterationSolver,
    NotConvergedException,
    solve

end # module ClassicalDFT
