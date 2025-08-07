module ClassicalDFT

include("types.jl")
include("utils.jl")
include("geometries.jl")
include("functionals.jl")
include("functionals/fmt.jl")
include("functionals/meanfield.jl")
include("callbacks.jl")
include("minimization.jl")

export OneDimensionalGeometry,
    PlanarGeometry, SphericalGeometry,
    total_dims, coordinates
export CompositeFunctional,
    PercusFunctional,
    RosenfeldFunctional, WhiteBearFunctional, WhiteBearMkIIFunctional,
    LennardJonesMeanFieldFunctional
export SleepCallback, PrintCallback, PlotCallback
export PicardIterationSolver,
    solve

end # module ClassicalDFT
