module ClassicalDFT

include("types.jl")
include("utils.jl")
include("geometries.jl")
include("fmt.jl")
include("functionals.jl")
include("callbacks.jl")
include("minimization.jl")

export PlanarGeometry, SphericalGeometryIntegratedOut
export RosenfeldFMTFunctional, WhiteBearFMTFunctional, WhiteBearMkIIFMTFunctional
export PicardIterationSolver
export SleepCallback, PrintInfoCallback, PrintΩCallback, PlotCallback
export solve

end # module ClassicalDFT
