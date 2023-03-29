module ClassicalDFT

include("types.jl")
include("utils.jl")
include("geometry.jl")
include("fmt.jl")
include("functionals.jl")
include("callbacks.jl")
include("solve.jl")

export PlanarGeometry
export RosenfeldFMTFunctional
export PicardIterationSolver
export PrintInfoCallback, PrintΩCallback, PlotCallback
export solve

end # module ClassicalDFT
