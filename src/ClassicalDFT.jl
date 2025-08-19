module ClassicalDFT

include("types.jl")
include("utils.jl")
include("geometries.jl")
include("functionals.jl")
include("functionals/fmt.jl")
include("functionals/meanfield.jl")
include("callbacks.jl")
include("solvers.jl")

export OneDimensionalGeometry,
    PlanarGeometry, SphericalShellGeometry, SphericalGeometry,
    total_dims, coordinates
export CompositeFunctional,
    PercusFunctional,
    RosenfeldFunctional, WhiteBearFunctional, WhiteBearMkIIFunctional,
    LennardJonesMeanFieldFunctional,
    geometry, Fexc_func, c1_func, Ω_func
export SleepCallback, PrintCallback, PlotCallback
export PicardSolver, AndersonSolver, FixedPointAccelerationJLSolver,
    solve

end # module ClassicalDFT
