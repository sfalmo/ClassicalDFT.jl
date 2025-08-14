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
    PlanarGeometry, SphericalShellGeometry,
    total_dims, coordinates
export CompositeFunctional,
    PercusFunctional,
    RosenfeldFunctional, WhiteBearFunctional, WhiteBearMkIIFunctional,
    LennardJonesMeanFieldFunctional,
    Fexc_func, c₁_func, Ω_func
export SleepCallback, PrintCallback, PlotCallback
export PicardSolver, AndersonSolver, FixedPointAccelerationJLSolver,
    solve

end # module ClassicalDFT
