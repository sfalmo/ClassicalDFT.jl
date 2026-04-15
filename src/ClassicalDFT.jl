module ClassicalDFT

using LinearAlgebra
using Printf
using FFTW
using StaticArrays

include("types.jl")
include("utils.jl")
include("geometries.jl")
include("convolutions.jl")
include("functionals.jl")
include("functionals/fmt.jl")
include("functionals/meanfield.jl")
include("callbacks.jl")
include("solvers.jl")

export CartesianGeometry,
    PlanarGeometry, SphericalShellGeometry, SphericalGeometry,
    floattype, total_dims, coordinate_axes, coordinate_mesh, coordinate_size, coordinate_labels, integrate_func, conv!_func
export CompositeFunctional,
    NullFunctional,
    FMTFunctional,
    PercusFunctional,
    RosenfeldFunctional, WhiteBearFunctional, WhiteBearMkIIFunctional,
    MeanFieldFunctional,
    LennardJonesMeanFieldFunctional,
    geometry, Fexc_func, Ω_func, c1!_func, c1_func
export SleepCallback, PrintCallback, PlotCallback
export PicardSolver, AndersonSolver, FixedPointAccelerationJLSolver,
    solve

end # module ClassicalDFT
