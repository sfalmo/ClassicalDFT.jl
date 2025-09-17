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
    total_dims, coordinate_axes, coordinate_mesh, coordinate_size, coordinate_labels, integrate_func, conv_func
export CompositeFunctional,
    PercusFunctional,
    RosenfeldFunctional, WhiteBearFunctional, WhiteBearMkIIFunctional,
    LennardJonesMeanFieldFunctional,
    geometry, Fexc_func, c1_func, Ω_func
export SleepCallback, PrintCallback, PlotCallback
export PicardSolver, AndersonSolver, FixedPointAccelerationJLSolver,
    solve

end # module ClassicalDFT
