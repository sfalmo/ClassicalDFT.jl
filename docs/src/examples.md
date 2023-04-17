# Examples

#### Hard spheres within planar hard walls

```@example
using Plots
using ClassicalDFT

L = 10
dz = 1//100
geom = PlanarGeometry(L, dz; boundary=:walls)
functional = RosenfeldFMTFunctional(geom)
Vext = zero(geom)
μ = 3.0
solver = PicardIterationSolver(α=0.05)
ρ = solve(functional, Vext, μ; solver)
plot(ρ)
```

#### Hard spheres in a hard spherical shell

```@example
using Plots
using ClassicalDFT

Rmax = 10
dr = 1//100
Rsolute = 2
geom = SphericalGeometry(Rmax, dr, Rsolute)
functional = RosenfeldFMTFunctional(geom)
Vext = zero(geom)
μ = 3.0
solver = PicardIterationSolver(α=0.05)
ρ = solve(functional, Vext, μ; solver)
plot(ρ)
```
