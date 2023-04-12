# Guide

## Examples

#### Planar hard walls

```julia
using ClassicalDFT

L = 10
dz = 1//100
periodic = false
geom = PlanarGeometry(L, dz, periodic)
Vext = zero(geom)
μ = 3.0
functional = RosenfeldFMTFunctional(geom)
solver = PicardIterationSolver(α=0.05)
callbacks = [PrintInfoCallback(), PlotCallback()]
solve(functional, Vext, μ; solver, callbacks)
```


#### Hard spherical solute

```julia
using ClassicalDFT

Rmax = 10
dr = 1//100
Rsolute = 2.0
geom = SphericalGeometryIntegratedOut(Rmax, dr, Rsolute)
Vext = zero(geom)
μ = 3.0
functional = RosenfeldFMTFunctional(geom)
solver = PicardIterationSolver(α=0.05)
callbacks = [PrintInfoCallback(), PlotCallback()]
solve(functional, Vext, μ; solver, callbacks)
```
