# Examples

## Hard spheres within planar hard walls

```@example
using Plots
using ClassicalDFT

L = 10
dz = 1//100
geom = PlanarGeometry(L, dz; boundary=:walls)
functional = RosenfeldFMTFunctional(geom)
Vext(z) = 0
μ = 3.0
ρ = solve(functional, Vext, μ)
plot(coordinates(geom), ρ, label="ρ(z)")
```

## Hard spheres in a hard spherical shell

```@example
using Plots
using ClassicalDFT

R = 10
dr = 1//100
Rsolute = 2
geom = SphericalGeometry(R, dr, Rsolute)
functional = RosenfeldFMTFunctional(geom)
Vext(r) = 0
μ = 3.0
ρ = solve(functional, Vext, μ)
plot(coordinates(geom), ρ, label="ρ(r)")
```
