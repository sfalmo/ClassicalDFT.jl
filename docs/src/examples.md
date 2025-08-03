# Examples

## Hard spheres within planar hard walls

```@example
using Plots
using ClassicalDFT

L = 10
dz = 0.01
geom = PlanarGeometry(L, dz; boundary=:walls)
functional = RosenfeldFMTFunctional(geom)
Vext(z) = 0
T, μ = 1.0, 3.0
ρ = solve(functional; Vext, T, μ)
plot(coordinates(geom), ρ, label="ρ(z)")
```

## Hard spheres in a hard spherical shell

```@example
using Plots
using ClassicalDFT

R = 10
dr = 0.01
Rsolute = 2
geom = SphericalGeometry(R, dr, Rsolute)
functional = RosenfeldFMTFunctional(geom)
Vext(r) = 0
T, μ = 1.0, 3.0
ρ = solve(functional; Vext, T, μ)
plot(coordinates(geom), ρ, label="ρ(r)")
```

## Mean-field description of Lennard-Jones fluid in planar geometry

### Hard-wall confinement

```@example
using Plots
using ClassicalDFT

L = 10
dz = 0.01
geom = PlanarGeometry(L, dz; boundary=:walls)
functional = CompositeFunctional(geom, RosenfeldFMTFunctional, LennardJonesMeanFieldFunctional)
Vext(z) = 0
T, μ = 1.5, 1.0
ρ = solve(functional; Vext, T, μ)
plot(coordinates(geom), ρ, label="ρ(z)")
```

### Liquid-gas coexistence

```@example
using Plots
using ClassicalDFT

L = 50
dx = 0.01
geom = PlanarGeometry(L, dx; boundary=:periodic)
Vext(x) = 0
ρ_init(x) = x < L/4 || x > 3*L/4 ? 1 : 0
ρ̄ = 0.3
T = 0.9
functional = CompositeFunctional(geom, RosenfeldFMTFunctional, LennardJonesMeanFieldFunctional)
ρ = solve(functional; Vext, T, ρ̄, ρ_init)
plot(coordinates(geom), ρ, label="ρ(z)")
```
