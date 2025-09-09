# Examples

## Hard rods between hard walls

Hard rods in 1D can be solved exactly using the [`PercusFunctional`](@ref).

```@example
using Plots
using ClassicalDFT

L = 10
dx = 0.01
geom = OneDimensionalGeometry(L, dx; boundary=:walls)
functional = PercusFunctional(geom)
Vext(z) = 0
T, μ = 1.0, 2.0
ρ = solve(functional; Vext, T, μ).ρ
plot(coordinates(geom), ρ, label="ρ(x)")
savefig("HR_walls.svg"); nothing # hide
```

![](HR_walls.svg)

## Hard spheres between planar hard walls

For hard spheres in 3D, FMT functionals such as the [`RosenfeldFunctional`](@ref) can be employed.
A flat-wall setup in [`PlanarGeometry`](@ref) is considered in the following, such that quantities are resolved only along the ``z`` coordinate and remain translationally invariant in the ``x`` and ``y`` directions.

```@example
using Plots
using ClassicalDFT

L = 10
dz = 0.01
geom = PlanarGeometry(L, dz; boundary=:walls)
functional = RosenfeldFunctional(geom)
Vext(z) = 0
T, μ = 1.0, 3.0
ρ = solve(functional; Vext, T, μ).ρ
plot(coordinates(geom), ρ, label="ρ(z)")
savefig("HS_walls.svg"); nothing # hide
```

![](HS_walls.svg)

## Hard spheres in a hard spherical shell

The same setup can be used in [`SphericalShellGeometry`](@ref) to describe the behavior around a solute, with profiles being resolved along the radial coordinate ``r``.

```@example
using Plots
using ClassicalDFT

R_inner = 2
R_outer = 10
dr = 0.01
geom = SphericalShellGeometry(R_inner, R_outer, dr)
functional = RosenfeldFunctional(geom)
Vext(r) = 0
T, μ = 1.0, 3.0
ρ = solve(functional; Vext, T, μ).ρ
plot(coordinates(geom), ρ, label="ρ(r)")
savefig("HS_spherical.svg"); nothing # hide
```

![](HS_spherical.svg)

## Lennard-Jones fluid in planar geometry

The (truncated) Lennard-Jones fluid is addressed with a hard-sphere functional plus the [`LennardJonesMeanFieldFunctional`](@ref), which treats the attractive part of the interparticle pair potential.

### Hard-wall confinement

In the following, the first few iterations are done with the default [`PicardSolver`](@ref) before switching to the [`AndersonSolver`](@ref), which is usually more efficient.
The progress of the iterations is monitored with [`PrintCallback`](@ref).

```@example
using Plots
using ClassicalDFT

L = 10
dz = 0.01
geom = PlanarGeometry(L, dz; boundary=:walls)
functional = CompositeFunctional(geom, RosenfeldFunctional, LennardJonesMeanFieldFunctional)
Vext(z) = 0
T, μ = 1.5, 1.0
callbacks = [PrintCallback(["iteration", "‖ΔρEL‖"]; every=10)]
ρ = solve(functional; Vext, T, μ, callbacks, maxiter=50).ρ
ρ = solve(functional; Vext, T, μ, callbacks, ρ_init=ρ, solver=AndersonSolver(geom)).ρ
plot(coordinates(geom), ρ, label="ρ(z)")
savefig("LJ_walls.svg"); nothing # hide
```

![](LJ_walls.svg)

### Liquid-gas coexistence

Instead of the chemical potential, it is also possible to fix the mean density `ρ̄`.
This is used in the following to predict liquid-gas coexistence, whereby the iteration is started with a step-like initial density profile `ρ_init`.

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
functional = CompositeFunctional(geom, RosenfeldFunctional, LennardJonesMeanFieldFunctional)
ρ = solve(functional; Vext, T, ρ̄, ρ_init).ρ
plot(coordinates(geom), ρ, label="ρ(z)")
savefig("LJ_coex.svg"); nothing # hide
```

![](LJ_coex.svg)
