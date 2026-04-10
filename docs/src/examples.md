# Examples

## Hard rod fluid

Hard rods in 1D can be solved exactly (up to numerical accuracy) using the [`PercusFunctional`](@ref).

```@example
using Plots
using ClassicalDFT

L = 10
dx = 0.01
geom = CartesianGeometry{1}(L, dx; boundary=:walls)
functional = PercusFunctional(geom)
T, μ = 1.0, 2.0
ρ = solve(functional; T, μ).ρ
plot(geom, ρ, label="ρ")
savefig("HR_walls.svg"); nothing # hide
```

![](HR_walls.svg)

## Hard sphere fluid

For hard spheres in 3D, FMT functionals such as the [`RosenfeldFunctional`](@ref) can be employed.

### Planar hard-wall confinement

A flat-wall setup in [`PlanarGeometry`](@ref) is considered in the following, such that quantities are resolved only along the ``z`` coordinate and remain translationally invariant in the ``x`` and ``y`` directions.

```@example
using Plots
using ClassicalDFT

L = 10
dz = 0.01
geom = PlanarGeometry(L, dz; boundary=:walls)
functional = RosenfeldFunctional(geom)
T, μ = 1.0, 3.0
ρ = solve(functional; T, μ).ρ
plot(geom, ρ, label="ρ")
savefig("HS_walls.svg"); nothing # hide
```

![](HS_walls.svg)

### Sedimentation

In the following, a linearly decreasing external potential is imposed in order to model gravitational sedimentation.

```@example
using Plots
using ClassicalDFT

L = 100
dz = 0.01
geom = PlanarGeometry(L, dz; boundary=:walls)
functional = RosenfeldFunctional(geom)
T, μ = 1.0, 3.0
Vext(z) = 0.05 * z
ρ = solve(functional; T, μ, Vext).ρ
plot(geom, ρ, label="ρ")
savefig("HS_sedimentation.svg"); nothing # hide
```

![](HS_sedimentation.svg)

## Lennard-Jones fluid

The (truncated) Lennard-Jones fluid is addressed with a hard-sphere functional plus the [`LennardJonesMeanFieldFunctional`](@ref), which treats the attractive part of the interparticle pair potential.

### Planar hard-wall confinement

In the following, we utilize the [`AndersonSolver`](@ref), which usually converges much more rapidly compared to the standard [`PicardSolver`](@ref).
The progress of the iterations is monitored with [`PrintCallback`](@ref).

```@example
using Plots
using ClassicalDFT

L = 10
dz = 0.01
geom = PlanarGeometry(L, dz; boundary=:walls)
functional = CompositeFunctional(geom, RosenfeldFunctional, LennardJonesMeanFieldFunctional)
T, μ = 1.5, 1.0
solver = AndersonSolver(functional)
callbacks = [PrintCallback(["iteration", "‖ΔρEL‖"]; every=10)]
ρ = solve(functional; T, μ, solver, callbacks).ρ
plot(geom, ρ, label="ρ")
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
T = 0.9
ρ̄ = 0.3
ρ_init(x) = x < L/2 ? 1.0 : 0.0
functional = CompositeFunctional(geom, RosenfeldFunctional, LennardJonesMeanFieldFunctional)
ρ = solve(functional; T, ρ̄, ρ_init).ρ
plot(geom, ρ, label="ρ")
savefig("LJ_coex.svg"); nothing # hide
```

![](LJ_coex.svg)

## Spherical geometries

[`SphericalGeometry`](@ref) and [`SphericalShellGeometry`](@ref) describe spherically symmetric setups, with profiles being resolved along the radial coordinate ``r``.
The difference between both geometries is how the radial ``r`` axis is constrained:
In [`SphericalGeometry`](@ref), the ``r`` axis starts at the origin and reaches up to a radius ``R``, while in [`SphericalShellGeometry`](@ref), only a shell between an inner radius ``R_\\mathrm{inner}`` and an outer radius ``R_\\mathrm{outer}`` is considered.
Of course, for equivalent setups, both geometries yield equivalent results, as demonstrated in the following:

```@example
using Plots
using ClassicalDFT

R_inner = 5
R_outer = 15
dr = 0.01
geom = SphericalShellGeometry(R_inner, R_outer, dr; boundary=:walls)
functional = RosenfeldFunctional(geom)
T, μ = 1.0, 3.0
ρ = solve(functional; T, μ).ρ
plot(geom, ρ, label="ρ")
savefig("HS_spherical_shell.svg"); nothing # hide
```

![](HS_spherical_shell.svg)

```@example
using Plots
using ClassicalDFT

R = 15
dr = 0.01
geom = SphericalGeometry(R, dr; boundary=:wall)
functional = RosenfeldFunctional(geom)
T, μ = 1.0, 3.0
Vext(r) = r < 5 ? Inf : 0.0
ρ = solve(functional; T, μ, Vext).ρ
plot(geom, ρ, label="ρ")
savefig("HS_spherical.svg"); nothing # hide
```

![](HS_spherical.svg)

### Test particle

The spherical geometries are suitable for test particle calculations, where one sets the external potential to the interparticle pair potential, ``V_\mathrm{ext}(r) = \phi(r)``.
The idea goes back to Percus and amounts to fixing a particle at the origin.
The resulting density profile ``\rho(r)`` is, up to normalization by the bulk density, the radial distribution function ``g(r)``.

```@example
using Plots
using ClassicalDFT

R = 20
dr = 0.01
geom = SphericalGeometry(R, dr; boundary=:bulk)
functional = RosenfeldFunctional(geom)
T, μ = 1.0, 3.0
Vext(r) = r < 1.0 ? Inf : 0.0
ρ = solve(functional; T, μ, Vext).ρ
plot(geom, ρ, label="ρ")
savefig("test_particle.svg"); nothing # hide
```

![](test_particle.svg)

