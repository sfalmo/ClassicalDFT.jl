# Guide

## Introduction to classical DFT

Classical density functional theory is based on the functional minimization of the grand potential ``\Omega[\rho]`` with respect to the density profile ``\rho(\vec{r})``,

```math
\frac{\delta \Omega[\rho]}{\delta \rho(\vec{r})} = 0.
```

Performing the functional derivative after writing out external, ideal and excess contributions of ``\Omega[\rho]`` yields the DFT Euler-Lagrange equation

```math
\rho(\vec{r}) = \exp\left(- \beta (V_\mathrm{ext}(\vec{r}) - \mu) + c_1[\rho](\vec{r}) \right),
```

where ``V_\mathrm{ext}(\vec{r})`` denotes an external potential, ``\mu`` is the chemical potential and ``\beta = 1 / (k_B T)`` is the inverse of the temperature ``T`` with Boltzmann's constant ``k_B``.

The nontrivial effects of internal interactions are captured by the direct correlation function

```math
c_1[\rho](\vec{r}) = - \beta \frac{\delta F_\mathrm{exc}[\rho]}{\delta \rho(\vec{r})}.
```

It follows from the excess Helmholtz free energy functional ``F_\mathrm{exc}[\rho]`` upon functional differentiation and is therefore itself a functional of ``\rho(\vec{r})``.
Usually an approximation for ``c_1[\rho]`` (or equivalently for the generating functional ``F_\mathrm{exc}[\rho]``) must be found to solve the DFT Euler-Lagrange equation for systems of a certain type of interacting particles.

## Basic usage

The main utility of ClassicalDFT is the [`solve`](@ref) function, which attempts to find the density profile that solves the DFT Euler-Lagrange equation.

For this, one has to specify the [geometry](@ref Geometries) of the problem, the [functional](@ref Functionals) which describes internal interactions as well as further relevant parameters of the system (external potential `Vext`, chemical potential `μ`, inverse temperature `β`).

In the following example, we select [`PlanarGeometry`](@ref), where all quantities depend only on the ``z`` coordinate and choose implicit hard walls at the borders via `periodic=false`.
The physical system is chosen to consist of a hard sphere fluid described by the [`RosenfeldFMTFunctional`](@ref), and `Vext` within the box is set to zero.

```julia
L, dz = 10, 1//10
geom = PlanarGeometry(L, dz, periodic=false)
functional = RosenfeldFMTFunctional(geom)
Vext = zero(geom)
μ, β = 3.0, 1.0
```

!!! note
    `Base.zero(geom)` returns a zero-filled array for the geometry `geom`.

We can pass this setup to the [`solve`](@ref) function, which performs the functional minimization and returns the resulting density profile `ρ`.

```julia
ρ = solve(functional, Vext, μ, β)
```

!!! note
    [`solve`](@ref) also takes keyword arguments to customize the minimization method and further parameters.

To show information about the minimization progress, one can supply [callbacks](@ref Callbacks) to [`solve`](@ref).
For example, the following prints the iteration count and residue ``\Vert\Delta\rho\Vert_\infty`` and an interactive plot of the density profile is shown during minimization:

```julia
callbacks = [PrintInfoCallback(), PlotCallback()]
ρ = solve(functional, Vext, μ, β; callbacks)
```

## Examples

#### Hard spheres at planar hard walls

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

#### Hard spheres in contact with a hard spherical solute

```julia
using ClassicalDFT

Rmax = 10
dr = 1//100
Rsolute = 2.0
geom = SphericalGeometry(Rmax, dr, Rsolute)
Vext = zero(geom)
μ = 3.0
functional = RosenfeldFMTFunctional(geom)
solver = PicardIterationSolver(α=0.05)
callbacks = [PrintInfoCallback(), PlotCallback()]
solve(functional, Vext, μ; solver, callbacks)
```
