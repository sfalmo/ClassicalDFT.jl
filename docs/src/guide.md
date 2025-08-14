# Guide

## Introduction to classical DFT

Classical density functional theory[^1][^2] is based on the functional minimization of the grand potential ``\Omega([\rho], T)`` with respect to the density profile ``\rho(\vec{r})``,

[^1]: R. Evans, [Adv. Phys. **28**, 143](https://doi.org/10.1080/00018737900101365) (1979).

[^2]: J.-P. Hansen and I. R. McDonald, Theory of Simple Liquids with Applications to Soft Matter (Elsevier, Amsterdam, 2013).

```math
\frac{\delta \Omega([\rho], T)}{\delta \rho(\vec{r})} = 0.
```

Writing out external, ideal and excess contributions of ``\Omega([\rho], T)`` and evaluating the functional derivative yields the Euler-Lagrange equation of classical DFT,

```math
\rho(\vec{r}) = \exp\left(- \beta (V_\mathrm{ext}(\vec{r}) - \mu) + c_1(\vec{r}; [\rho], T) \right),
```

where ``V_\mathrm{ext}(\vec{r})`` denotes an external potential, ``\mu`` is the chemical potential and ``\beta = 1 / (k_B T)`` with absolute temperature ``T`` and Boltzmann's constant ``k_B``.

The nontrivial effects of internal interactions are captured entirely by the one-body direct correlation functional

```math
c_1(\vec{r}; [\rho], T) = - \beta \frac{\delta F_\mathrm{exc}([\rho], T)}{\delta \rho(\vec{r})},
```

which follows from the excess Helmholtz free energy functional ``F_\mathrm{exc}([\rho], T)`` upon functional differentiation.
Therefore, ``c_1(\vec{r}; [\rho], T)`` is itself a functional of the density profile.

For practically all types of interacting particles, only approximate forms of ``c_1(\vec{r}; [\rho], T)`` (or equivalently of its generating functional ``F_\mathrm{exc}([\rho], T)``) are known.
A well-studied system is the athermal hard-sphere fluid, for which highly accurate approximations of ``F_\mathrm{exc}[\rho]`` can be constructed.[^3]
The hard-rod fluid in one dimension is one of the few exactly solvable models, for which the excess free energy functional has first been derived by Percus.[^4]

[^3]: R. Roth, [J. Phys. Condens. Matter **22**, 063102](https://doi.org/10.1088/0953-8984/22/6/063102) (2010).

[^4]: J. K. Percus, [J. Stat. Phys. **15**, 505](https://doi.org/10.1007/BF01020803) (1976).

## Basic usage

The main utility of ClassicalDFT.jl is the [`solve`](@ref) function, which attempts to find a density profile that solves the Euler-Lagrange equation of classical DFT self-consistently.

For this, one has to specify the [geometry](@ref Geometries) of the problem, the [functional](@ref Functionals) which describes internal interactions as well as further relevant parameters of the system (external potential, chemical potential, temperature).

In the following example, we select [`PlanarGeometry`](@ref), where all quantities depend only on the ``z`` coordinate, and choose implicit hard walls at the boundaries with `boundary=:walls`.
To describe a confined hard-sphere fluid, a [`RosenfeldFunctional`](@ref) is constructed in this geometry, the external potential `Vext` within the box is set to zero, and typical values for temperature `T` and the chemical potential `μ` are chosen.

```julia
L = 10
dz = 0.01
geom = PlanarGeometry(L, dz; boundary=:walls)
functional = RosenfeldFunctional(geom)
Vext(z) = 0
T, μ = 1.0, 3.0
```

We can pass this setup to the [`solve`](@ref) function, which performs the functional minimization and returns the resulting equilibrium density profile `ρ` as a numerical array.

```julia
ρ = solve(functional; Vext, T, μ)
```

!!! note
    Details of the minimization can be controlled with various keyword arguments of [`solve`](@ref).

To show further information during the minimization process, [callbacks](@ref Callbacks) which are called in each iteration can be specified in [`solve`](@ref).
For example, [`PrintCallback`](@ref) prints by default the iteration count and the value of ``\Vert\Delta\rho_\mathrm{EL}\Vert_\infty``.
An automatically updating plot of the density profile can be displayed with [`PlotCallback`](@ref) if `Plots` is installed.

```julia
using Plots
callbacks = [PrintCallback(), PlotCallback()]
ρ = solve(functional; Vext, T, μ, callbacks)
```
