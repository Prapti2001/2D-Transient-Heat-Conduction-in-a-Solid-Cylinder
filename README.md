# 2D Transient Heat Conduction in a Solid Cylinder

## Overview

This project investigates two-dimensional transient heat conduction in a solid cylinder using cylindrical coordinates (r, θ). The cylinder is subjected to convective cooling with different heat transfer coefficients on its upper and lower circumferential halves.

## Problem Description

A solid cylinder is initially at a uniform temperature and is suddenly exposed to convective cooling at its outer surface.

The governing heat conduction equation is:

∂T/∂t = α [∂²T/∂r² + (1/r)(∂T/∂r) + (1/r²)(∂²T/∂θ²)]

## Physical Parameters

- Cylinder radius: R = 0.025 m
- Thermal diffusivity: α = 1.0 × 10⁻⁵ m²/s
- Thermal conductivity: k = 20 W/(m·K)
- Initial temperature: Ti = 300°C
- Ambient temperature: T∞ = 20°C
- Upper-half heat transfer coefficient: h₁ = 300 W/(m²·K)
- Lower-half heat transfer coefficient: h₂ = 50 W/(m²·K)

## Numerical Methods

Three time-marching schemes are implemented:

1. **FTCS (Explicit):** Forward-Time Central-Space method.
2. **BTCS (Implicit):** Fully implicit scheme solved iteratively using Gauss–Seidel iterations.
3. **Crank–Nicolson:** Semi-implicit scheme implemented using sparse matrix operations.

## Grid and Simulation Parameters

- Radial divisions: Nr = 20
- Angular divisions: Nθ = 40
- Radial

## Results

### Surface Temperature Distribution

The plot shows the variation of surface temperature
with angular position at different time instants
for asymmetric convective cooling conditions.

![Surface Temperature Distribution](SurfaceTemperature.png)


### Evolution of Surface Temperature Difference

The surface temperature difference (ΔT) decreases with time,
indicating that the circumferential temperature distribution
becomes more uniform as the cylinder approaches steady state.
The dashed line represents the 5°C criterion.

![Surface Temperature Difference](DecayOfSurfaceTemperature.png)
