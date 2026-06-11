# Aircraft Engine Cooling Fin Optimisation
### Physics-Informed Machine Learning | FDM Solver + Neural Network Surrogate

A MATLAB implementation of surrogate-assisted optimisation for aircraft engine cooling fin geometry. A 2D finite difference solver provides the ground-truth heat transfer data; a neural network surrogate replaces expensive FDM evaluations during optimisation; adaptive refinement concentrates sampling in the promising design region for reliable results.

---

## Problem Statement

Find the fin geometry (length L, height H, thickness T) that **maximises total array heat dissipation** subject to:

| Constraint | Value | Rationale |
|---|---|---|
| Array mass | ≤ 500 kg | Weight budget |
| Fin efficiency η_f | ≥ 50% | Below this, the outer section contributes negligibly — dead weight |
| Fin effectiveness ε_f | ≥ 2 | Fins only justified if they at least double heat transfer vs bare surface |

**Objective:** Maximise Q_array [W] across the full fin array mounted on the engine inner casing.

---

## Methodology

```
┌─────────────────────────────────────────────────────────────────┐
│  Stage 1 — Global Surrogate                                     │
│  Data.m: 8,000 FDM solves over full (L, H, T) design space     │
│  Training_NN.m: global NN trained on 8,000 samples             │
│  Optimum_fin_LH.m: coarse optimisation → identifies promising  │
│                     region                                      │
├─────────────────────────────────────────────────────────────────┤
│  Stage 2 — Adaptive Refinement                                  │
│  Refine.m: 1,000 dense FDM solves in promising region          │
│            local NN trained on refined data                     │
│            re-optimisation with local surrogate                 │
│            FDM verification at optimum                         │
└─────────────────────────────────────────────────────────────────┘
```

This is the standard surrogate-assisted optimisation workflow used in aerospace MDO. The global surrogate guides where to spend the expensive simulation budget; the local surrogate provides the accuracy needed for a reliable optimum.

**Reference:** Forrester, A.I.J., Sobester, A., Keane, A.J., *Engineering Design via Surrogate Modelling: A Practical Guide*, Wiley, 2008, Chapter 5.

---

## Physics

### Governing Equation (2D Fin)

The steady-state 2D fin equation with convection from both flat faces:

```
∂²T/∂x² + ∂²T/∂y² - m²(T - T∞) = 0
```

where `m² = 2h / (k · t)` is the fin parameter.

Discretised using central-difference FDM and solved iteratively with Gauss-Seidel.

**Reference:** Bergman, Lavine, Incropera, DeWitt, *Fundamentals of Heat and Mass Transfer*, 7th ed., Wiley, 2011, Section 3.6.1, Eq. (3.78).

### Convective Heat Transfer Coefficient

Flat-plate forced convection correlations:
- Laminar (Re < 5×10⁵): Nu = 0.664 · Re^0.5 · Pr^(1/3)
- Mixed boundary layer (Re ≥ 5×10⁵): Nu = (0.037 · Re^0.8 − 871) · Pr^(1/3)

All fluid properties evaluated at film temperature T_f = (T_inf + T_o)/2.

**Reference:** Bergman et al. (2011), Eq. (7.30) and (7.38).

### Dynamic Viscosity

Sutherland's law evaluated at film temperature:
```
μ/μ_ref = (T/T_ref)^(3/2) · (T_ref + S) / (T + S)
```
Constants: μ_ref = 1.716×10⁻⁵ Pa·s, T_ref = 273.15 K, S = 111 K.

**Reference:** White, F.M., *Viscous Fluid Flow*, 3rd ed., McGraw-Hill, 2006, p.28.

### Fin Efficiency

Analytical formula (exact for rectangular fin):
```
η_f = tanh(m · H_corr) / (m · H_corr)
```
where H_corr = H + T/2 (corrected height for convecting tip).

**Reference:** Bergman et al. (2011), Table 3.4, Case A.

---

## Results

| Parameter | Value |
|---|---|
| Optimal length L | 0.589 m |
| Optimal height H | 0.064 m |
| Optimal thickness T | 0.006 m |
| Fin efficiency η_f | 73.6% |
| Fin effectiveness ε_f | 17.4 |
| Array effectiveness | 9.93 |
| Total array Q | 1.28 MW |
| Total array mass | 494 kg |
| NN verification error | 4.2% |

---

## Engine Parameters

| Parameter | Value |
|---|---|
| Outer diameter | 3.404 m |
| Inner diameter | 2.723 m |
| Annular gap | 0.681 m |
| Base temperature T_o | 500 °C |
| Freestream temperature T_inf | 25 °C |
| Airflow velocity | 97.5 m/s |

---

## Material

**Aluminium Alloy 2014-T6**

| Property | Value | Source |
|---|---|---|
| Thermal conductivity k | 160 W/mK | ASTM B209; ASM Al 2014-T6 datasheet |
| Density ρ | 2800 kg/m³ | ASM Aerospace Specification Metals |

Selected for its aerospace heritage, optimal balance of thermal conductivity, strength, and low density for engine fin applications.

**Reference:** ASM Aerospace Specification Metals, Al 2014-T6 datasheet; ASTM B209/B211.

---

## File Structure

```
├── MAIN.m               # Entry point — runs full workflow
├── fin_heat_FDM.m       # 2D FDM heat solver (core physics)
├── Forced_Convection.m  # Convective h via flat-plate correlations
├── sutherland_law.m     # Dynamic viscosity via Sutherland's law
├── Efficiency.m         # Analytical fin efficiency (tanh formula)
├── Effectiveness.m      # Fin and array effectiveness
├── Data.m               # Training data generation (run once)
├── Training_NN.m        # Global NN surrogate training
├── Optimum_fin_LH.m     # Stage 1: global optimisation
├── Refine.m             # Stage 2: adaptive refinement + local NN
└── Plots.m              # Visualisation
```

---

## How to Run

### First run (generates all data)

1. In `MAIN.m`, uncomment `run Data.m`
2. Run `MAIN.m`
3. Data generation takes approximately 1–2 hours (8,000 FDM solves)
4. After completion, comment `run Data.m` back out

### Subsequent runs (data already exists)

1. Ensure `run Data.m` is commented out in `MAIN.m`
2. In `Refine.m`, set `regenerate_refined = false`
3. Run `MAIN.m`
4. Completes in ~15 minutes (NN training + optimisation only)

---

## Dependencies

- MATLAB R2020b or later
- Deep Learning Toolbox (for `trainNetwork`, `predict`)
- No external toolboxes required

---

## Key References

| Reference | Used for |
|---|---|
| Bergman, Lavine, Incropera, DeWitt — *Fundamentals of Heat and Mass Transfer*, 7th ed., Wiley, 2011 | FDM stencil, BCs, Nu correlations, fin efficiency, film temperature, surface areas |
| White, F.M. — *Viscous Fluid Flow*, 3rd ed., McGraw-Hill, 2006 | Sutherland's law constants |
| Bishop, C.M. — *Pattern Recognition and Machine Learning*, Springer, 2006 | NN normalisation, MSE definition |
| Forrester, Sobester, Keane — *Engineering Design via Surrogate Modelling*, Wiley, 2008 | Adaptive refinement methodology |
| Kays, W.M. and London, A.L. — *Compact Heat Exchangers*, 3rd ed., McGraw-Hill, 1984 | Fin pitch and spacing |
| ASM Aerospace Specification Metals / ASTM B209 | Al 2014-T6 material properties |

---

## Authors

Prithvi Naga Simha  
TU Munich — Aerospace Engineering
