# Temperature-dependent dσ/dT (Sahoo Fe–S model)

Branch `marangoni-sahoo`, off main 95d6de8 (2026-11-23). It is not merged and not pushed without the user.

## Why
gpuFV used one constant dσ/dT per metal:
- metal A: −2.4e-4 in phaseProperties;
- metal B: −2.2e-4 in physicalProperties.metalB (the P cases).

Two 3 kW CR runs against the thermal camera and the macrographs:

| dσ/dT | Pool length vs camera | Fusion zone shape |
|---|---|---|
| −2.4e-4 | 40 % short | V |
| +2.4e-4 | 26 % long | parallel walls, as in the macrographs |

Literature:
- Sahoo, DebRoy & McNallan 1988, Metall. Trans. B 19B 483.
- Ribic, Tsukamoto, Rai & DebRoy 2011, J. Phys. D 44 485203: keyhole welding of mild steel.

Both say steel's dσ/dT is positive near the solidus and negative near the keyhole. The sign changes at about 1890–2030 K for 0.006–0.015 wt% S, so no constant is right for both zones.

## Model (paper eq. [6])
σ = σm − A(T − Tm) − R·T·Γs·ln(1 + k1·a·exp(−ΔH/RT)), so

dσ/dT(T) = −A − R·Γs·ln(1 + K·a) − Γs·ΔH·K·a / ((1 + K·a)·T), where K = k1·exp(−ΔH/(R·T)).

| Key | Meaning | Fe–S (Tables II, III) | Units |
|---|---|---|---|
| A | −dσ/dT of the pure metal | 4.3e-4 (Keene: 4.9e-4) | N/(m·K) |
| GammaS | surface excess at saturation | 1.3e-5 | mol/m² |
| k1 | entropy factor | 3.18e-3 | – |
| dH | heat of adsorption | −1.662e5 | J/mol |
| activity | solute activity = wt% (activity coefficient 1) | from the material certificate | wt% |
| Tmin | lower clamp of T (optional) | default: the metal's Tsolidus | K |

R = 8.314 J/(mol·K). Fe–O instead: GammaS 2.03e-5, k1 1.38e-2, dH −1.463e5.

Reference values, S 0.010 wt% (×1e-4 N/(m·K)):

| T (K) | 1800 | 2000 | 2200 | 2500 | 3000 |
|---|---|---|---|---|---|
| dσ/dT | +2.62 | −0.43 | −2.41 | −3.65 | −4.15 |

Sign change at 1967 K.

## Input
```
// constant/phaseProperties (metal A)
dsigmadT        -2.4e-4;      // still required; used only by the constant model
dsigmadTModel   sahoo;        // default constant: unchanged, bit for bit
sahooCoeffs
{
    A        4.3e-4;
    GammaS   1.3e-5;
    k1       3.18e-3;
    dH       -1.662e5;
    activity 0.010;
    // Tmin  1700;            // default Tsolidus
}
```
Metal B, in constant/physicalProperties.metalB (all optional):
- `dsigmadTModel` defaults to metal A's model.
- Each `sahooCoeffs` entry defaults to metal A's. `Tmin` defaults to metal B's Tsolidus.
- `dsigmadTModel constant;` keeps metal B's constant dsigmadT.
- When metal B uses the Sahoo model and its file has a `dsigmadT`, the log says that value is not used.

## Implementation
- **core** (Operators.hpp, EngineBeam.cu): BeamMomentumCall gains `sahooA`, `sahooB`, `coeffsA`, `coeffsB` (`SahooCoeffs`: A, RGs, GsdH, k1a, mdHR, Tmin, precomputed on the host) and `dsigmadTField`.
  - The device function `sahooDsigmadT` gives ((−A) − RGs·log1p(Ka)) − (GsdH·Ka)/((1 + Ka)·Tc), with Tc = max(T, Tmin) and Ka = k1a·exp(mdHR/Tc). Every operation is rounded on its own.
  - With activity 0 it is exactly −A.
  - Single metal: the coefficient replaces k.dsigmadT. Blended: sA + cS·(sB − sA), each metal by its own model.
  - Without either model the code path computes exactly what it did before.
- **session** (beamWeldFoamModule.H, beamWeldFoamMetalB.H): reads the keys, validates them (exp must not overflow) and reports at startup:
  - "gpuFV: Marangoni dsigmadT model sahoo (metal A): …";
  - the values at 1800/2000/2200/2500/3000 K;
  - the sign-change temperature.
- **Output:** with the model on, the coefficient used is written as the field `dsigmadT` (N/(m·K)) at every write. Post-processing can map where the flow is inward (> 0).
  - This replaces the planned `marangoniReport` line: the same information, without a new reduction kernel.
- **Unchanged:** σ itself (the capillary force).

## Tests
- **tests/unit/testBeamMetalB.cpp**, "Sahoo dsigmadT":
  - the kernel vs the host expression (1e-12);
  - the published values (±0.006e-4);
  - the clamp below Tmin;
  - zero activity bit for bit = the constant;
  - the metal-B blend with B by Sahoo and B constant;
  - the refusal of B's model without a blend.
- **tests/run_marangoni_sahoo.sh** (in run_all), EB_3D_coarse_dissimilar at 1 ms, 5 steps:
  - an explicit `constant` and sahoo with activity 0 are bit for bit the default;
  - S 0.010: startup values, sign change, written dsigmadT finite and within the formula's range;
  - two-metal cases: B inherits the model; B has its own coefficients; B is constant.

## Next (the user's call)
- After the merge, rebuild the workstation (sm_75).
- Run CR3000 from t = 0 with the certificate's S content, or bracket it with 0.006 and 0.015 wt%.
- If those match the camera, run CR3500 and P2500.
