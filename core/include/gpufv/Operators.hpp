// Finite-volume operators of the engine, with OpenFOAM's fvc/fvm semantics.
//
// Operators act on fields held by the engine and are addressed by field
// name. Explicit operators (fvc) write a result field (created on first
// use, reused afterwards). Implicit operators (fvm) create a matrix, held by
// the engine under an integer id, which can be combined, relaxed and queried
// like OpenFOAM's fvMatrix. Schemes are selected from the fvSchemes entries
// given to Engine::setSchemes, using OpenFOAM's lookup names
// ("grad(T)", "div(phi,U)", "laplacian(gamma,T)", ...), unless a call
// overrides the lookup name.

#pragma once

#include <vector>

#include "gpufv/Types.hpp"

namespace gpufv
{

//- One fvSchemes entry, e.g. {"divSchemes", "div(rhoPhi,U)",
//  "Gauss linearUpwind grad(U)"}. A "default" key gives the category
//  default; keyIsPattern marks a quoted regular-expression key.
struct SchemeEntry
{
    const char* category = nullptr;
    const char* key = nullptr;
    const char* value = nullptr;
    bool keyIsPattern = false;
};


//- Explicit operators
enum class Fvc : std::int32_t
{
    interpolate,      //!< interpolate(field) [with flux]: vol -> surface
    flux,             //!< flux(U) = Sf & interpolate(U): vol vector -> surface scalar
    snGrad,           //!< snGrad(field): vol -> surface
    grad,             //!< grad(field): vol scalar/vector -> vol vector/tensor
    div,              //!< div(ssf): surface -> vol (extrapolated boundaries)
    divVol,           //!< div(field): vol vector/tensor -> vol scalar/vector
    divFlux,          //!< div(flux, field): vol -> vol
    surfaceIntegrate, //!< surfaceIntegrate(ssf): surface -> vol (OpenFOAM's
                      //   result is internal-only; boundaries extrapolated)
    surfaceSum,       //!< surfaceSum(ssf): surface -> vol (OpenFOAM's
                      //   result is internal-only; boundaries extrapolated)
    reconstruct,      //!< reconstruct(ssf): surface scalar -> vol vector
    average,          //!< average(ssf): surface -> vol
    averageVol,       //!< average(field) = average(linearInterpolate(field))
    ddt,              //!< ddt(field) or ddt(coeff, field)
    ddtCorr,          //!< ddtCorr(field = U, flux = phi): surface scalar
    averageVolRounded //!< averageVol with every operation rounded on its
                      //   own in both core builds (no contraction), as
                      //   OpenFOAM's compiled fvc::average(vf): bitwise
};

struct FvcCall
{
    Fvc op = Fvc::interpolate;
    const char* result = nullptr;   //!< name of the result field
    const char* field = nullptr;
    const char* flux = nullptr;     //!< face flux (upwind schemes, divFlux, ddtCorr)
    const char* coeff = nullptr;    //!< ddt: density
    const char* scheme = nullptr;   //!< scheme lookup name override
};


//- Implicit operators
enum class Fvm : std::int32_t
{
    ddt,        //!< ddt(field) or ddt(coeff, field)
    div,        //!< div(flux, field)
    laplacian,  //!< laplacian(coeff, field), coeff vol/surface/uniform
    Sp,         //!< Sp(coeff, field)
    Su,         //!< Su(coeff, field): coeff is the source field
    SuSp        //!< SuSp(coeff, field)
};

struct FvmCall
{
    Fvm op = Fvm::ddt;
    const char* field = nullptr;    //!< the solved-for field
    const char* flux = nullptr;     //!< div: face flux
    const char* coeff = nullptr;    //!< see Fvm; null means coeffValue
    scalar coeffValue = 1;          //!< uniform coefficient (laplacian, Sp, ddt)
    const char* scheme = nullptr;   //!< scheme lookup name override

    //- div with a limited or corrected scheme (vanLeer, linearUpwind): a
    //  vol field holding Fvc::grad of the field's current values, used
    //  instead of computing that gradient again (the same values). Null:
    //  computed.
    const char* grad = nullptr;
};


//- Field algebra with OpenFOAM's GeometricField semantics: the result's
//  internal and boundary values are computed from the operands' (boundary
//  conditions are not evaluated). Operands are vol or surface fields of
//  one location; "scalar" operands may be vol or surface scalars.
enum class FieldOp : std::int32_t
{
    negate,            //!< -a
    scale,             //!< s*a (s uniform)
    reciprocal,        //!< 1/a, a scalar
    add,               //!< a + b, same type
    subtract,          //!< a - b, same type
    multiply,          //!< a*b, a scalar
    subtractMultiply,  //!< a - b*c, b scalar, a and c of one type
    dev2Transpose,     //!< dev2(T(a)), a vol tensor
    dotInterpolate,    //!< Sf & linearInterpolate(a): vol vector -> surface
                       //   scalar, vol tensor -> surface vector
    dev2TransposeCompat,
                       //!< dev2(T(a)) as the OpenFOAM 13 package binary
                       //   evaluates dev2(T(fvc::grad(U))) in the momentum
                       //   transport models (in-place T on a reused tmp):
                       //   in each internal pair (2k, 2k+1) the first gets
                       //   yx = a.yx instead of a.xy; an unpaired last cell
                       //   and the boundary values are transposed correctly
    oneMinus,          //!< 1 - a, a scalar
    divide,            //!< a/b, b scalar
    clamp01,           //!< min(max(a, 0), 1), a scalar
    maxZero,           //!< max(a, 0), a scalar
    mag,               //!< mag(a) = sqrt((x*x + y*y) + z*z), a vector,
                       //   every operation rounded (no FMA)
    maximum,           //!< max(a, b), a and b scalars
    minimum,           //!< min(a, b), a and b scalars
    maxUniform,        //!< max(a, s), a scalar, s uniform
    copy               //!< a (the values unchanged, as an assignment)
};

struct FieldOpCall
{
    FieldOp op = FieldOp::negate;
    const char* result = nullptr;   //!< created on first use, then reused
    const char* a = nullptr;
    const char* b = nullptr;
    const char* c = nullptr;
    scalar s = 1;
};


//- One step of a field program (Engine::fieldProgram): value result =
//  op(a, b, c; s) with fieldOp's arithmetic and operand rules, for the
//  elementwise operations (all but dev2Transpose, dev2TransposeCompat,
//  dotInterpolate and mag). An operand names the value
//  of an earlier step or else an engine field (its values before the
//  program). With store, the value is also written to the field store
//  (created on first use, as fieldOp's result; it may be a field the
//  program reads: each value is read before it is overwritten).
struct FieldProgramStep
{
    FieldOp op = FieldOp::scale;
    const char* result = nullptr;
    const char* a = nullptr;
    const char* b = nullptr;
    const char* c = nullptr;
    scalar s = 1;

    const char* store = nullptr;     //!< field to write the value to, or null
    bool storeInternal = true;       //!< write the internal values
    //- Write the boundary values of the patches with patchMask[patch] != 0
    //  only (assignValues' masks); null: all boundary values
    const std::int8_t* patchMask = nullptr;
};

//- A chain of elementwise field operations evaluated in one pass, per
//  value with the operations and roundings of the separate fieldOp calls
//  (the same bits). All fields are of one location (vol or surface); the
//  steps run per component of the widest value, scalar values broadcast
//  as in fieldOp. Stores run in step order after the steps.
struct FieldProgramCall
{
    const FieldProgramStep* steps = nullptr;
    int nSteps = 0;
};


//- MULES::correct(controls, geometricOneField(), psi, phiBD, phiCorr,
//  psiMax, psiMin) of OpenFOAM 13 (CMULESTemplates.C, MULESlimiter.C) for
//  a volume fraction without sources, with uniform bounds and the default
//  MULES controls (globalBounds, extremaCoeff, boundaryExtremaCoeff,
//  smoothingCoeff) apart from nIter and tolerance: limits phiCorr in place
//  (internal and boundary values) and corrects psi's internal values with
//  Euler time stepping (rDeltaT = 1/deltaT). The caller evaluates psi's
//  boundary conditions afterwards, as MULES::correct does.
struct MulesCall
{
    const char* psi = nullptr;      //!< vol scalar, corrected in place
    const char* phiBD = nullptr;    //!< surface scalar, the bounded flux
    const char* phiCorr = nullptr;  //!< surface scalar, limited in place
    scalar psiMax = 1;
    scalar psiMin = 0;
    int nLimiterIter = 3;           //!< MULES controls nIter
    //- MULES controls tolerance (0 when nIter is 1, as MULES::control
    //  sets it): with tolerance > 0 the passes stop once the largest
    //  |change of lambda|*res falls below it, res = |phiCorr|/(V/deltaT)
    //  over the faces where res exceeds it (MULESlimiter.C)
    scalar tolerance = 0;
    scalar deltaT = 0;
    //- Per patch: 1 where psi's patch field fixesValue() (its values
    //  enter the local bounds); null for none
    const std::int8_t* fixesValue = nullptr;
};


//- The face values of OpenFOAM 13's interfaceCompression interpolation
//  scheme ("interfaceCompression vanLeer cAlpha", interfaceCompression.C):
//  vanLeer(alpha) + cAlpha*sign(phi)*vff*(1 - vff)*nHatf/|Sf| with vff the
//  linear interpolate, the compression term 0 on the (non-coupled) boundary
//  faces, then bounded to [0, 1] (maxMin(0, 1)). The flux of alphaPredictor
//  is phi times these values. nHatf is interfaceProperties' registered
//  nHatf.
struct InterfaceCompressionCall
{
    const char* result = nullptr;  //!< surface scalar
    const char* alpha = nullptr;   //!< vol scalar
    const char* phi = nullptr;     //!< surface scalar, the face flux
    const char* nHatf = nullptr;   //!< surface scalar
    scalar cAlpha = 1;

    //- The linear interpolate vff in the fused form w*(P - N) + N
    //  computed as fma (OpenFOAM's compiled interpolate) or not
    bool fusedLinear = true;

    //- Optional, computed in the same pass (all three or none): flux =
    //  phi*result (FieldOp::multiply) and corr = flux - corrBase
    //  (FieldOp::subtract), surface scalars
    const char* flux = nullptr;
    const char* corr = nullptr;
    const char* corrBase = nullptr;

    //- Optional: the Gauss linear gradient of alpha as it is now (vol
    //  vector, e.g. interfaceNormal's gradAlpha), for the vanLeer limiter;
    //  null: computed here
    const char* grad = nullptr;
};


//- interfaceProperties::calculateK of OpenFOAM 13 without contact-angle
//  patches: gradAlpha = fvc::grad(alpha, "nHat"), gradAlphaf =
//  fvc::interpolate(gradAlpha), nHatfv = gradAlphaf/(mag(gradAlphaf) +
//  deltaN), nHatf = nHatfv & Sf, K = -fvc::div(nHatf)
struct InterfaceNormalCall
{
    const char* alpha = nullptr;  //!< vol scalar
    const char* nHatf = nullptr;  //!< result: surface scalar
    const char* K = nullptr;      //!< result: vol scalar; null: not computed
    scalar deltaN = 0;            //!< interfaceProperties' deltaN

    //- Result name of gradAlpha (vol vector); null:
    //  "interfaceNormal:grad(<alpha>)"
    const char* grad = nullptr;
};


//- beamWeldFoam's updateHeatSource (heatSource.C) on the columns built by
//  Engine::buildColumns(Axis::y, ...): in each column (cells in ascending
//  y) the first cell with alpha > cutoff and yDim > 1e-12 gets
//  beamIntensity(x, y, z, t)/yDim, every other cell 0. The per-step
//  scalars are evaluated on the host as beamIntensity does (glibc cos);
//  the per-cell part rounds every operation (libbeamWeldFoam.so has no
//  FMA). Serial only (no column minimum across processors).
struct BeamHeatSourceCall
{
    const char* result = nullptr;  //!< vol scalar (sourceTerm)
    const char* alpha = nullptr;   //!< vol scalar, the substrate fraction
    const char* yDim = nullptr;    //!< vol scalar, cell extent along y
    scalar cutoff = 0.99;          //!< HS_deposition_cutoff
    scalar Q = 0;                  //!< power: max(HS_Q - ramp*(t - tshift), 0)
    scalar focY = 0;               //!< focal y: focY - shift velocity*(t - tshift)
    scalar xc = 0;                 //!< HS_bg + amplitude*cos(2 pi f t)
    scalar zc = 0;                 //!< HS_velocity*t + HS_lg
    scalar a = 0;                  //!< HS_a, the beam radius at focus
    scalar YR = 0;                 //!< Y_R, the Rayleigh length

    //- If set: also the BeamProfile diagnostic, beamIntensity at every
    //  cell centre (internal values), into this vol scalar
    const char* profile = nullptr;

    //- Count the depositing columns (a device-to-host readback that
    //  synchronises); off, the call returns -1
    bool count = false;
};


//- The rectilinear cell lattice of a single-block structured mesh that the
//  beam rays of Engine::beamRayTrace march through (Engine::setRayGrid):
//  the cell edges along x, y and z and the cell at each lattice position
//  i + nx*(j + ny*k)
struct RayGridView
{
    label nx = 0, ny = 0, nz = 0;
    const scalar* xEdges = nullptr;  //!< [nx + 1], ascending
    const scalar* yEdges = nullptr;  //!< [ny + 1], ascending
    const scalar* zEdges = nullptr;  //!< [nz + 1], ascending
    const label* cells = nullptr;    //!< [nx*ny*nz], a cell each
};

//- A laser heat source by ray tracing (gpuFV addition, not in
//  beamWeldFoam) into the same source field as BeamHeatSourceCall. The
//  Gaussian beam of beamIntensity (power Q, centre (xc, zc), radius
//  w(y) = a*sqrt(1 + ((y - focY)/YR)^2)) is sampled by rays launched at the
//  lattice's lowest y, travelling to +y, on a square grid of spacing
//  spacing*w(y0) within extent*w(y0) of the axis; each carries its share of
//  the Gaussian (the shares sum to 1) and follows the beam caustic
//  (r(y) = s*w(y) to first order). A ray marches cell by cell; in the first
//  cell with alpha > cutoff it deposits A*P, A the Fresnel absorptivity of
//  the angle between the ray and the interface normal -grad(alpha)/|.|
//  (fresnelEpsilon form) or a constant, reflects specularly with the rest
//  and goes on, until it leaves the lattice (escaped), has hit
//  maxReflections + 1 times or carries less than minPower of its launch
//  power (lost). The deposits are summed per cell in a fixed order
//  (deterministic); the source is the summed power over the cell volume.
struct BeamRayTraceCall
{
    const char* result = nullptr;     //!< vol scalar (sourceTerm)
    const char* alpha = nullptr;      //!< vol scalar, the substrate fraction
    const char* gradAlpha = nullptr;  //!< vol vector, grad(alpha)
    scalar cutoff = 0.5;
    scalar Q = 0, focY = 0, xc = 0, zc = 0, a = 0, YR = 0;
    scalar spacing = 0.02;    //!< ray spacing at launch, in w(y0)
    scalar extent = 2;        //!< launch radius, in w(y0)
    int maxReflections = 20;
    bool fresnel = true;      //!< Fresnel absorptivity; false: constant
    scalar fresnelEpsilon = 0.25;
    scalar absorptivity = 1;  //!< the constant absorptivity
    scalar minPower = 1e-4;   //!< a ray ends below this share of its start

    //- Two metals: metal B's share of the metal per cell (vol scalar, 0..1;
    //  null: one metal). With diagnostics it gives absorbedB. If
    //  fresnelEpsilonB is >= 0 and differs from fresnelEpsilon (Fresnel
    //  absorption only), a hit in cell c uses the epsilon
    //  fresnelEpsilon + metalBFraction[c]*(fresnelEpsilonB - fresnelEpsilon);
    //  otherwise the trace is the one-metal trace, bit for bit
    const char* metalBFraction = nullptr;
    scalar fresnelEpsilonB = -1;

    //- With diagnostics: escapedFarDirectBand is the far-side direct power
    //  that left within reportBandHalfWidth of x = reportBandX (0: none)
    scalar reportBandX = 0, reportBandHalfWidth = 0;

    //- If set: BeamProfile as BeamHeatSourceCall's
    const char* profile = nullptr;

    //- Fill BeamRayTraceResult's powers (a readback that synchronises)
    bool diagnostics = false;

    //- Also record the paths of the rays at the launch-grid positions whose
    //  x and z indices are both multiples of pathEvery (0: none) into
    //  BeamRayTraceResult's path arrays: a second trace of those rays only,
    //  which leaves the source as it is, and a readback that synchronises
    //  (for write times)
    label pathEvery = 0;
};

struct BeamRayTraceResult
{
    label nRays = 0;
    //- With diagnostics [W]: deposited, left the lattice, ended by
    //  maxReflections or minPower; else -1
    scalar absorbed = -1, escaped = -1, lost = -1;

    //- With diagnostics [W]: escaped by where the ray left the lattice (they
    //  sum to escaped): back through the launch side (lowest y, reflected);
    //  through the far side (highest y) without having hit metal (a gap or
    //  an open keyhole); through the far side after at least one hit;
    //  through an x or z side
    scalar escapedLaunchSide = -1, escapedFarDirect = -1;
    scalar escapedFarReflected = -1, escapedSides = -1;
    //- The part of escapedFarDirect within the report band (see the call)
    scalar escapedFarDirectBand = -1;
    //- With diagnostics and metalBFraction [W]: the part of absorbed in
    //  metal B (each deposit times the cell's metalBFraction); else -1
    scalar absorbedB = -1;

    //- With pathEvery: the recorded rays' vertices, ray after ray, as
    //  (x, y, z, P): the launch point, each hit (P the power the ray carries
    //  on after it) and, for a ray that left the lattice, its exit point.
    //  Ray r's vertices are [pathStart[r], pathStart[r + 1]); pathEnd[r] is
    //  0 if it left the lattice, 1 if it ended by maxReflections, minPower
    //  or the step limit. Rays with fewer than two vertices are left out.
    std::vector<scalar> pathPoints;
    std::vector<label> pathStart;
    std::vector<int> pathEnd;
};


//- beamWeldFoam's thermophysicalPredictor (thermophysicalPredictor.C),
//  per epsilon-corrector iteration: the pointwise fields of the energy
//  equation, internal and boundary values, every operation rounded on its
//  own (libbeamWeldFoam.so has no FMA). With r = (T - TvapLow)/TSmooth,
//  TvapLow = Tvap - TSmooth/2:
//    X        = LM*((T - Tvap)/((R*T)*Tvap)),          LM = LatentHeatVap*Mm
//    QvFull   = (A*exp(X))/sqrt(K*T),     A = ((0.82*LHV)*Mm)*p0, K = ((2 pi)*Mm)*R
//    Qv       = min(max(r, 0), 1)*QvFull
//    Tcorr    = ((TLiquidus - TSolidus)*epsilon) + TSolidus
//    phaseChange = max(pos(1 - epsilon)*pos(T - TSolidus),
//                      pos(epsilon)*pos(TLiquidus - T))
//    deltaTm  = max(TLiquidus - TSolidus, small)
//    lc       = ((phaseChange*LatentHeat)*(rho/deltaT))/deltaTm,  lcTcorr = lc*Tcorr
//    dQvdT    = max((Qv*((LM/(R*(T*T))) - (0.5/T)))
//                   + (((pos(r)*pos(1 - r))*QvFull)/TSmooth), 0)
//    ec       = dQvdT*magGradAlpha,  ecT = ec*T,  sink = Qv*magGradAlpha
//  (the thermal damper is 1: damperSwitch off). The constants are passed
//  already combined on the host, as OpenFOAM evaluates the dimensioned
//  products. Result fields are created on first use.
struct BeamThermoCall
{
    // Inputs (vol scalars)
    const char* T = nullptr;
    const char* epsilon = nullptr;
    const char* TSolidus = nullptr;
    const char* TLiquidus = nullptr;
    const char* LatentHeat = nullptr;
    const char* rho = nullptr;
    const char* magGradAlpha = nullptr;

    // Outputs (vol scalars)
    const char* Qv = "Qv";
    const char* Tcorr = "Tcorr";
    const char* phaseChange = "phaseChange";
    const char* lc = "latentCoeff";
    const char* lcTcorr = "latentCoeff*Tcorr";
    const char* ec = "evapCoeff";
    const char* ecT = "evapCoeff*T";
    const char* sink = "Qv*magGradAlpha";

    // Constants
    scalar deltaT = 0;
    scalar TvapLow = 0;     //!< Tvap - TSmooth/2.0
    scalar TSmooth = 50;
    scalar Tvap = 0;
    scalar R = 8.314;
    scalar LM = 0;          //!< LatentHeatVap*Mm
    scalar A = 0;           //!< ((0.82*LatentHeatVap)*Mm)*p0
    scalar K = 0;           //!< ((2.0*pi)*Mm)*R
    scalar small = 0;       //!< OpenFOAM's small (DBL_EPSILON)
    bool latentLinearisation = true;
    bool evaporationLinearisation = true;

    //- Metal B's evaporation (beamWeldFoam PR #4, metalBVapour): Raoult's
    //  law with the mole fraction xB, as thermophysicalPredictor.C:142-171.
    //  With QvS = min(max(r, 0), 1)*QvFull (metal A, as above) and rB,
    //  QvFullB from metal B's constants:
    //    QvA = (1 - xB)*QvS,  QvB = (xB*min(max(rB, 0), 1))*QvFullB,
    //    Qv = QvA + QvB
    //    dQvdT = max(((t1 + t2) + t3) + t4, 0),
    //      t1 = QvA*((LM/(R*(T*T))) - (0.5/T)),
    //      t2 = ((((1 - xB)*pos(r))*pos(1 - r))*QvFull)/TSmooth,
    //      t3, t4 likewise with QvB, LMB, xB, rB, QvFullB
    //  Off: the single-metal expressions above, unchanged.
    bool metalBVapour = false;
    const char* moleFraction = nullptr;  //!< vol scalar xB
    scalar TvapLowB = 0;    //!< TvapB - TSmooth/2.0
    scalar TvapB = 0;
    scalar LMB = 0;         //!< LatentHeatVapB*MmB
    scalar AB = 0;          //!< ((0.82*LatentHeatVapB)*MmB)*p0
    scalar KB = 0;          //!< ((2.0*pi)*MmB)*R
};

//- beamWeldFoam's pointwise momentum fields (updateProperties.C's mask,
//  momentumPredictor.C), every operation rounded on its own, internal and
//  boundary values unless stated:
//    epsilon1mask = (epsilonAverage <= maskThreshold) ? 0 : epsilon
//                   (internal; boundary values 0)
//    DC           = (DarcyLarge*sqr(1 - mask))/((mask*(mask*mask)) + DarcySmall)
//    magGradAlpha = mag(gradAlpha)
//    nHatM        = gradAlpha/(magGradAlpha + deltaN)   (per component)
//    Marangoni    = (dsigmadT*(gradT - nHatM*(nHatM & gradT)))*magGradAlpha
//    pVap         = ((min(max(r, 0), 1)*pVapFactor)*p0)*exp(X)
//  with r = (T - TvapLow)/TSmooth, X = LM*((T - Tvap)/((R*T)*Tvap)) and
//  a & b = ((ax*bx) + (ay*by)) + (az*bz). epsilonAverage is
//  fvc::average(epsilon) (Fvc::averageVol). The damper is 1 (damperSwitch
//  off). Result fields are created on first use.
struct BeamMomentumCall
{
    // Inputs
    const char* epsilon = nullptr;         //!< vol scalar
    const char* epsilonAverage = nullptr;  //!< vol scalar
    const char* gradAlpha = nullptr;       //!< vol vector
    const char* gradT = nullptr;           //!< vol vector (previous step's)
    const char* T = nullptr;               //!< vol scalar

    // Outputs
    const char* mask = "epsilon1mask";
    const char* DC = "DC";
    const char* magGradAlpha = "magGradAlpha";
    const char* Marangoni = "Marangoni";   //!< vol vector
    const char* pVap = "pVap";

    // Constants
    scalar maskThreshold = 0.95;
    scalar DarcyLarge = 1e6;
    scalar DarcySmall = 1e-12;
    scalar deltaN = 0;
    scalar dsigmadT = 0;
    scalar TvapLow = 0;       //!< Tvap - TSmooth/2.0
    scalar TSmooth = 50;
    scalar Tvap = 0;
    scalar R = 8.314;
    scalar LM = 0;            //!< LatentHeatVap*Mm
    scalar pVapFactor = 0.54;
    scalar p0 = 0;

    //- Metal B (beamWeldFoam PR #4, momentumPredictor.C:47-96), each off by
    //  default (then the expressions above, unchanged):
    //  blendedMarangoni (metalBSigma or metalBdSigmadT): with the surface
    //  fraction cS,
    //    gs = (dsigmadT + (cS*dsigmadTDiff))*gradT [+ sigmaDiff*grad(cS),
    //         solutal],
    //    Marangoni = (gs - nHatM*(nHatM & gs))*magGradAlpha
    //  metalBVapour: with the mole fraction xB and rB from metal B's
    //  constants,
    //    pVap = pVapFactor*((((1 - xB)*min(max(r, 0), 1))*(p0*exp(X)))
    //         + ((xB*min(max(rB, 0), 1))*(p0*exp(XB))))
    bool blendedMarangoni = false;
    bool solutal = false;                       //!< needs blendedMarangoni
    bool metalBVapour = false;
    const char* surfaceFraction = nullptr;      //!< vol scalar cS
    const char* gradSurfaceFraction = nullptr;  //!< vol vector grad(cS)
    const char* moleFraction = nullptr;         //!< vol scalar xB
    scalar dsigmadTDiff = 0;  //!< dsigmadT_B - dsigmadT_A
    scalar sigmaDiff = 0;     //!< sigma_B - sigma_A
    scalar TvapLowB = 0;      //!< TvapB - TSmooth/2.0
    scalar TvapB = 0;
    scalar LMB = 0;           //!< LatentHeatVapB*MmB

    //- gpuFV (2026-11-23): a temperature-dependent dsigmadT per metal, the
    //  Sahoo, DebRoy & McNallan (1988) relation for a surface-active solute
    //  (Metall. Trans. B 19B 483, eq. [6]), off by default. With it, a
    //  metal's dsigmadT above (dsigmadT for metal A; dsigmadT +
    //  dsigmadTDiff for metal B) is replaced in each cell by, with
    //  Tc = max(T, Tmin) and Ka = k1a*exp(mdHR/Tc),
    //    s(T) = ((-A) - (RGs*log1p(Ka))) - ((GsdH*Ka)/((1 + Ka)*Tc))
    //  and the blend is sA + (cS*(sB - sA)). Without either model the
    //  expressions above are unchanged, bit for bit. When a model is on and
    //  dsigmadTField is set, the coefficient used is also stored there
    //  (vol scalar; the blend where blendedMarangoni)
    struct SahooCoeffs
    {
        scalar A = 0;      //!< -dsigmadT of the pure metal [N/m/K]
        scalar RGs = 0;    //!< R*GammaS [N/m/K]
        scalar GsdH = 0;   //!< GammaS*dH [N/m]
        scalar k1a = 0;    //!< k1*activity
        scalar mdHR = 0;   //!< -dH/R [K]
        scalar Tmin = 0;   //!< lower clamp of T [K]
    };
    bool sahooA = false;
    bool sahooB = false;  //!< needs blendedMarangoni
    SahooCoeffs coeffsA;
    SahooCoeffs coeffsB;
    const char* dsigmadTField = nullptr;
};

//- beamWeldFoam's epsilon update at the end of an epsilon-corrector
//  iteration (latent heat linearisation on), internal and boundary values:
//    epsilon = max(min(epsilon + (((relax*phaseChange)*(T - Tcorr))/deltaTm), 1), 0)
//  The engine's call returns the iteration's residual over the internal
//  values: max(max|epsilon - epsilon_old|,
//              max|min(max((T - TSolidus)/deltaTm, 0), 1) - epsilon|)
struct BeamEpsilonCall
{
    const char* epsilon = nullptr;     //!< updated in place
    const char* T = nullptr;
    const char* Tcorr = nullptr;
    const char* phaseChange = nullptr;
    const char* TSolidus = nullptr;
    const char* TLiquidus = nullptr;
    scalar relax = 1;                  //!< epsilonRelaxation
    scalar small = 0;

    //- If set: |epsilon - epsilon_old| of the internal values into this
    //  vol scalar (created on first use), for the log's mean residual
    const char* delta = nullptr;
};

//- beamWeldFoam's latent heat term of an epsilon-corrector iteration:
//    TRHS = LatentHeat*(fvc::ddt(rho, epsilon) + fvc::div(rhoPhi, epsilon))
//  in one cell pass, with the operations of the separate fvc and field
//  calls, bit for bit, when div(rhoPhi,epsilon) is Gauss linear. The
//  divergence (with fvc::div's boundary values) goes to its named field;
//  the ddt and the sum are not stored.
struct BeamLatentRhsCall
{
    const char* result = nullptr;       //!< TRHS
    const char* epsilon = nullptr;
    const char* rho = nullptr;
    const char* flux = nullptr;         //!< rhoPhi
    const char* LatentHeat = nullptr;
    const char* divergence = nullptr;   //!< e.g. "div(rhoPhi,epsilon1)"
};

//- beamWeldFoam's energy equation of an epsilon-corrector iteration
//  (thermophysicalPredictor.C, H57), with the arithmetic of the matrix
//  operations
//    TEqn = copy(base); rhs = fvm::Su(sink) + fvm::Su(TRHS); TEqn += rhs;
//    TEqn += (fvm::Sp(lc) == lcTcorr); [TEqn += (fvm::Sp(ec) == ecT)]
//  (fvm::Su: source -= V*s; fvm::Sp: diag += V*c; == f: source += V*f),
//  bit for bit, in one pass: the diagonal, source and boundary
//  coefficients of target are set from base. The source terms change no
//  off-diagonal coefficient, so target must be a copy of base
//  (copyMatrix) whose off-diagonals and face-flux correction nothing else
//  changed (relax and solve do not).
struct BeamTemperatureMatrixCall
{
    int target = -1;
    int base = -1;
    const char* sink = nullptr;      //!< fvm::Su
    const char* TRHS = nullptr;      //!< fvm::Su
    const char* lc = nullptr;        //!< fvm::Sp coefficient
    const char* lcTcorr = nullptr;   //!< its == source
    const char* ec = nullptr;        //!< fvm::Sp coefficient; null: no
                                     //   evaporation linearisation
    const char* ecT = nullptr;       //!< its == source

    //- If > 0: then TEqn.relax(relax) on the target's psi (fvMatrix::relax),
    //  in the same pass unless GPUFV_THERMAL_FUSED lacks bit 1
    scalar relax = 0;

    //- The target's off-diagonals are those of the previous call with it
    //  (each iteration after the first): the relax reuses their sum
    bool sameOffDiag = false;
};


//- adjustPhi's sums over the boundary faces (OpenFOAM's adjustPhi)
struct AdjustPhiResult
{
    scalar massIn = 0;
    scalar fixedMassOut = 0;
    scalar adjustableMassOut = 0;
    scalar totalFlux = 0;      //!< vSmall + sum|phi| over internal faces
    scalar massCorr = 1;       //!< factor applied to the adjustable outflow
    bool zeroFlux = false;     //!< adjustPhi's return value
};

//- fluidSolver::correctCoNum
struct CourantNumber
{
    scalar mean = 0;
    scalar max = 0;
};

//- A volume fraction's weightedAverage(V), min and max (the internal
//  values, as twoPhaseSolver's "Phase-1 volume fraction" log line)
struct VolumeFractionStats
{
    scalar weightedAverage = 0;
    scalar min = 0;
    scalar max = 0;
    //- sum(alpha*V) and sum(V), the terms of weightedAverage
    scalar volume = 0;
    scalar meshVolume = 0;
};

//- Engine::patchSums: the running sums per patch, in the mesh's patch order
struct PatchSums
{
    std::vector<std::string> names;
    std::vector<scalar> sums;
};

//- fluidSolver::continuityErrors (without the cumulative sum)
struct ContinuityErrors
{
    scalar sumLocal = 0;
    scalar global = 0;
};


//- Fields derived from a matrix
enum class MatrixField : std::int32_t
{
    A,      //!< A() = D()/V: vol scalar
    H,      //!< H(): vol field like psi
    H1,     //!< H1(): vol scalar
    flux    //!< flux(): surface field like psi (needs fluxRequired)
};

struct MatrixInfo
{
    int nComponents = 1;
    bool hasDiag = false;
    bool hasLower = false;
    bool hasUpper = false;
    bool hasFaceFluxCorrection = false;
};

//- The normalised residual OpenFOAM's linear solvers compute before
//  iterating, for the segregated solve of one component at the current
//  values of the solved-for field
struct MatrixResidual
{
    scalar residual = 0;     //!< sum|b - A psi|/normFactor
    scalar normFactor = 0;   //!< lduMatrix::solver::normFactor
};

//- One entry of fvSolution's solvers dictionary: key (a name or, with
//  keyIsPattern, a regular expression) and its dictionary contents in
//  OpenFOAM syntax, e.g. {"Temperature", "solver PBiCGStab; preconditioner
//  DILU; tolerance 1e-12; relTol 0;"}
struct SolverEntry
{
    const char* key = nullptr;
    const char* dict = nullptr;
    bool keyIsPattern = false;
};

//- OpenFOAM's solverPerformance of one solved component
struct SolverPerformance
{
    char solverName[48] = {};   //!< e.g. "DILUPBiCGStab", "smoothSolver"
    char fieldName[64] = {};    //!< e.g. "Temperature", "Ux"
    scalar initialResidual = 0;
    scalar finalResidual = 0;
    int nIterations = 0;
    bool converged = false;
    bool singular = false;
};

//- The solved components of a matrix solve, in component order (empty
//  directions of 2-D cases are not solved; maxIter 0 solves nothing)
struct SolveResult
{
    int nComponents = 0;
    SolverPerformance component[3];
};


//- A matrix in OpenFOAM's layout, to upload (Engine::uploadMatrix). Null
//  arrays are absent coefficients (lower and upper null: a diagonal
//  matrix; lower null with upper set: symmetric) or zero values (source,
//  internal and boundary coefficients). Vectors are interleaved.
struct MatrixInView
{
    const scalar* diag = nullptr;                    //!< [nCells]
    const scalar* lower = nullptr;                   //!< [nInternalFaces]
    const scalar* upper = nullptr;                   //!< [nInternalFaces]
    const scalar* source = nullptr;                  //!< [nCmpt*nCells]
    const scalar* const* internalCoeffs = nullptr;   //!< per patch [nCmpt*size]
    const scalar* const* boundaryCoeffs = nullptr;   //!< per patch [nCmpt*size]
};

//- Destination for downloading a matrix in OpenFOAM's layout. Null
//  pointers are skipped. lower is OpenFOAM's const lower(): the upper
//  coefficients when the matrix is symmetric.
struct MatrixOutView
{
    scalar* diag = nullptr;                    //!< [nCells]
    scalar* lower = nullptr;                   //!< [nInternalFaces]
    scalar* upper = nullptr;                   //!< [nInternalFaces]
    scalar* source = nullptr;                  //!< [nCmpt*nCells]
    scalar* const* internalCoeffs = nullptr;   //!< per patch [nCmpt*size]
    scalar* const* boundaryCoeffs = nullptr;   //!< per patch [nCmpt*size]
    scalar* faceFluxCorrection = nullptr;      //!< [nCmpt*nInternalFaces]
    scalar* const* faceFluxCorrectionPatches = nullptr;  //!< per patch
};

} // namespace gpufv
