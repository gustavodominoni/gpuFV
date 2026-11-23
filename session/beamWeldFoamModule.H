/*---------------------------------------------------------------------------*\
    gpuFV session layer

Description
    GPU port of beamWeldFoam (the OpenFOAM-13 module refactored from
    beamWeldFoam, docs/phase6-beamweld-spec.md) as a solver derived from the
    incompressibleVoF port. Included by incompressibleVoFModule.C inside its
    anonymous namespace.

        prePredictor            incompressibleVoF's, then gradAlpha1,
                                updateProperties (cp, kappa, TSolidus,
                                TLiquidus, LatentHeat, beta, rhok, the
                                epsilon1 mask, masked gh and ghf) and the beam
                                heat source; DC, Marangoni and pVap from the
                                step's start (as momentumPredictor computes
                                them)
        momentumPredictor       incompressibleVoF's + Sp(DC, U) - Marangoni
        thermophysicalPredictor TEqnConst and the epsilon-corrector loop,
                                gradT
        pressureCorrector       incompressibleVoF's with phig =
                                (stf + interpolate(pVap)*snGrad(alpha1)
                                - ghf*snGrad(rho*rhok))*rAUf*magSf and
                                p = p_rgh + (rho*gh)*rhok

    Each piece is checked against beamWeldFoam on a heating and a melting
    step of EB_3D_coarse (apps/gpuFVBeamCheck, tests/run_beam_check.sh).

    Status (2026-10-08): one step from a melting restart of EB_3D_coarse
    equals foamRun's with tight solvers (U 1.5e-8, T 5.8e-10, p_rgh 2e-11;
    tests/run_beam_step.sh TIGHT=1); 60 steps from t = 0 equal foamRun's
    (tests/run_beam_from0.sh). Missing fields (start from t = 0) are
    created. Diagnostics: ddte1 every step, nneps1, Num_divU and BeamProfile
    at write times. gpuFV additions: fusionZone and Tmax, the running
    maxima of alpha1*epsilon1 and T; the optional beam power curve MELTING
    HS_Q_profile (a Function1 of time in W); the optional laser heat source by
    ray tracing with Fresnel absorption and reflections (MELTING HS_model
    rayTracing), with the paths of a sample of the rays written at write
    times (rayPaths.vtk). Not supported: damperSwitch, writeDiagnostics
    off, parallel runs.

\*---------------------------------------------------------------------------*/

class beamWeldFoamSolver
:
    public incompressibleVoFSolver
{
    // Thermal properties of a phase (physicalProperties.<phase>)
    struct thermalProps
    {
        scalar cp = 0, cpSolid = 0, kappa = 0, kappaSolid = 0;
        scalar Tsolidus = 0, Tliquidus = 0, LatentHeat = 0, beta = 0;
    };

    thermalProps th1_, th2_;

    // phaseProperties
    scalar dsigmadT_ = 0, p0_ = 0, Tvap_ = 0, Mm_ = 0, LHV_ = 0;
    const scalar R_ = 8.314;
    const scalar TSmooth_ = 50;

    //- gpuFV (2026-11-23): the temperature-dependent dsigmadT of Sahoo,
    //  DebRoy & McNallan (1988, Metall. Trans. B 19B 483, eq. [6]) for a
    //  surface-active solute, off by default. phaseProperties
    //      dsigmadTModel   constant;   // (default) dsigmadT, unchanged
    //      dsigmadTModel   sahoo;      // dsigmadT ignored, instead:
    //      sahooCoeffs
    //      {
    //          A        4.3e-4;    // -dsigmadT of the pure metal [N/m/K]
    //          GammaS   1.3e-5;    // surface excess at saturation [mol/m2]
    //          k1       3.18e-3;   // entropy factor [-]
    //          dH       -1.662e5;  // heat of adsorption [J/mol]
    //          activity 0.010;     // solute activity = wt% (coefficient 1)
    //          Tmin     1700;      // optional lower clamp of T, default Tsolidus
    //      }
    //  (Fe-S values of the paper's Tables II and III.) Metal B's in
    //  physicalProperties.metalB: dsigmadTModel defaults to metal A's, each
    //  sahooCoeffs entry to metal A's (Tmin to metal B's Tsolidus).
    struct sahooInput
    {
        scalar A = 0, GammaS = 0, k1 = 0, dH = 0, activity = 0, Tmin = 0;
    };
    bool sahooA_ = false, sahooB_ = false;
    sahooInput sahooInA_, sahooInB_;

    static sahooInput readSahoo
    (
        const dictionary& d,
        const sahooInput* fallback,
        const scalar Tsolidus
    )
    {
        auto get = [&](const char* key, const scalar fb) -> scalar
        {
            if (fallback)
            {
                return d.lookupOrDefault<scalar>(key, fb);
            }
            return d.lookup<scalar>(key);
        };
        sahooInput s;
        const sahooInput f = fallback ? *fallback : sahooInput();
        s.A = get("A", f.A);
        s.GammaS = get("GammaS", f.GammaS);
        s.k1 = get("k1", f.k1);
        s.dH = get("dH", f.dH);
        s.activity = get("activity", f.activity);
        s.Tmin = d.lookupOrDefault<scalar>("Tmin", Tsolidus);
        if
        (
            !(s.Tmin > 0) || !(s.GammaS >= 0) || !(s.k1 >= 0)
         || !(s.activity >= 0) || !((-s.dH/8.314)/s.Tmin < 700)
        )
        {
            FatalIOErrorInFunction(d)
                << "gpuFV: sahooCoeffs needs Tmin > 0, GammaS, k1, activity "
                << ">= 0 and -dH/(R*Tmin) < 700 (exp overflow)"
                << exit(FatalIOError);
        }
        return s;
    }

    static gpufv::BeamMomentumCall::SahooCoeffs sahooCoeffs(const sahooInput& s)
    {
        const scalar Rg = 8.314;
        gpufv::BeamMomentumCall::SahooCoeffs c;
        c.A = s.A;
        c.RGs = Rg*s.GammaS;
        c.GsdH = s.GammaS*s.dH;
        c.k1a = s.k1*s.activity;
        c.mdHR = -s.dH/Rg;
        c.Tmin = s.Tmin;
        return c;
    }

    //- The kernel's expression on the host (for the startup report)
    static scalar sahooValue(const gpufv::BeamMomentumCall::SahooCoeffs& c, const scalar T)
    {
        const scalar Tc = (T < c.Tmin) ? c.Tmin : T;
        const scalar Ka = c.k1a*std::exp(c.mdHR/Tc);
        return ((-c.A) - (c.RGs*std::log1p(Ka))) - ((c.GsdH*Ka)/((1.0 + Ka)*Tc));
    }

    static void reportSahoo(const word& metal, const sahooInput& s)
    {
        const auto c = sahooCoeffs(s);
        Info<< "gpuFV: Marangoni dsigmadT model sahoo (" << metal << "): A "
            << s.A << ", GammaS " << s.GammaS << ", k1 " << s.k1 << ", dH "
            << s.dH << ", activity " << s.activity << ", Tmin " << s.Tmin
            << nl << "    dsigmadT at 1800/2000/2200/2500/3000 K:";
        for (const scalar T : {1800.0, 2000.0, 2200.0, 2500.0, 3000.0})
        {
            Info<< " " << sahooValue(c, T);
        }
        // Where it changes sign, scanning from Tmin up to 4000 K by 1 K
        scalar Tx = -1;
        bool positive = sahooValue(c, s.Tmin) > 0;
        for (scalar T = s.Tmin + 1; T <= 4000; T += 1)
        {
            if ((sahooValue(c, T) > 0) != positive)
            {
                Tx = T;
                break;
            }
        }
        Info<< nl << "    sign: " << (positive ? "positive" : "negative")
            << " at Tmin";
        if (Tx > 0)
        {
            Info<< ", changes sign at " << Tx << " K";
        }
        else
        {
            Info<< ", no sign change up to 4000 K";
        }
        Info<< endl;
    }

    // MELTING
    label minTCorr_ = 1, maxTCorr_ = 100;
    scalar epsilonTol_ = 1e-9, epsilonRel_ = 1;
    bool latentLin_ = true, evapLin_ = true;
    scalar HS_a_ = 0, HS_bg_ = 0, HS_velocity_ = 0, HS_lg_ = 0, HS_Q_ = 0;
    scalar cutoff_ = 0, amplitude_ = 0, frequency_ = 0, Y_R_ = 0, focY_ = 0;
    scalar focShiftVel_ = 0, QRampRate_ = 0, tshift_ = 0;

    //- gpuFV addition (MELTING pVapFactor, default 0.54 = beamWeldFoam): the
    //  recoil pressure's factor, pVap = clamp01(r)*pVapFactor*p0*exp(X). Only
    //  the recoil changes; the evaporative cooling Qv does not use it
    scalar pVapFactor_ = 0.54;

    //- gpuFV addition: the beam power [W] against time [s] (optional
    //  MELTING HS_Q_profile, any Function1, e.g. a table); when present it
    //  replaces max(HS_Q - Q_ramp_rate*(t - tshift), 0). beamWeldFoam on the
    //  CPU does not read it.
    autoPtr<Function1<scalar>> QProfile_;

    //- gpuFV additions (MELTING solidSurfaceMarangoni, solidSurfaceTension;
    //  default yes = beamWeldFoam): with no, the Marangoni force and the
    //  surface-tension (+ recoil) face force are multiplied by the surface's
    //  liquid share clamp01((T - TSolidus)/(TLiquidus - TSolidus)) of the
    //  metal, so a solid surface does not drive the gas next to it
    bool solidMarangoni_ = true, solidSurfaceTension_ = true;
    scalar surfaceTs_ = 0, surfaceTl_ = 0;

    //- gpuFV addition, a laser heat source by ray tracing (MELTING HS_model
    //  rayTracing; default column = beamWeldFoam's electron-beam columns):
    //  see gpufv::BeamRayTraceCall. Options HS_rayAbsorption fresnel
    //  (default) or constant, HS_fresnelEpsilon, HS_absorptivity,
    //  HS_rayMaxReflections, HS_raySpacing, HS_rayExtent, HS_rayMinPower;
    //  the deposited, escaped and lost power are logged at writes and every
    //  HS_rayReportInterval steps (0: only at writes). At writes the paths of
    //  the rays on a launch grid of spacing HS_rayPathSpacing (in w, rounded
    //  to a multiple of HS_raySpacing; 0: none) go to <time>/rayPaths.vtk
    bool rays_ = false, rayFresnel_ = true;
    scalar rayEps_ = 0.25, rayAbsorptivity_ = 1, raySpacing_ = 0.02;
    //- MELTING HS_fresnelEpsilonB: metal B's Fresnel epsilon (default
    //  HS_fresnelEpsilon: one epsilon, the trace unchanged)
    scalar rayEpsB_ = 0.25;
    //- MELTING HS_rayReportBand: full width [m] of a band about x = HS_bg
    //  (the joint's gap, say); the report then also gives the far-side
    //  direct power that left within it (default 0: not reported)
    scalar rayReportBand_ = 0;
    scalar rayExtent_ = 2, rayMinPower_ = 1e-4, rayPathSpacing_ = 0.25;
    label rayMaxRefl_ = 20, rayReportInterval_ = 1000;

    //- gpuFV addition, solid mode (MELTING solidMode yes; off by default):
    //  from solidModeStart, or once the beam power is 0 and the metal's
    //  (alpha1 > 0.5) peak T is below TSolidus - solidModeMargin (checked
    //  every solidModeCheckInterval steps), only the energy equation is
    //  solved: U, phi and rhoPhi are set to 0 and alpha1, p_rgh and p kept;
    //  maxDeltaT becomes solidModeMaxDeltaT (no Courant limit: no flow)
    bool solidModeOn_ = false, solid_ = false;
    //- Full steps since the start: solid mode needs one (rhoPhi, the
    //  mixture's nu.num and grad(U) are created by it)
    label fullSteps_ = 0;
    scalar solidStart_ = vGreat, solidMargin_ = 50, solidMaxDeltaT_ = 1e-4;
    label solidCheckInterval_ = 100;
    //- Solid mode is left when the beam power rises above its value at
    //  entry (a pulse or a second pass in HS_Q_profile): the flow is solved
    //  again from rest, from the last full step's deltaT. After that only
    //  the automatic entry (beam off, metal below TSolidus - margin)
    //  applies, not solidModeStart.
    scalar solidEntryQ_ = 0, fullDeltaT_ = 0;
    bool leftSolid_ = false;
    //- GPUFV_SPEEDUP bit 32: after the first solid-mode step, the steps
    //  that do not write skip the flow-only work (momentum sources, gh,
    //  the convection and viscous terms of zero flux), and heat sources of
    //  zero power (also before solid mode) are not recomputed: the same
    //  results bit for bit
    bool leanSolid_ = false, solidLeanReady_ = false;
    //- The heat source's last computation was for zero power
    bool heatSourceZero_ = false;

    // Engine fields
    int T_ = -1, eps_ = -1, T0_ = -1, eps0_ = -1;
    int TEqnConst_ = -1;
    label beamTimeIndex_ = -1;

    //- The field holding fvc::grad(alpha1) for updateProperties: its own at
    //  initialisation, the interface's after an alpha step
    const char* gradAlpha1_ = "gradAlpha1";

    // Metal B (beamWeldFoam PR #4, beamWeldFoamMetalB.H): on when
    // constant/physicalProperties.metalB exists

        bool metalB_ = false;
        thermalProps thB_;
        scalar rhoB_ = 0, nuB_ = 0, TvapB_ = 0, MmB_ = 0, LHVB_ = 0;
        scalar sigmaA_ = 0, sigmaB_ = 0, dsigmadTB_ = 0;
        bool metalBVapour_ = false, metalBSigma_ = false;
        bool metalBdSigmadT_ = false;
        int aB_ = -1, aB0_ = -1, cS_ = -1;

        //- An interface value of metal B differs from metal A's: the
        //  surface fraction is needed
        bool metalBSurface() const
        {
            return metalBVapour_ || metalBSigma_ || metalBdSigmadT_;
        }

        void readMetalB(const IOdictionary& phaseProperties);
        void initializeMetalB();
        //- r = a + metalBFraction*(b - a)
        void metalProperty(const char* r, scalar a, scalar b);
        //- metalProperty's operations as steps of p (the value named r)
        static void metalProperty
        (
            fieldProgram& p, const std::string& r, scalar a, scalar b
        );
        void transportMetalB();
        void correctMetalBFraction();
        void correctMetalBDensity(bool flux);

    //- GPUFV_SPEEDUP bit 16: updateProperties and the running maxima in one
    //  pass each, ddte1 only when written or read
    const bool fusedProperties_ = gpufv::speedup(gpufv::speedupProperties);

    //- ddte1 is not computed for the current state
    bool ddte1Stale_ = false;

    //- ddte1 = fvc::ddt(epsilon1) with this step's epsilon1, its old time
    //  and deltaT
    void updateDdte1()
    {
        gpufv::FvcCall c;
        c.op = gpufv::Fvc::ddt;
        c.result = "ddte1";
        c.field = "epsilon1";
        engine_.fvc(c);
        ddte1Stale_ = false;
    }


    static thermalProps readThermal(const fvMesh& mesh, const word& phase)
    {
        IOdictionary d
        (
            IOobject
            (
                IOobject::groupName("physicalProperties", phase),
                mesh.time().constant(), mesh,
                IOobject::MUST_READ, IOobject::NO_WRITE, false
            )
        );
        thermalProps p;
        p.cp = d.lookup<scalar>("cp");
        p.cpSolid = d.lookupOrDefault<scalar>("cpsolid", p.cp);
        p.kappa = d.lookup<scalar>("kappa");
        p.kappaSolid = d.lookupOrDefault<scalar>("kappasolid", p.kappa);
        p.Tsolidus = d.lookup<scalar>("Tsolidus");
        p.Tliquidus = d.lookup<scalar>("Tliquidus");
        p.LatentHeat = d.lookup<scalar>("LatentHeat");
        p.beta = d.lookup<scalar>("beta");
        return p;
    }

    //- r = A1*v1 + A2*v2, as (A1*v1) + (A2*v2)
    void mix
    (
        const char* r, const char* A1, const char* A2,
        const scalar v1, const scalar v2
    )
    {
        using gpufv::FieldOp;
        const std::string a = std::string(r) + ".1", b = std::string(r) + ".2";
        op(FieldOp::scale, a.c_str(), A1, nullptr, nullptr, v1);
        op(FieldOp::scale, b.c_str(), A2, nullptr, nullptr, v2);
        op(FieldOp::add, r, a.c_str(), b.c_str());
    }

    //- r = alpha1*metalProperty(v1, vB) + alpha2*v2, as (alpha1*M) +
    //  (alpha2*v2) (updateProperties.C); without metal B mix(r, alpha1,
    //  alpha2, v1, v2)
    void mixMetal(const char* r, const scalar v1, const scalar vB, const scalar v2)
    {
        using gpufv::FieldOp;
        const char* a1 = alpha1Name_.c_str();
        const char* a2 = alpha2Name_.c_str();
        if (!metalB_)
        {
            mix(r, a1, a2, v1, v2);
            return;
        }
        const std::string n(r);
        metalProperty((n + ".M").c_str(), v1, vB);
        op(FieldOp::multiply, (n + ".1").c_str(), a1, (n + ".M").c_str());
        op(FieldOp::scale, (n + ".2").c_str(), a2, nullptr, nullptr, v2);
        op(FieldOp::add, r, (n + ".1").c_str(), (n + ".2").c_str());
    }

    //- GPUFV_SPEEDUP bit 32: a solid-mode step after the first one that
    //  does not write: the flow-only work is skipped (its results are
    //  those of the previous step or unused)
    bool leanSolidStep() const
    {
        return
            leanSolid_ && solid_ && solidLeanReady_
         && !session_.writingThisStep();
    }

    //- updateProperties.C: properties from alpha^{n+1}, epsilon1^n and
    //  T^n; the epsilon1 mask and the masked gh, ghf. Then momentumPredictor's
    //  pointwise fields (DC, Marangoni, pVap: from the same epsilon1^n, T^n
    //  and the previous step's gradT)
    void updateProperties()
    {
        using gpufv::FieldOp;
        using gpufv::Fvc;
        const char* a1 = alpha1Name_.c_str();
        const char* a2 = alpha2Name_.c_str();

        if (fusedProperties_ && !metalB_)
        {
            // GPUFV_SPEEDUP bit 16 with one metal: the operations below in
            // one pass, only the seven properties stored
            fieldProgram p;
            auto mixP = [&]
            (
                const std::string& r, const scalar v1, const scalar v2
            )
            {
                const char* x1 = p.name(r + ".1");
                const char* x2 = p.name(r + ".2");
                p.op(FieldOp::scale, x1, a1, nullptr, nullptr, v1);
                p.op(FieldOp::scale, x2, a2, nullptr, nullptr, v2);
                p.op(FieldOp::add, p.name(r), x1, x2);
            };
            auto blendP = [&]
            (
                const char* r,
                const scalar l1, const scalar l2, const scalar s1, const scalar s2
            )
            {
                const std::string n(r);
                mixP(n + ".l", l1, l2);
                p.op(FieldOp::multiply, p.name(n + ".el"), "epsilon1", p.name(n + ".l"));
                p.op(FieldOp::oneMinus, p.name(n + ".1-eps"), "epsilon1");
                mixP(n + ".s", s1, s2);
                p.op(FieldOp::multiply, p.name(n + ".es"), p.name(n + ".1-eps"), p.name(n + ".s"));
                p.op(FieldOp::add, r, p.name(n + ".el"), p.name(n + ".es")).store();
            };
            blendP("cp", th1_.cp, th2_.cp, th1_.cpSolid, th2_.cpSolid);
            blendP("kappa", th1_.kappa, th2_.kappa, th1_.kappaSolid, th2_.kappaSolid);
            mixP("TSolidus", th1_.Tsolidus, th2_.Tsolidus);
            p.store();
            mixP("TLiquidus", th1_.Tliquidus, th2_.Tliquidus);
            p.store();
            mixP("LatentHeat", th1_.LatentHeat, th2_.LatentHeat);
            p.store();
            mixP("beta", th1_.beta, th2_.beta);
            p.store();
            p.op(FieldOp::multiply, "rhok.eb", "epsilon1", "beta")
             .op(FieldOp::subtract, "rhok.dT", "Temperature", "TSolidus")
             .op(FieldOp::multiply, "rhok.x", "rhok.eb", "rhok.dT")
             .op(FieldOp::maxZero, "rhok.m", "rhok.x")
             .op(FieldOp::oneMinus, "rhok", "rhok.m").store()
             .run(engine_);
        }
        else if (fusedProperties_)
        {
            // GPUFV_SPEEDUP bit 16 with metal B: the operations of the
            // branch below in two passes (cp, kappa; the rest), only the
            // seven properties stored
            auto mixMetalP = [&]
            (
                fieldProgram& p, const std::string& r,
                const scalar v1, const scalar vB, const scalar v2
            )
            {
                metalProperty(p, r + ".M", v1, vB);
                const char* x1 = p.name(r + ".1");
                const char* x2 = p.name(r + ".2");
                p.op(FieldOp::multiply, x1, a1, p.name(r + ".M"));
                p.op(FieldOp::scale, x2, a2, nullptr, nullptr, v2);
                p.op(FieldOp::add, p.name(r), x1, x2);
            };
            auto blendP = [&]
            (
                fieldProgram& p, const char* r,
                const scalar l1, const scalar lB, const scalar l2,
                const scalar s1, const scalar sB, const scalar s2
            )
            {
                const std::string n(r);
                mixMetalP(p, n + ".l", l1, lB, l2);
                p.op(FieldOp::multiply, p.name(n + ".el"), "epsilon1", p.name(n + ".l"));
                p.op(FieldOp::oneMinus, p.name(n + ".1-eps"), "epsilon1");
                mixMetalP(p, n + ".s", s1, sB, s2);
                p.op(FieldOp::multiply, p.name(n + ".es"), p.name(n + ".1-eps"), p.name(n + ".s"));
                p.op(FieldOp::add, r, p.name(n + ".el"), p.name(n + ".es")).store();
            };
            {
                fieldProgram p;
                blendP
                (
                    p, "cp", th1_.cp, thB_.cp, th2_.cp,
                    th1_.cpSolid, thB_.cpSolid, th2_.cpSolid
                );
                blendP
                (
                    p, "kappa", th1_.kappa, thB_.kappa, th2_.kappa,
                    th1_.kappaSolid, thB_.kappaSolid, th2_.kappaSolid
                );
                p.run(engine_);
            }
            fieldProgram p;
            mixMetalP(p, "TSolidus", th1_.Tsolidus, thB_.Tsolidus, th2_.Tsolidus);
            p.store();
            mixMetalP(p, "TLiquidus", th1_.Tliquidus, thB_.Tliquidus, th2_.Tliquidus);
            p.store();
            mixMetalP(p, "LatentHeat", th1_.LatentHeat, thB_.LatentHeat, th2_.LatentHeat);
            p.store();
            mixMetalP(p, "beta", th1_.beta, thB_.beta, th2_.beta);
            p.store();
            p.op(FieldOp::multiply, "rhok.eb", "epsilon1", "beta")
             .op(FieldOp::subtract, "rhok.dT", "Temperature", "TSolidus")
             .op(FieldOp::multiply, "rhok.x", "rhok.eb", "rhok.dT")
             .op(FieldOp::maxZero, "rhok.m", "rhok.x")
             .op(FieldOp::oneMinus, "rhok", "rhok.m").store()
             .run(engine_);
        }
        else
        {
            // cp = (eps*(a1 M(cp1, cpB) + a2 cp2))
            //    + ((1 - eps)*(a1 M(cp1s, cpBs) + a2 cp2s)), M = metalProperty
            // (without metal B mixMetal is mix: a1 cp1 + a2 cp2)
            auto blend = [&]
            (
                const char* r,
                const scalar l1, const scalar lB, const scalar l2,
                const scalar s1, const scalar sB, const scalar s2
            )
            {
                const std::string n(r);
                mixMetal((n + ".l").c_str(), l1, lB, l2);
                op(FieldOp::multiply, (n + ".el").c_str(), "epsilon1", (n + ".l").c_str());
                op(FieldOp::oneMinus, (n + ".1-eps").c_str(), "epsilon1");
                mixMetal((n + ".s").c_str(), s1, sB, s2);
                op(FieldOp::multiply, (n + ".es").c_str(), (n + ".1-eps").c_str(), (n + ".s").c_str());
                op(FieldOp::add, r, (n + ".el").c_str(), (n + ".es").c_str());
            };
            blend
            (
                "cp", th1_.cp, thB_.cp, th2_.cp,
                th1_.cpSolid, thB_.cpSolid, th2_.cpSolid
            );
            blend
            (
                "kappa", th1_.kappa, thB_.kappa, th2_.kappa,
                th1_.kappaSolid, thB_.kappaSolid, th2_.kappaSolid
            );
            mixMetal("TSolidus", th1_.Tsolidus, thB_.Tsolidus, th2_.Tsolidus);
            mixMetal("TLiquidus", th1_.Tliquidus, thB_.Tliquidus, th2_.Tliquidus);
            mixMetal("LatentHeat", th1_.LatentHeat, thB_.LatentHeat, th2_.LatentHeat);
            mixMetal("beta", th1_.beta, thB_.beta, th2_.beta);

            // rhok = 1.0 - max(((eps*beta)*(T - TSolidus)), 0)
            op(FieldOp::multiply, "rhok.eb", "epsilon1", "beta");
            op(FieldOp::subtract, "rhok.dT", "Temperature", "TSolidus");
            op(FieldOp::multiply, "rhok.x", "rhok.eb", "rhok.dT");
            op(FieldOp::maxZero, "rhok.m", "rhok.x");
            op(FieldOp::oneMinus, "rhok", "rhok.m");
        }

        // Write time only (writeDiagnostics)
        if (session_.writingThisStep())
        {
            updateNneps1();
        }

        // GPUFV_SPEEDUP bit 32: in solid mode the rest feeds only the
        // momentum and pressure equations, which are not solved. The energy
        // equation's magGradAlpha depends on gradAlpha1 alone, which solid
        // mode does not change. Computed at writes (the written fields).
        if (leanSolidStep())
        {
            return;
        }

        // The mask, DC, magGradAlpha, Marangoni, pVap
        {
            gpufv::FvcCall c;
            c.op = Fvc::averageVol;
            c.result = "average(epsilon1)";
            c.field = "epsilon1";
            engine_.fvc(c);
        }
        gpufv::BeamMomentumCall m;
        m.epsilon = "epsilon1";
        m.epsilonAverage = "average(epsilon1)";
        m.gradAlpha = gradAlpha1_;
        m.gradT = "gradT";
        m.T = "Temperature";
        m.deltaN = deltaN_;
        m.dsigmadT = dsigmadT_;
        m.TvapLow = Tvap_ - (TSmooth_/2.0);
        m.TSmooth = TSmooth_;
        m.Tvap = Tvap_;
        m.R = R_;
        m.LM = LHV_*Mm_;
        m.pVapFactor = pVapFactor_;
        m.p0 = p0_;
        // Metal B (momentumPredictor.C:47-96)
        m.blendedMarangoni = metalBSigma_ || metalBdSigmadT_;
        m.solutal = metalBSigma_;
        m.metalBVapour = metalBVapour_;
        m.surfaceFraction = "metalBSurfaceFraction";
        m.gradSurfaceFraction = "gradMetalBSurfaceFraction";
        m.moleFraction = "metalBMoleFraction";
        m.dsigmadTDiff = dsigmadTB_ - dsigmadT_;
        m.sigmaDiff = sigmaB_ - sigmaA_;
        m.TvapLowB = TvapB_ - (TSmooth_/2.0);
        m.TvapB = TvapB_;
        m.LMB = LHVB_*MmB_;
        // The temperature-dependent dsigmadT (off by default)
        m.sahooA = sahooA_;
        m.sahooB = sahooB_ && m.blendedMarangoni;
        if (sahooA_)
        {
            m.coeffsA = sahooCoeffs(sahooInA_);
        }
        if (m.sahooB)
        {
            m.coeffsB = sahooCoeffs(sahooInB_);
        }
        if (sahooA_ || sahooB_)
        {
            m.dsigmadTField = "dsigmadT";
        }
        engine_.beamMomentumSources(m);

        if (!solidMarangoni_ || !solidSurfaceTension_)
        {
            updateSurfaceLiquid();
        }
        if (!solidMarangoni_)
        {
            op(FieldOp::multiply, "Marangoni.liquidSurface", "surfaceLiquid",
                "Marangoni");
            engine_.assignField(id("Marangoni"), id("Marangoni.liquidSurface"));
        }

        // gh = mask*(g & C); ghf = interpolate(mask)*(g & Cf)
        op(FieldOp::multiply, "gh", "epsilon1mask", "gpuFV:g&C");
        fvc(Fvc::interpolate, "interpolate(epsilon1mask)", "epsilon1mask");
        op(FieldOp::multiply, "ghf", "interpolate(epsilon1mask)", "gpuFV:g&Cf");
    }

    //- Write-time diagnostic nneps1 =
    //  grad(epsilon1)/(mag(grad(epsilon1)) + deltaN)
    void updateNneps1()
    {
        using gpufv::Fvc;
        using gpufv::FieldOp;
        fvc(Fvc::grad, "grad(epsilon1)", "epsilon1");
        op(FieldOp::mag, "mag(grad(epsilon1))", "grad(epsilon1)");
        op(FieldOp::scale, "gpuFV:deltaN", "gpuFV:one", nullptr, nullptr, deltaN_);
        op(FieldOp::add, "mag(grad(epsilon1))+deltaN", "mag(grad(epsilon1))",
            "gpuFV:deltaN");
        op(FieldOp::divide, "nneps1", "grad(epsilon1)",
            "mag(grad(epsilon1))+deltaN");
    }

    //- surfaceLiquid = clamp01((T - Ts)/(Tl - Ts)) with the metal's
    //  solidus and liquidus (the lower of metal A's and B's): the liquid
    //  share of an interface cell's surface, from T^n as Marangoni
    void updateSurfaceLiquid()
    {
        using gpufv::FieldOp;
        op(FieldOp::scale, "surfaceLiquid.Ts", "gpuFV:one", nullptr, nullptr,
            surfaceTs_);
        op(FieldOp::subtract, "surfaceLiquid.dT", "Temperature",
            "surfaceLiquid.Ts");
        op(FieldOp::scale, "surfaceLiquid.x", "surfaceLiquid.dT", nullptr,
            nullptr, 1.0/max(surfaceTl_ - surfaceTs_, SMALL));
        op(FieldOp::clamp01, "surfaceLiquid", "surfaceLiquid.x");
    }

    //- The beam power at time t: HS_Q, after tshift max(HS_Q -
    //  Q_ramp_rate*(t - tshift), 0), or the HS_Q_profile
    scalar beamPower(const scalar t) const
    {
        if (QProfile_.valid())
        {
            return max(QProfile_->value(t), scalar(0));
        }
        return t > tshift_ ? max(HS_Q_ - QRampRate_*(t - tshift_), scalar(0)) : HS_Q_;
    }

    //- The peak T over the metal cells (alpha1 > 0.5); downloads alpha1 and T
    scalar metalPeakT()
    {
        std::vector<scalar> a(mesh_.nCells()), T(mesh_.nCells());
        gpufv::FieldOutView oa, oT;
        oa.internal = a.data();
        oT.internal = T.data();
        engine_.downloadField(id(alpha1Name_.c_str()), oa);
        engine_.downloadField(T_, oT);
        scalar m = -vGreat;
        for (size_t i = 0; i < a.size(); ++i)
        {
            if (a[i] > 0.5 && T[i] > m)
            {
                m = T[i];
            }
        }
        return m;
    }

    //- Solid mode from now on: no flow (U, grad(U), phi, rhoPhi 0)
    void enterSolidMode(const scalar peakT)
    {
        using gpufv::FieldOp;
        solid_ = true;
        solidLeanReady_ = false;
        solidEntryQ_ = beamPower(runTime_.value());
        fullDeltaT_ = runTime_.deltaTValue();
        for (const char* f : {"U", "phi", "rhoPhi"})
        {
            const std::string z = std::string("solidMode:") + f;
            op(FieldOp::scale, z.c_str(), f, nullptr, nullptr, 0);
            engine_.assignField(id(f), id(z.c_str()));
        }
        fvc(gpufv::Fvc::grad, "grad(U)", "U");
        correctCoNum();
        Info<< "gpuFV: solid mode from t = " << runTime_.value()
            << " s (metal peak T " << peakT << " K, TSolidus " << surfaceTs_
            << " K): energy equation only, maxDeltaT " << solidMaxDeltaT_
            << endl;
    }

    //- Back to full steps (the beam is on again): the flow from rest (U,
    //  phi and rhoPhi are still 0), deltaT from the last full step's
    void leaveSolidMode(const scalar tNext)
    {
        solid_ = false;
        solidLeanReady_ = false;
        leftSolid_ = true;
        if (fullDeltaT_ > 0 && fullDeltaT_ < runTime_.deltaTValue())
        {
            runTime_.setDeltaT(fullDeltaT_);
        }
        Info<< "gpuFV: solid mode left at t = " << runTime_.value()
            << " s: the beam power rises to " << beamPower(tNext)
            << " W (it was " << solidEntryQ_ << " W at entry); full steps"
            << " again from deltaT " << runTime_.deltaTValue() << endl;
    }

    //- heatSource.C's updateHeatSource at the current (new) time; the
    //  BeamProfile diagnostic too when writing
    void updateHeatSource(const bool profile)
    {
        using constant::mathematical::pi;
        const scalar t = runTime_.value();
        const scalar focnow =
            t > tshift_ ? focY_ - focShiftVel_*(t - tshift_) : focY_;
        const scalar Qnow = beamPower(t);

        // GPUFV_SPEEDUP bit 32: zero power again gives the same (zero)
        // sourceTerm; computed anyway when it writes the BeamProfile or
        // logs the rays' powers
        const bool rayReport =
            rays_
         && rayReportInterval_ > 0
         && runTime_.timeIndex() % rayReportInterval_ == 0;
        if (leanSolid_ && Qnow == 0 && heatSourceZero_ && !profile && !rayReport)
        {
            return;
        }
        heatSourceZero_ = (Qnow == 0);

        gpufv::BeamHeatSourceCall c;
        c.result = "sourceTerm";
        c.alpha = alpha1Name_.c_str();
        c.yDim = "yDim";
        c.cutoff = cutoff_;
        c.Q = Qnow;
        c.focY = focnow;
        c.xc = HS_bg_ + amplitude_*Foam::cos(2.0*pi*frequency_*t);
        c.zc = HS_velocity_*t + HS_lg_;
        c.a = HS_a_;
        c.YR = Y_R_;
        // BeamProfile at write times (writeDiagnostics)
        c.profile = profile ? "BeamProfile" : nullptr;
        if (rays_)
        {
            gpufv::BeamRayTraceCall r;
            r.result = c.result;
            r.alpha = c.alpha;
            r.gradAlpha = gradAlpha1_;
            r.cutoff = c.cutoff;
            r.Q = c.Q;
            r.focY = c.focY;
            r.xc = c.xc;
            r.zc = c.zc;
            r.a = c.a;
            r.YR = c.YR;
            r.spacing = raySpacing_;
            r.extent = rayExtent_;
            r.maxReflections = rayMaxRefl_;
            r.fresnel = rayFresnel_;
            r.fresnelEpsilon = rayEps_;
            r.absorptivity = rayAbsorptivity_;
            r.minPower = rayMinPower_;
            if (metalB_)
            {
                r.metalBFraction = "metalBFraction";
                r.fresnelEpsilonB = rayEpsB_;
            }
            r.reportBandX = HS_bg_;
            r.reportBandHalfWidth = 0.5*rayReportBand_;
            r.profile = c.profile;
            r.diagnostics = profile || rayReport;
            // The ray paths at write times only: other steps are unchanged
            r.pathEvery = profile ? rayPathEvery() : 0;
            const gpufv::BeamRayTraceResult res = engine_.beamRayTrace(r);
            if (r.diagnostics)
            {
                Info<< "gpuFV: beam rays at t = " << t << ": " << Qnow
                    << " W in " << res.nRays << " rays: absorbed "
                    << res.absorbed << " W, escaped " << res.escaped
                    << " W, lost " << res.lost << " W" << endl;
                Info<< "gpuFV: beam rays escaped: launch side "
                    << res.escapedLaunchSide << " W, far side direct "
                    << res.escapedFarDirect << " W, far side reflected "
                    << res.escapedFarReflected << " W, sides "
                    << res.escapedSides << " W";
                if (rayReportBand_ > 0)
                {
                    Info<< "; far side direct within " << rayReportBand_
                        << " m about x = " << HS_bg_ << " "
                        << res.escapedFarDirectBand << " W";
                }
                if (metalB_)
                {
                    Info<< "; absorbed in metal B " << res.absorbedB << " W";
                }
                Info<< endl;
            }
            if (r.pathEvery > 0)
            {
                writeRayPaths(res, t);
            }
            return;
        }
        engine_.beamHeatSource(c);
    }

    //- The mesh's rectilinear lattice for the ray-traced heat source: the
    //  distinct point coordinates along x, y and z (relative tolerance 1e-9
    //  of the extent) as the cell edges, each cell at the lattice position
    //  of its centre. Fatal if the mesh is not such a lattice.
    void setRayGrid()
    {
        const pointField& pp = mesh_.points();
        const boundBox bb(pp);
        std::vector<scalar> e[3];
        for (direction d = 0; d < 3; d++)
        {
            std::vector<scalar> v(pp.size());
            forAll(pp, pointi)
            {
                v[pointi] = pp[pointi][d];
            }
            std::sort(v.begin(), v.end());
            const scalar tol = 1e-9*max(bb.max()[d] - bb.min()[d], small);
            for (const scalar x : v)
            {
                if (e[d].empty() || x - e[d].back() > tol)
                {
                    e[d].push_back(x);
                }
            }
        }
        const label nx = label(e[0].size()) - 1;
        const label ny = label(e[1].size()) - 1;
        const label nz = label(e[2].size()) - 1;
        bool ok = nx > 0 && ny > 0 && nz > 0 && nx*ny*nz == mesh_.nCells();
        std::vector<label> cells(ok ? std::size_t(nx)*ny*nz : 0, -1);
        const vectorField& C = mesh_.C().primitiveField();
        for (label c = 0; ok && c < mesh_.nCells(); c++)
        {
            label ijk[3];
            for (direction d = 0; d < 3; d++)
            {
                ijk[d] =
                    label
                    (
                        std::upper_bound(e[d].begin(), e[d].end(), C[c][d])
                      - e[d].begin()
                    ) - 1;
                if (ijk[d] < 0 || ijk[d] >= label(e[d].size()) - 1)
                {
                    ok = false;
                }
            }
            if (!ok)
            {
                break;
            }
            const std::size_t q =
                ijk[0] + std::size_t(nx)*(ijk[1] + std::size_t(ny)*ijk[2]);
            if (cells[q] != -1)
            {
                ok = false;
                break;
            }
            cells[q] = c;
        }
        if (!ok)
        {
            FatalErrorInFunction
                << "MELTING HS_model rayTracing needs a single-block"
                << " structured mesh (a rectilinear lattice of cells)"
                << exit(FatalError);
        }
        gpufv::RayGridView g;
        g.nx = nx;
        g.ny = ny;
        g.nz = nz;
        g.xEdges = e[0].data();
        g.yEdges = e[1].data();
        g.zEdges = e[2].data();
        g.cells = cells.data();
        engine_.setRayGrid(g);
        Info<< "gpuFV: laser heat source by ray tracing on the " << nx << " x "
            << ny << " x " << nz << " cell lattice from y = " << e[1][0]
            << ": rays every " << raySpacing_ << " w within " << rayExtent_
            << " w, up to " << rayMaxRefl_ << " reflections, "
            << (rayFresnel_ ? "Fresnel absorptivity, epsilon " : "absorptivity ")
            << (rayFresnel_ ? rayEps_ : rayAbsorptivity_);
        if (rayPathEvery() > 0)
        {
            Info<< "; ray paths every " << rayPathEvery()*raySpacing_
                << " w at writes (rayPaths.vtk)";
        }
        Info<< endl;
        if (rayEpsB_ != rayEps_)
        {
            if (metalB_ && rayFresnel_)
            {
                Info<< "gpuFV: ray absorptivity epsilon A " << rayEps_
                    << ", epsilon B " << rayEpsB_ << " (metal B blend)" << endl;
            }
            else
            {
                Info<< "gpuFV: HS_fresnelEpsilonB " << rayEpsB_
                    << " is not used ("
                    << (metalB_ ? "HS_rayAbsorption constant" : "no metal B")
                    << ")" << endl;
            }
        }
    }

    //- The launch-grid step of the recorded ray paths (HS_rayPathSpacing in
    //  units of HS_raySpacing, at least 1), 0 for none
    label rayPathEvery() const
    {
        return rayPathSpacing_ > 0
          ? max(label(1), label(std::lround(rayPathSpacing_/raySpacing_)))
          : 0;
    }

    //- The recorded ray paths in the time directory as VTK lines (legacy
    //  ASCII polydata), rayPaths.vtk: point data power [W] (what the ray
    //  carries on from that vertex), cell data end (0 left the lattice, 1
    //  ended by HS_rayMaxReflections, HS_rayMinPower or the step limit)
    void writeRayPaths(const gpufv::BeamRayTraceResult& res, const scalar t)
    const
    {
        if (!Pstream::master())
        {
            return;
        }
        const label nRay = label(res.pathEnd.size());
        const label nPts = res.pathStart.empty() ? 0 : res.pathStart.back();
        mkDir(runTime_.timePath());
        OFstream os(runTime_.timePath()/"rayPaths.vtk");
        os.precision(10);
        os  << "# vtk DataFile Version 3.0" << nl
            << "gpuFV beam ray paths at t = " << t << " s: " << nRay << " of "
            << res.nRays << " rays" << nl
            << "ASCII" << nl
            << "DATASET POLYDATA" << nl
            << "POINTS " << nPts << " double" << nl;
        for (label q = 0; q < nPts; q++)
        {
            os  << res.pathPoints[4*q] << ' ' << res.pathPoints[4*q + 1] << ' '
                << res.pathPoints[4*q + 2] << nl;
        }
        os  << "LINES " << nRay << ' ' << nRay + nPts << nl;
        for (label r = 0; r < nRay; r++)
        {
            os  << res.pathStart[r + 1] - res.pathStart[r];
            for (label q = res.pathStart[r]; q < res.pathStart[r + 1]; q++)
            {
                os  << ' ' << q;
            }
            os  << nl;
        }
        os  << "POINT_DATA " << nPts << nl
            << "SCALARS power double 1" << nl
            << "LOOKUP_TABLE default" << nl;
        for (label q = 0; q < nPts; q++)
        {
            os  << res.pathPoints[4*q + 3] << nl;
        }
        os  << "CELL_DATA " << nRay << nl
            << "SCALARS end int 1" << nl
            << "LOOKUP_TABLE default" << nl;
        for (label r = 0; r < nRay; r++)
        {
            os  << res.pathEnd[r] << nl;
        }
        writeRayPathSeries();
    }

    //- rayPaths.vtk.series in the case directory: ParaView's index of the
    //  writes' rayPaths.vtk (a time slider over the ray paths)
    void writeRayPathSeries() const
    {
        std::vector<std::pair<scalar, word>> w;
        const fileNameList dirs(readDir(runTime_.path(), fileType::directory));
        forAll(dirs, i)
        {
            scalar t = 0;
            if
            (
                readScalar(dirs[i].c_str(), t)
             && isFile(runTime_.path()/dirs[i]/"rayPaths.vtk")
            )
            {
                w.push_back({t, dirs[i]});
            }
        }
        std::sort(w.begin(), w.end());
        OFstream os(runTime_.path()/"rayPaths.vtk.series");
        os  << "{" << nl
            << "  \"file-series-version\" : \"1.0\"," << nl
            << "  \"files\" : [" << nl;
        for (std::size_t i = 0; i < w.size(); i++)
        {
            os  << "    { \"name\" : \"" << w[i].second.c_str()
                << "/rayPaths.vtk\", \"time\" : " << w[i].second.c_str()
                << " }" << (i + 1 < w.size() ? "," : "") << nl;
        }
        os  << "  ]" << nl << "}" << nl;
    }


    //- gpuFV's fusionZone = running max of alpha1*epsilon1 (the metal's
    //  liquid fraction: epsilon1 is 1 in the gas) and Tmax = running max of
    //  T since the start time (not in beamWeldFoam; for melt-pool and
    //  fusion-zone extraction)
    void updateRunningMaxima()
    {
        using gpufv::FieldOp;
        if (fusedProperties_)
        {
            // GPUFV_SPEEDUP bit 16: one pass, both maxima in place
            fieldProgram()
                .op(FieldOp::multiply, "alpha1*epsilon1", alpha1Name_.c_str(), "epsilon1")
                .op(FieldOp::maximum, "fusionZone", "fusionZone", "alpha1*epsilon1")
                .store()
                .op(FieldOp::maximum, "Tmax", "Tmax", "Temperature").store()
                .run(engine_);
            return;
        }
        op(FieldOp::multiply, "alpha1*epsilon1", alpha1Name_.c_str(), "epsilon1");
        op(FieldOp::maximum, "fusionZone.new", "fusionZone", "alpha1*epsilon1");
        assign(id("fusionZone"), "fusionZone.new");
        op(FieldOp::maximum, "Tmax.new", "Tmax", "Temperature");
        assign(id("Tmax"), "Tmax.new");
    }


    // Hooks

        void surfaceTensionForce() override
        {
            // (stf + interpolate(pVap)*snGrad(alpha1))*interpolate(damper),
            // damper 1
            using gpufv::FieldOp;
            if (metalBSigma_)
            {
                // Metal B's surface tension (beamWeldFoam.C:685-699):
                // stf = interpolate((sigma*K)*(1 + cS*((sigmaB/sigmaA) - 1)))
                //      *snGrad(alpha1)
                if (fusedProperties_)
                {
                    // GPUFV_SPEEDUP bit 16: one pass
                    fieldProgram()
                        .op(FieldOp::scale, "sigmaK", "interfaceProperties:K",
                            nullptr, nullptr, sigma_)
                        .op(FieldOp::scale, "mB:cS*r", "metalBSurfaceFraction",
                            nullptr, nullptr, (sigmaB_/sigmaA_) - 1)
                        .op(FieldOp::add, "mB:sigmaRatio", "gpuFV:one", "mB:cS*r")
                        .op(FieldOp::multiply, "mB:sigmaK*sigmaRatio", "sigmaK",
                            "mB:sigmaRatio").store()
                        .run(engine_);
                }
                else
                {
                    op(FieldOp::scale, "sigmaK", "interfaceProperties:K",
                        nullptr, nullptr, sigma_);
                    op(FieldOp::scale, "mB:cS*r", "metalBSurfaceFraction",
                        nullptr, nullptr, (sigmaB_/sigmaA_) - 1);
                    op(FieldOp::add, "mB:sigmaRatio", "gpuFV:one", "mB:cS*r");
                    op(FieldOp::multiply, "mB:sigmaK*sigmaRatio", "sigmaK",
                        "mB:sigmaRatio");
                }
                fvc(gpufv::Fvc::interpolate, "mB:interpolate(sigmaK*sigmaRatio)",
                    "mB:sigmaK*sigmaRatio");
                fvc(gpufv::Fvc::snGrad, "snGrad(alpha1)", alpha1Name_.c_str());
                op(FieldOp::multiply, "surfaceTensionForce",
                    "mB:interpolate(sigmaK*sigmaRatio)", "snGrad(alpha1)");
            }
            else
            {
                incompressibleVoFSolver::surfaceTensionForce();
            }
            fvc(gpufv::Fvc::interpolate, "interpolate(pVap)", "pVap");
            op(FieldOp::multiply, "interpolate(pVap)*snGrad(alpha1)",
                "interpolate(pVap)", "snGrad(alpha1)");
            op(FieldOp::add, "surfaceTensionForce.beam", "surfaceTensionForce",
                "interpolate(pVap)*snGrad(alpha1)");
            if (!solidSurfaceTension_)
            {
                fvc(gpufv::Fvc::interpolate, "interpolate(surfaceLiquid)",
                    "surfaceLiquid");
                op(FieldOp::multiply, "surfaceTensionForce.liquidSurface",
                    "interpolate(surfaceLiquid)", "surfaceTensionForce.beam");
                engine_.assignField
                (
                    id("surfaceTensionForce"),
                    id("surfaceTensionForce.liquidSurface")
                );
                return;
            }
            engine_.assignField
            (
                id("surfaceTensionForce"), id("surfaceTensionForce.beam")
            );
        }

        void buoyancyFlux() override
        {
            // ghf*snGrad(rho*rhok)
            op(gpufv::FieldOp::multiply, "(rho*rhok)", "rho", "rhok");
            fvc(gpufv::Fvc::snGrad, "snGrad((rho*rhok))", "(rho*rhok)");
            op(gpufv::FieldOp::multiply, "phig.buoyancy", "ghf",
                "snGrad((rho*rhok))");
        }

        void momentumSources() override
        {
            // + Sp(DC, U) - Marangoni*damper (damper 1)
            const int m = fvm(gpufv::Fvm::Sp, "U", "DC");
            engine_.matrixAdd(UEqn_, m);
            engine_.destroyMatrix(m);
            engine_.matrixAddSource(UEqn_, "Marangoni", -1);
        }

        const char* pressureGh() override
        {
            // (rho*gh)*rhok
            op(gpufv::FieldOp::multiply, "rho*gh*rhok", "rho*gh", "rhok");
            return "rho*gh*rhok";
        }

        void mixtureCorrections() override
        {
            // Metal B: transport, then rho, rhoPhi and nu
            // (beamWeldFoam.C:664-668)
            if (metalB_)
            {
                transportMetalB();
                correctMetalBDensity(true);
                mark("metal B: transport, fractions, density");
            }
        }


public:

    explicit beamWeldFoamSolver(Session& session)
    :
        incompressibleVoFSolver(session)
    {
        const dictionary& melting = mesh_.solution().dict().subDict("MELTING");
        if (melting.lookupOrDefault<bool>("damperSwitch", false))
        {
            unsupported("MELTING damperSwitch");
        }
        if (!melting.lookupOrDefault<bool>("writeDiagnostics", true))
        {
            unsupported("MELTING writeDiagnostics no");
        }
        // Required, as in beamWeldFoam.C (a case without them fails on the
        // CPU too)
        minTCorr_ = melting.lookup<label>("minTempCorrector");
        maxTCorr_ = melting.lookup<label>("maxTempCorrector");
        epsilonTol_ = melting.lookup<scalar>("epsilonTolerance");
        epsilonRel_ = melting.lookup<scalar>("epsilonRelaxation");
        latentLin_ =
            melting.lookupOrDefault<bool>("latentHeatLinearisation", true);
        evapLin_ =
            melting.lookupOrDefault<bool>("evaporationLinearisation", true);
        if (!latentLin_)
        {
            unsupported("MELTING latentHeatLinearisation no");
        }
        HS_a_ = melting.lookup<scalar>("HS_a");
        HS_bg_ = melting.lookup<scalar>("HS_bg");
        HS_velocity_ = melting.lookup<scalar>("HS_velocity");
        HS_lg_ = melting.lookup<scalar>("HS_lg");
        HS_Q_ = melting.lookup<scalar>("HS_Q");
        cutoff_ = melting.lookup<scalar>("HS_deposition_cutoff");
        amplitude_ = melting.lookup<scalar>("Oscillation_Amplitude");
        frequency_ = melting.lookup<scalar>("Oscillation_Frequency");
        Y_R_ = melting.lookup<scalar>("Y_R");
        focY_ = melting.lookup<scalar>("focY");
        focShiftVel_ = melting.lookup<scalar>("foc_shift_vel");
        QRampRate_ = melting.lookup<scalar>("Q_ramp_rate");
        tshift_ = melting.lookup<scalar>("tshift");
        pVapFactor_ = melting.lookupOrDefault<scalar>("pVapFactor", 0.54);
        if (pVapFactor_ != 0.54)
        {
            Info<< "gpuFV: recoil pressure factor pVapFactor " << pVapFactor_
                << " (beamWeldFoam: 0.54)" << endl;
        }
        if (melting.found("HS_Q_profile"))
        {
            // e.g. HS_Q_profile table ((0 0) (0.005 1500) (0.17 1500)
            // (0.172 0)); (linear, clamped outside the table). tshift still
            // moves the focus (foc_shift_vel)
            QProfile_ = Function1<scalar>::New
            (
                "HS_Q_profile", runTime_.userUnits(), dimPower, melting
            );
            Info<< "gpuFV: beam power from MELTING HS_Q_profile ("
                << QProfile_->type() << "), not from HS_Q and Q_ramp_rate"
                << endl;
        }
        const word hsModel(melting.lookupOrDefault<word>("HS_model", "column"));
        if (hsModel == "rayTracing")
        {
            rays_ = true;
            const word absorption
            (
                melting.lookupOrDefault<word>("HS_rayAbsorption", "fresnel")
            );
            if (absorption != "fresnel" && absorption != "constant")
            {
                FatalIOErrorInFunction(melting)
                    << "HS_rayAbsorption " << absorption
                    << ": fresnel or constant" << exit(FatalIOError);
            }
            rayFresnel_ = absorption == "fresnel";
            rayEps_ = melting.lookupOrDefault<scalar>("HS_fresnelEpsilon", 0.25);
            rayEpsB_ =
                melting.lookupOrDefault<scalar>("HS_fresnelEpsilonB", rayEps_);
            rayReportBand_ =
                melting.lookupOrDefault<scalar>("HS_rayReportBand", 0);
            if (rayEpsB_ < 0)
            {
                FatalIOErrorInFunction(melting)
                    << "HS_fresnelEpsilonB " << rayEpsB_ << ": must be >= 0"
                    << exit(FatalIOError);
            }
            rayAbsorptivity_ =
                melting.lookupOrDefault<scalar>("HS_absorptivity", 1);
            rayMaxRefl_ =
                melting.lookupOrDefault<label>("HS_rayMaxReflections", 20);
            raySpacing_ = melting.lookupOrDefault<scalar>("HS_raySpacing", 0.02);
            rayExtent_ = melting.lookupOrDefault<scalar>("HS_rayExtent", 2);
            rayMinPower_ =
                melting.lookupOrDefault<scalar>("HS_rayMinPower", 1e-4);
            rayReportInterval_ =
                melting.lookupOrDefault<label>("HS_rayReportInterval", 1000);
            rayPathSpacing_ =
                melting.lookupOrDefault<scalar>("HS_rayPathSpacing", 0.25);
        }
        else if (hsModel != "column")
        {
            FatalIOErrorInFunction(melting)
                << "HS_model " << hsModel << ": column or rayTracing"
                << exit(FatalIOError);
        }

        th1_ = readThermal(mesh_, phase1_.name);
        th2_ = readThermal(mesh_, phase2_.name);

        IOdictionary pp
        (
            IOobject
            (
                "phaseProperties", runTime_.constant(), mesh_,
                IOobject::MUST_READ, IOobject::NO_WRITE, false
            )
        );
        dsigmadT_ = pp.lookup<scalar>("dsigmadT");
        {
            const word model =
                pp.lookupOrDefault<word>("dsigmadTModel", "constant");
            if (model == "sahoo")
            {
                sahooA_ = true;
                sahooInA_ =
                    readSahoo(pp.subDict("sahooCoeffs"), nullptr, th1_.Tsolidus);
                Info<< "gpuFV: dsigmadTModel sahoo: phaseProperties dsigmadT "
                    << dsigmadT_ << " is not used for metal A" << endl;
                reportSahoo("metal A", sahooInA_);
            }
            else if (model != "constant")
            {
                FatalIOErrorInFunction(pp)
                    << "dsigmadTModel " << model << ": constant or sahoo"
                    << exit(FatalIOError);
            }
        }
        p0_ = pp.lookup<scalar>("p0");
        Tvap_ = pp.lookup<scalar>("Tvap");
        Mm_ = pp.lookup<scalar>("Mm");
        LHV_ = pp.lookup<scalar>("LatentHeatVap");

        // The optional second metal (its defaults are metal A's)
        readMetalB(pp);

        solidMarangoni_ =
            melting.lookupOrDefault<bool>("solidSurfaceMarangoni", true);
        solidSurfaceTension_ =
            melting.lookupOrDefault<bool>("solidSurfaceTension", true);
        surfaceTs_ = metalB_ ? min(th1_.Tsolidus, thB_.Tsolidus) : th1_.Tsolidus;
        surfaceTl_ =
            metalB_ ? min(th1_.Tliquidus, thB_.Tliquidus) : th1_.Tliquidus;
        solidModeOn_ = melting.lookupOrDefault<bool>("solidMode", false);
        solidStart_ = melting.lookupOrDefault<scalar>("solidModeStart", vGreat);
        solidMargin_ = melting.lookupOrDefault<scalar>("solidModeMargin", 50);
        solidMaxDeltaT_ =
            melting.lookupOrDefault<scalar>("solidModeMaxDeltaT", 1e-4);
        solidCheckInterval_ =
            max(melting.lookupOrDefault<label>("solidModeCheckInterval", 100), 1);
        leanSolid_ = gpufv::speedup(gpufv::speedupSolid);
        if (!solidMarangoni_ || !solidSurfaceTension_)
        {
            Info<< "gpuFV: on solid surfaces (T < " << surfaceTs_ << " K, "
                << "ramped to " << surfaceTl_ << " K) no"
                << (solidMarangoni_ ? "" : " Marangoni force")
                << (!solidMarangoni_ && !solidSurfaceTension_ ? " and no" : "")
                << (solidSurfaceTension_ ? "" : " surface tension") << endl;
        }

        if (engine_.findField("Temperature") < 0)
        {
            unsupported("a case without Temperature");
        }

        // The fields beamWeldFoam registers and writes (beamWeldFoam.C),
        // created when the start time does not have them (t = 0): values
        // 0, calculated patches; epsilon1 is then set by initialize() and
        // gradT stays 0 for the first step, as in beamWeldFoam. They carry
        // beamWeldFoam's dimensions: foamRun reads DC, gradT, Marangoni,
        // sourceTerm, TRHS, ... back (READ_IF_PRESENT) from a time gpuFV
        // wrote, and aborts on a dimension mismatch.
        auto scalarOut = [&](const char* f, const dimensionSet& dims)
        {
            if (engine_.findField(f) < 0)
            {
                session_.addOutputField
                (
                    new volScalarField
                    (
                        IOobject
                        (
                            f, runTime_.name(), mesh_,
                            IOobject::NO_READ, IOobject::AUTO_WRITE
                        ),
                        mesh_,
                        dimensionedScalar(dims, 0)
                    )
                );
            }
        };
        auto vectorOut = [&](const char* f, const dimensionSet& dims)
        {
            if (engine_.findField(f) < 0)
            {
                session_.addOutputField
                (
                    new volVectorField
                    (
                        IOobject
                        (
                            f, runTime_.name(), mesh_,
                            IOobject::NO_READ, IOobject::AUTO_WRITE
                        ),
                        mesh_,
                        dimensionedVector(dims, Zero)
                    )
                );
            }
        };
        const dimensionSet dimPowerDensity(dimPower/dimVolume);
        scalarOut("epsilon1", dimless);
        scalarOut("cp", dimEnergy/dimMass/dimTemperature);
        scalarOut("kappa", dimPower/dimLength/dimTemperature);
        scalarOut("TSolidus", dimTemperature);
        scalarOut("TLiquidus", dimTemperature);
        scalarOut("LatentHeat", dimEnergy/dimMass);
        scalarOut("beta", dimless/dimTemperature);
        scalarOut("rhok", dimless);
        scalarOut("DC", dimDensity/dimTime);
        scalarOut("pVap", dimPressure);
        scalarOut("Qv", dimPower/dimArea);
        scalarOut("TRHS", dimPowerDensity);
        scalarOut("ViscousDissipation", dimPowerDensity);
        scalarOut("sourceTerm", dimPowerDensity);
        scalarOut("ddte1", dimless/dimTime);
        scalarOut("Num_divU", dimless/dimTime);
        scalarOut("BeamProfile", dimPowerDensity);
        scalarOut("fusionZone", dimless);
        scalarOut("Tmax", dimTemperature);
        vectorOut("gradT", dimTemperature/dimLength);
        vectorOut("Marangoni", dimPressure/dimLength);
        vectorOut("nneps1", dimless);
        // The coefficient the Marangoni force used (gpuFV, only with the
        // Sahoo model): written at writes
        if (sahooA_ || sahooB_)
        {
            scalarOut("dsigmadT", dimMass/sqr(dimTime)/dimTemperature);
        }
    }

    word name() const override
    {
        return "beamWeldFoam";
    }

    void initialize() override
    {
        using gpufv::FieldOp;

        incompressibleVoFSolver::initialize();

        T_ = id("Temperature");
        eps_ = id("epsilon1");
        {
            const volScalarField& T =
                mesh_.lookupObject<volScalarField>("Temperature");
            const volScalarField T0("Temperature_0", T);
            T0_ = engine_.addField(fieldUpload(T0).view());
            engine_.setOldTime(T_, T0_);
            const volScalarField& eps =
                mesh_.lookupObject<volScalarField>("epsilon1");
            const volScalarField eps0("epsilon1_0", eps);
            eps0_ = engine_.addField(fieldUpload(eps0).view());
            engine_.setOldTime(eps_, eps0_);
        }

        // (g & C) and (g & Cf): the base's gh and ghf before masking
        op(FieldOp::scale, "gpuFV:g&C", "gh", nullptr, nullptr, 1);
        op(FieldOp::scale, "gpuFV:g&Cf", "ghf", nullptr, nullptr, 1);

        // Heat-source columns and yDim (calcCellGeometry)
        engine_.buildColumns(gpufv::Axis::y, 1e-7);
        {
            volScalarField yDim
            (
                IOobject("yDim", runTime_.name(), mesh_),
                mesh_,
                dimensionedScalar(dimLength, 0)
            );
            const faceList& ff = mesh_.faces();
            const pointField& pp = mesh_.points();
            forAll(mesh_.C(), celli)
            {
                const labelList pLabels(mesh_.cells()[celli].labels(ff));
                pointField pLocal(pLabels.size(), Zero);
                forAll(pLabels, pointi)
                {
                    pLocal[pointi] = pp[pLabels[pointi]];
                }
                yDim[celli] =
                    Foam::max(pLocal & vector(0, 1, 0))
                  - Foam::min(pLocal & vector(0, 1, 0));
            }
            engine_.addField(fieldUpload(yDim).view());
        }
        if (rays_)
        {
            setRayGrid();
        }

        // Metal B: readMetalB's fractions, rho and nu (beamWeldFoam.C:581)
        if (metalB_)
        {
            initializeMetalB();
        }

        // The constructor's epsilon1 = max(min((T - TSolidus)/(TLiquidus -
        // TSolidus), 1), 0) with the starting alpha (H48)
        const char* a1 = alpha1Name_.c_str();
        mixMetal("TSolidus", th1_.Tsolidus, thB_.Tsolidus, th2_.Tsolidus);
        mixMetal("TLiquidus", th1_.Tliquidus, thB_.Tliquidus, th2_.Tliquidus);
        op(FieldOp::subtract, "eps.num", "Temperature", "TSolidus");
        op(FieldOp::subtract, "eps.den", "TLiquidus", "TSolidus");
        op(FieldOp::divide, "eps.q", "eps.num", "eps.den");
        op(FieldOp::clamp01, "eps.new", "eps.q");
        assign(eps_, "eps.new");

        // gradAlpha1, updateProperties; p = p_rgh + rho*gh (masked gh,
        // without rhok)
        fvc(gpufv::Fvc::grad, "gradAlpha1", a1);
        updateProperties();
        op(FieldOp::multiply, "rho*gh", "rho", "gh");
        op(FieldOp::add, "p.new", "p_rgh", "rho*gh");
        assign(p_, "p.new");

        // fusionZone and Tmax include the start time's values (created
        // with 0 when the start time has none)
        updateRunningMaxima();
    }

    void prePredictor() override
    {
        // Old-time values of T and epsilon1 at the first access of a step
        if (runTime_.timeIndex() != beamTimeIndex_)
        {
            beamTimeIndex_ = runTime_.timeIndex();
            engine_.assignField(T0_, T_);
            engine_.assignField(eps0_, eps_);
            if (metalB_)
            {
                engine_.assignField(aB0_, aB_);
            }
        }

        if (solid_)
        {
            // Solid mode: no alpha step; the properties (cp, kappa, ...) and
            // the heat source as usual. The step's old-time values and the
            // engine's Δt come from startStep (prePredictor does that in a
            // full step): without it fvm::ddt kept the last full step's Δt,
            // ~1e-6 s against solidModeMaxDeltaT 1e-4, and T barely changed
            incompressibleVoFSolver::startStep();
            updateProperties();
            updateHeatSource(session_.writingThisStep());
            mark("beam: properties, heat source (solid mode)");
            return;
        }

        // The alpha step, the mixture, rhoPhi and (mixtureCorrections)
        // metal B's transport and corrections
        incompressibleVoFSolver::prePredictor();

        // gradAlpha1 = fvc::grad(alpha1): the last correctInterface of the
        // alpha step computed it for the final alpha1 (the same Gauss
        // gradient), and nothing changed alpha1 since
        gradAlpha1_ = interfaceGradAlpha_;
        updateProperties();
        updateHeatSource(session_.writingThisStep());
        mark("beam: properties, heat source");
    }

    //- Solid mode: entered here, before this step's deltaT is set
    void preSolve() override
    {
        incompressibleVoFSolver::preSolve();
        if (!solidModeOn_ || fullSteps_ == 0)
        {
            return;
        }
        const scalar t = runTime_.value();
        if (solid_)
        {
            // The coming step's end (adjustDeltaT grows deltaT by at most
            // 1.2, up to solidModeMaxDeltaT): leave before a pulse or a
            // second pass heats metal that cannot flow
            const scalar tNext =
                t + min(1.2*runTime_.deltaTValue(), solidMaxDeltaT_);
            if (beamPower(tNext) > solidEntryQ_)
            {
                leaveSolidMode(tNext);
            }
            return;
        }
        if (t >= solidStart_ && !leftSolid_)
        {
            enterSolidMode(metalPeakT());
        }
        else if
        (
            runTime_.timeIndex() % solidCheckInterval_ == 0
         && beamPower(t) <= 0
        )
        {
            const scalar peakT = metalPeakT();
            if (peakT < surfaceTs_ - solidMargin_)
            {
                enterSolidMode(peakT);
            }
        }
    }

    scalar maxDeltaT() const override
    {
        return solid_ ? solidMaxDeltaT_ : incompressibleVoFSolver::maxDeltaT();
    }

    void momentumPredictor() override
    {
        if (!solid_)
        {
            incompressibleVoFSolver::momentumPredictor();
        }
    }

    void thermophysicalPredictor() override;

    void pressureCorrector() override
    {
        if (solid_)
        {
            if (session_.writingThisStep())
            {
                fvc(gpufv::Fvc::div, "Num_divU", "phi");
            }
            return;
        }
        incompressibleVoFSolver::pressureCorrector();
        ++fullSteps_;

        // Write time only (writeDiagnostics): Num_divU = fvc::div(phi)
        if (session_.writingThisStep())
        {
            fvc(gpufv::Fvc::div, "Num_divU", "phi");
        }
    }

    //- correctMetalBDensity reads correctMixture's intermediates
    bool mixtureIntermediates() const override
    {
        return metalB_;
    }

    void updateDeferredFields() override
    {
        incompressibleVoFSolver::updateDeferredFields();
        // epsilon1, its old time and deltaT are the step's until the next
        // step starts
        if (ddte1Stale_)
        {
            updateDdte1();
        }
    }

    void prepareWrite() override
    {
        // A write between steps: the diagnostics from the current state.
        // BeamProfile and Num_divU equal what a write step computes (same
        // time, alpha and phi); nneps1 uses the current epsilon1, the one
        // written with it (a write step uses the epsilon1 from before its
        // temperature corrector)
        updateNneps1();
        updateHeatSource(true);
        fvc(gpufv::Fvc::div, "Num_divU", "phi");
    }
};


void beamWeldFoamSolver::thermophysicalPredictor()
{
    using gpufv::Fvc;
    using gpufv::Fvm;
    using gpufv::FieldOp;
    using constant::mathematical::pi;

    // GPUFV_SPEEDUP bit 32: in solid mode rhoPhi, phi and grad(U) are 0,
    // so rhophicp, div(rhophicp) and the viscous dissipation keep the zeros
    // of the first solid-mode step: not recomputed (at writes they are).
    // The convection matrix of zero flux is still built: it makes TEqn
    // asymmetric, and the solver's path stays the same.
    const bool lean = leanSolidStep();

    // rhoCp (a temporary: its old time is itself), rhophicp
    op(FieldOp::multiply, "rhoCp", "rho", "cp");
    if (!lean)
    {
        fvc(Fvc::interpolate, "interpolate(cp)", "cp");
        op(FieldOp::multiply, "rhophicp", "interpolate(cp)", "rhoPhi");

        // mu = ((la*rho1)*nu1) + (((1 - la)*rho2)*nu2): the same operations
        // in the same order as nu.num of correctMixture, from the same
        // alpha1 (the alpha step is over), so nu.num is mu bit for bit
        const char* mu = "nu.num";

        // Viscous dissipation from U^n and phi^n. grad(U) is the momentum
        // predictor's: U is not solved before the pressure corrector
        fvc(Fvc::div, "div(phi)", "phi");
        engine_.beamViscousDissipation("ViscousDissipation", mu, "grad(U)", "div(phi)");
    }

    // TEqnConst
    TEqnConst_ = fvm(Fvm::ddt, "Temperature", "rhoCp");
    {
        const int m = fvm
        (
            Fvm::div, "Temperature", nullptr, "rhophicp",
            "div((interpolate(cp)*rhoPhi),Temperature)"
        );
        engine_.matrixAdd(TEqnConst_, m);
        engine_.destroyMatrix(m);
    }
    if (!lean)
    {
        fvc(Fvc::div, "div(rhophicp)", "rhophicp");
    }
    {
        const int m = fvm(Fvm::Sp, "Temperature", "div(rhophicp)");
        engine_.matrixSubtract(TEqnConst_, m);
        engine_.destroyMatrix(m);
    }
    {
        const int m = fvm(Fvm::laplacian, "Temperature", "kappa");
        engine_.matrixSubtract(TEqnConst_, m);
        engine_.destroyMatrix(m);
    }
    engine_.matrixAddSource(TEqnConst_, "ViscousDissipation", -1);
    engine_.matrixAddSource(TEqnConst_, "sourceTerm", -1);
    mark("thermal: viscous dissipation, TEqnConst");

    gpufv::BeamThermoCall tc;
    tc.T = "Temperature";
    tc.epsilon = "epsilon1";
    tc.TSolidus = "TSolidus";
    tc.TLiquidus = "TLiquidus";
    tc.LatentHeat = "LatentHeat";
    tc.rho = "rho";
    tc.magGradAlpha = "magGradAlpha";
    tc.Qv = "Qv";
    tc.deltaT = runTime_.deltaTValue();
    tc.TvapLow = Tvap_ - (TSmooth_/2.0);
    tc.TSmooth = TSmooth_;
    tc.Tvap = Tvap_;
    tc.R = R_;
    tc.LM = LHV_*Mm_;
    tc.A = ((0.82*LHV_)*Mm_)*p0_;
    tc.K = ((2.0*pi)*Mm_)*R_;
    tc.small = small;
    tc.latentLinearisation = latentLin_;
    tc.evaporationLinearisation = evapLin_;
    // Metal B's evaporation (thermophysicalPredictor.C:142-171)
    tc.metalBVapour = metalBVapour_;
    tc.moleFraction = "metalBMoleFraction";
    tc.TvapLowB = TvapB_ - (TSmooth_/2.0);
    tc.TvapB = TvapB_;
    tc.LMB = LHVB_*MmB_;
    tc.AB = ((0.82*LHVB_)*MmB_)*p0_;
    tc.KB = ((2.0*pi)*MmB_)*R_;

    gpufv::BeamEpsilonCall ec;
    ec.epsilon = "epsilon1";
    ec.T = "Temperature";
    ec.Tcorr = tc.Tcorr;
    ec.phaseChange = tc.phaseChange;
    ec.TSolidus = "TSolidus";
    ec.TLiquidus = "TLiquidus";
    ec.relax = epsilonRel_;
    ec.small = small;
    ec.delta = "gpuFV:depsilon1";

    const scalar relax = equationRelaxationFactor("Temperature");

    // The iteration's matrix: a copy of TEqnConst made once, whose diagonal,
    // source and boundary coefficients beamTemperatureMatrix sets in each
    // iteration (the source terms, relax and the solve leave the
    // off-diagonal coefficients as TEqnConst's)
    const int TEqn = engine_.copyMatrix(TEqnConst_);
    gpufv::BeamTemperatureMatrixCall tm;
    tm.target = TEqn;
    tm.base = TEqnConst_;
    tm.sink = tc.sink;
    tm.TRHS = "TRHS";
    tm.lc = tc.lc;
    tm.lcTcorr = tc.lcTcorr;
    if (evapLin_)
    {
        tm.ec = tc.ec;
        tm.ecT = tc.ecT;
    }
    // TEqn.relax(): in the same call (the engine fuses it, see
    // GPUFV_THERMAL_FUSED)
    tm.relax = relax > 0 ? relax : 0;

    gpufv::BeamLatentRhsCall lr;
    lr.result = "TRHS";
    lr.epsilon = "epsilon1";
    lr.rho = "rho";
    lr.flux = "rhoPhi";
    lr.LatentHeat = "LatentHeat";
    lr.divergence = "div(rhoPhi,epsilon1)";

    label iter = 0;
    scalar residual = 1;
    do
    {
        iter++;

        // TRHS = LatentHeat*(ddt(rho, epsilon1) + div(rhoPhi, epsilon1)):
        // one pass where the engine can (Gauss linear), else the separate
        // operations
        if (!engine_.beamLatentRhs(lr))
        {
            {
                gpufv::FvcCall c;
                c.op = Fvc::ddt;
                c.result = "ddt(rho,epsilon1)";
                c.field = "epsilon1";
                c.coeff = "rho";
                engine_.fvc(c);
            }
            fvc(Fvc::divFlux, "div(rhoPhi,epsilon1)", "epsilon1", "rhoPhi");
            op(FieldOp::add, "TRHS.sum", "ddt(rho,epsilon1)", "div(rhoPhi,epsilon1)");
            op(FieldOp::multiply, "TRHS", "LatentHeat", "TRHS.sum");
        }

        engine_.beamThermoSources(tc);
        mark("thermal eps-loop: TRHS, sources");

        // TEqn = TEqnConst == (source - Qv*magGradAlpha - TRHS) (H57):
        // TEqnConst + Su(sink) + Su(TRHS) + (Sp(lc) == lcTcorr)
        // [+ (Sp(ec) == ecT)], then TEqn.relax(), in one pass. Only the
        // first iteration's off-diagonals are new.
        tm.sameOffDiag = iter > 1;
        engine_.beamTemperatureMatrix(tm);
        mark("thermal eps-loop: TEqn terms, relax");

        const gpufv::SolveResult r = engine_.solve(TEqn, "TemperatureFinal");
        mark("thermal eps-loop: T solve");
        printSolverPerformance(Info, r);

        residual = engine_.beamEpsilonUpdate(ec);
        mark("thermal eps-loop: epsilon update");
    }
    while ((iter < minTCorr_ || residual > epsilonTol_) && iter <= maxTCorr_);

    engine_.destroyMatrix(TEqn);
    engine_.destroyMatrix(TEqnConst_);
    TEqnConst_ = -1;

    // Mean residual: sum(|epsilon1 - prevIter|*V)/sum(V) of the last
    // iteration (the GPU sums in a tree, not in cell order)
    const scalar meanResidual =
        engine_.volumeFractionStats(id("gpuFV:depsilon1")).weightedAverage;

    Info<< "Correcting epsilon1: " << iter << " iterations"
        << ", mean residual = " << meanResidual
        << ", max residual = " << residual << endl;
    recordStep
    (
        "epsilon1",
        {
            {"iterations", iter},
            {"mean_residual", meanResidual},
            {"max_residual", residual}
        }
    );

    updateRunningMaxima();

    // ddte1 = fvc::ddt(epsilon1) (diagnostic, every step; nothing reads it:
    // with GPUFV_SPEEDUP bit 16 when written or read, updateDeferredFields)
    if (fusedProperties_)
    {
        ddte1Stale_ = true;
    }
    else
    {
        updateDdte1();
    }

    fvc(Fvc::grad, "gradT", "Temperature");
    mark("thermal: mean residual, maxima, ddte1, gradT");

    // The first solid-mode step computed the zeros the next ones keep
    if (solid_)
    {
        solidLeanReady_ = true;
    }
}


#include "beamWeldFoamMetalB.H"
