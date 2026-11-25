/*---------------------------------------------------------------------------*\
    gpuFV session layer

Description
    beamWeldFoam's optional second metal (metal B; the user's beamWeldFoam
    PR #4 at f6c23dc, metalB.C), on when constant/physicalProperties.metalB
    exists: the beamWeldFoamSolver member functions of metalB.C. Every
    expression follows docs/phase9-metalB-spec-partA.md (bulk) and
    -partB.md (surface) operation by operation; docs/phase9-metalB-spec.md
    records the decisions. Included at the end of beamWeldFoamModule.H.

\*---------------------------------------------------------------------------*/

void beamWeldFoamSolver::readMetalB(const IOdictionary& pp)
{
    typeIOobject<IOdictionary> dictIO
    (
        "physicalProperties.metalB",
        runTime_.constant(),
        mesh_,
        IOobject::MUST_READ,
        IOobject::NO_WRITE,
        false
    );
    if (!dictIO.headerOk())
    {
        return;
    }
    const IOdictionary dict(dictIO);
    metalB_ = true;

    Info<< "Reading the properties of the second metal from "
        << dict.relativeObjectPath() << endl;

    // cp, cpsolid (default cp), kappa, kappasolid (default kappa),
    // Tsolidus, Tliquidus, LatentHeat, beta: the keys of a phase
    thB_ = readThermal(mesh_, "metalB");
    rhoB_ = dict.lookup<scalar>("rho");
    nuB_ = dict.lookup<scalar>("nu");

    // Vapourisation properties, defaulting to those of metal A
    TvapB_ = dict.lookupOrDefault<scalar>("Tvap", Tvap_);
    MmB_ = dict.lookupOrDefault<scalar>("Mm", Mm_);
    LHVB_ = dict.lookupOrDefault<scalar>("LatentHeatVap", LHV_);
    metalBVapour_ = TvapB_ != Tvap_ || MmB_ != Mm_ || LHVB_ != LHV_;

    // Surface tension, only if metal A's is constant
    if (dict.found("sigma"))
    {
        if (pp.isDict("sigma"))
        {
            FatalIOErrorInFunction(dict)
                << "The surface tension of metal B can only be specified "
                << "if that of metal A (sigma in "
                << pp.relativeObjectPath() << ") is constant"
                << exit(FatalIOError);
        }
        sigmaA_ = pp.lookup<scalar>("sigma");
        sigmaB_ = dict.lookup<scalar>("sigma");
        metalBSigma_ = sigmaB_ != sigmaA_;
    }

    dsigmadTB_ = dict.lookupOrDefault<scalar>("dsigmadT", dsigmadT_);
    metalBdSigmadT_ = dsigmadTB_ != dsigmadT_;

    // The temperature-dependent dsigmadT (gpuFV 2026-11-23): the model
    // defaults to metal A's, each sahooCoeffs entry to metal A's
    {
        const word model =
            dict.lookupOrDefault<word>
            (
                "dsigmadTModel", sahooA_ ? word("sahoo") : word("constant")
            );
        if (model == "sahoo")
        {
            const dictionary none;
            sahooInB_ =
                readSahoo
                (
                    dict.isDict("sahooCoeffs") ? dict.subDict("sahooCoeffs") : none,
                    sahooA_ ? &sahooInA_ : nullptr,
                    thB_.Tsolidus
                );
            const bool sameAsA =
                sahooA_
             && sahooInB_.A == sahooInA_.A && sahooInB_.GammaS == sahooInA_.GammaS
             && sahooInB_.k1 == sahooInA_.k1 && sahooInB_.dH == sahooInA_.dH
             && sahooInB_.activity == sahooInA_.activity
             && sahooInB_.Tmin == sahooInA_.Tmin;
            // The same coefficient as metal A's needs no blend of it (the
            // momentum call uses metal B's model only when it blends, e.g.
            // for a different sigma: then sB = sA exactly)
            sahooB_ = true;
            metalBdSigmadT_ = !sameAsA;
            if (dict.found("dsigmadT"))
            {
                Info<< "gpuFV: metal B's dsigmadT " << dsigmadTB_
                    << " is not used (dsigmadTModel sahoo"
                    << (dict.found("dsigmadTModel") ? "" : ", from metal A")
                    << "); set dsigmadTModel constant in "
                    << dict.relativeObjectPath() << " to use it" << endl;
            }
            reportSahoo(sameAsA ? "metal B, the same as metal A" : "metal B", sahooInB_);
        }
        else if (model == "constant")
        {
            // Metal A by Sahoo, metal B constant: always a blend
            metalBdSigmadT_ = metalBdSigmadT_ || sahooA_;
        }
        else
        {
            FatalIOErrorInFunction(dict)
                << "dsigmadTModel " << model << ": constant or sahoo"
                << exit(FatalIOError);
        }
    }

    Info<< "    Metal B vapourisation properties "
        << (metalBVapour_ ? "differ from" : "are the same as")
        << " those of metal A" << nl
        << "    Metal B surface tension "
        << (metalBSigma_ ? "differs from" : "is the same as")
        << " that of metal A" << nl
        << "    Metal B surface tension temperature coefficient "
        << (metalBdSigmadT_ ? "differs from" : "is the same as")
        << " that of metal A" << endl;

    // The mole fraction (Raoult's law) is in [0, 1] only for positive
    // densities and molar masses, which the GPU's cold-cell skips assume
    if (!(rhoB_ > 0 && phase1_.rho > 0 && MmB_ > 0 && Mm_ > 0))
    {
        FatalIOErrorInFunction(dict)
            << "gpuFV: metal B needs positive densities and molar masses"
            << exit(FatalIOError);
    }

    if (engine_.findField("alpha.metalB") < 0)
    {
        FatalErrorInFunction
            << "constant/physicalProperties.metalB is present, but "
            << "alpha.metalB is not in the start time " << runTime_.name()
            << exit(FatalError);
    }

    // metalBFraction is written (AUTO_WRITE), never read back
    if (engine_.findField("metalBFraction") < 0)
    {
        session_.addOutputField
        (
            new volScalarField
            (
                IOobject
                (
                    "metalBFraction", runTime_.name(), mesh_,
                    IOobject::NO_READ, IOobject::AUTO_WRITE
                ),
                mesh_,
                dimensionedScalar(dimless, 0)
            )
        );
    }

    // GPUFV_METALB_WRITE=1: also write the intermediate fields the CPU
    // reference writes with its writeObjects function object
    // (tools/metalB_reference), for stage comparisons. No number changes.
    // A field already in the start time is used (and written) as it is.
    if (std::getenv("GPUFV_METALB_WRITE"))
    {
        auto scalarOut = [&]
        (
            const char* name,
            const dimensionSet& dims,
            const word& patchType
        )
        {
            if (engine_.findField(name) < 0)
            {
                session_.addOutputField
                (
                    new volScalarField
                    (
                        IOobject
                        (
                            name, runTime_.name(), mesh_,
                            IOobject::NO_READ, IOobject::AUTO_WRITE
                        ),
                        mesh_,
                        dimensionedScalar(dims, 0),
                        patchType
                    )
                );
            }
        };
        if (metalBSurface())
        {
            scalarOut("metalBSurfaceFraction", dimless, "zeroGradient");
        }
        if (metalBVapour_)
        {
            scalarOut("metalBMoleFraction", dimless, "calculated");
        }
        scalarOut("nu", dimKinematicViscosity, "calculated");
        if (metalBSigma_ && engine_.findField("gradMetalBSurfaceFraction") < 0)
        {
            session_.addOutputField
            (
                new volVectorField
                (
                    IOobject
                    (
                        "gradMetalBSurfaceFraction", runTime_.name(), mesh_,
                        IOobject::NO_READ, IOobject::AUTO_WRITE
                    ),
                    mesh_,
                    dimensionedVector(dimless/dimLength, Zero)
                )
            );
        }
        Info<< "    GPUFV_METALB_WRITE: writing the intermediate metal-B fields"
            << endl;
    }

    // transportMetalB's upwind interpolation with the flux alphaPhi1 (the
    // engine weighs by its sign given the flux)
    extraSchemes_.push_back
    (
        gpufv::SchemeEntry
        {"interpolationSchemes", "gpuFV:metalBUpwind", "upwind", false}
    );
}


void beamWeldFoamSolver::initializeMetalB()
{
    using gpufv::FieldOp;

    aB_ = id("alpha.metalB");
    {
        const volScalarField& aB =
            mesh_.lookupObject<volScalarField>("alpha.metalB");
        const volScalarField aB0("alpha.metalB_0", aB);
        aB0_ = engine_.addField(fieldUpload(aB0).view());
    }

    // The surface fraction, zero-gradient patches (metalB.C:150-159): an
    // output field (GPUFV_METALB_WRITE) or one of the start time, else an
    // engine-only field
    cS_ = engine_.findField("metalBSurfaceFraction");
    if (metalBSurface() && cS_ < 0)
    {
        const volScalarField cS
        (
            IOobject
            (
                "metalBSurfaceFraction", runTime_.name(), mesh_,
                IOobject::NO_READ, IOobject::NO_WRITE, false
            ),
            mesh_,
            dimensionedScalar(dimless, 0),
            "zeroGradient"
        );
        cS_ = engine_.addField(fieldUpload(cS).view());
    }

    // Uniform fields of constants (scale of gpuFV:one is exact)
    op(FieldOp::scale, "mB:rho1", "gpuFV:one", nullptr, nullptr, phase1_.rho);
    op(FieldOp::scale, "mB:MmA", "gpuFV:one", nullptr, nullptr, Mm_);
    op(FieldOp::scale, "mB:MmB", "gpuFV:one", nullptr, nullptr, MmB_);
    op(FieldOp::scale, "mB:c1", "gpuFV:one", nullptr, nullptr, phase1_.rho*phase1_.nu);

    // readMetalB's end: the fractions, then rho and nu (rhoPhi is
    // recomputed in the first step before any use)
    correctMetalBFraction();
    correctMetalBDensity(false);
}


void beamWeldFoamSolver::metalProperty
(
    const char* r,
    const scalar a,
    const scalar b
)
{
    // a + (metalBFraction*(b - a)), (b - a) once (metalB.C:359)
    using gpufv::FieldOp;
    const std::string n(r);
    op(FieldOp::scale, (n + ".fd").c_str(), "metalBFraction", nullptr, nullptr, b - a);
    op(FieldOp::scale, (n + ".a").c_str(), "gpuFV:one", nullptr, nullptr, a);
    op(FieldOp::add, r, (n + ".a").c_str(), (n + ".fd").c_str());
}


void beamWeldFoamSolver::metalProperty
(
    fieldProgram& p,
    const std::string& r,
    const scalar a,
    const scalar b
)
{
    using gpufv::FieldOp;
    const char* fd = p.name(r + ".fd");
    const char* ca = p.name(r + ".a");
    p.op(FieldOp::scale, fd, "metalBFraction", nullptr, nullptr, b - a)
     .op(FieldOp::scale, ca, "gpuFV:one", nullptr, nullptr, a)
     .op(FieldOp::add, p.name(r), ca, fd);
}


void beamWeldFoamSolver::transportMetalB()
{
    using gpufv::FieldOp;
    using gpufv::Fvc;
    const std::string a10 = alpha1Name_ + "_0";

    // fractionOld = min(max(alphaB_0/max(alpha1_0, small), 0), 1)
    // (GPUFV_SPEEDUP bit 16: each chain of operations below in one pass)
    if (fusedProperties_)
    {
        fieldProgram()
            .op(FieldOp::maxUniform, "mB:max(alpha1_0,small)", a10.c_str(),
                nullptr, nullptr, small)
            .op(FieldOp::divide, "mB:fractionOld.q", "alpha.metalB_0",
                "mB:max(alpha1_0,small)")
            .op(FieldOp::clamp01, "mB:fractionOld", "mB:fractionOld.q").store()
            .run(engine_);
    }
    else
    {
        op(FieldOp::maxUniform, "mB:max(alpha1_0,small)", a10.c_str(), nullptr,
            nullptr, small);
        op(FieldOp::divide, "mB:fractionOld.q", "alpha.metalB_0",
            "mB:max(alpha1_0,small)");
        op(FieldOp::clamp01, "mB:fractionOld", "mB:fractionOld.q");
    }

    // alphaPhi.metalB = alphaPhi1*upwind(alphaPhi1).interpolate(fractionOld)
    fvc(Fvc::interpolate, "mB:fractionOld.f", "mB:fractionOld", "alphaPhi1",
        "gpuFV:metalBUpwind");
    op(FieldOp::multiply, "alphaPhi.metalB", "alphaPhi1", "mB:fractionOld.f");

    // alphaB = alphaB_0 - deltaT*div(alphaPhi.metalB) (the step's deltaT),
    // alphaB = min(max(alphaB, 0), alpha1), then its boundary conditions
    fvc(Fvc::div, "mB:div(alphaPhi.metalB)", "alphaPhi.metalB");
    if (fusedProperties_)
    {
        fieldProgram()
            .op(FieldOp::scale, "mB:deltaT*div", "mB:div(alphaPhi.metalB)",
                nullptr, nullptr, runTime_.deltaTValue())
            .op(FieldOp::subtract, "mB:alphaB*", "alpha.metalB_0", "mB:deltaT*div")
            .op(FieldOp::maxZero, "mB:max(alphaB*,0)", "mB:alphaB*")
            .op(FieldOp::minimum, "mB:alphaB.new", "mB:max(alphaB*,0)",
                alpha1Name_.c_str()).store("alpha.metalB")
            .run(engine_);
    }
    else
    {
        op(FieldOp::scale, "mB:deltaT*div", "mB:div(alphaPhi.metalB)", nullptr,
            nullptr, runTime_.deltaTValue());
        op(FieldOp::subtract, "mB:alphaB*", "alpha.metalB_0", "mB:deltaT*div");
        op(FieldOp::maxZero, "mB:max(alphaB*,0)", "mB:alphaB*");
        op(FieldOp::minimum, "mB:alphaB.new", "mB:max(alphaB*,0)",
            alpha1Name_.c_str());
        assign(aB_, "mB:alphaB.new");
    }
    engine_.evaluateBoundaries(aB_);

    correctMetalBFraction();
}


void beamWeldFoamSolver::correctMetalBFraction()
{
    using gpufv::FieldOp;
    using gpufv::Fvc;
    const char* a1 = alpha1Name_.c_str();

    // metalBFraction = min(max(alphaB/max(alpha1, small), 0), 1), internal
    // and boundary values (calculated patches). GPUFV_SPEEDUP bit 16: each
    // chain of operations in one pass
    if (fusedProperties_)
    {
        fieldProgram()
            .op(FieldOp::maxUniform, "mB:max(alpha1,small)", a1, nullptr,
                nullptr, small)
            .op(FieldOp::divide, "mB:metalBFraction.q", "alpha.metalB",
                "mB:max(alpha1,small)")
            .op(FieldOp::clamp01, "metalBFraction", "mB:metalBFraction.q")
            .store()
            .run(engine_);
    }
    else
    {
        op(FieldOp::maxUniform, "mB:max(alpha1,small)", a1, nullptr, nullptr,
            small);
        op(FieldOp::divide, "mB:metalBFraction.q", "alpha.metalB",
            "mB:max(alpha1,small)");
        op(FieldOp::clamp01, "metalBFraction", "mB:metalBFraction.q");
    }

    if (!metalBSurface())
    {
        return;
    }

    // cS = min(max(average(average(alphaB))/max(average(average(alpha1)),
    // small), 0), 1) on the internal values, then zero gradient. Rounded
    // averages (docs/phase9-metalB-spec.md, HB2)
    fvc(Fvc::averageVolRounded, "mB:av(alphaB)", "alpha.metalB");
    fvc(Fvc::averageVolRounded, "mB:av(av(alphaB))", "mB:av(alphaB)");
    fvc(Fvc::averageVolRounded, "mB:av(alpha1)", a1);
    fvc(Fvc::averageVolRounded, "mB:av(av(alpha1))", "mB:av(alpha1)");
    if (fusedProperties_)
    {
        fieldProgram()
            .op(FieldOp::maxUniform, "mB:max(av2alpha1,small)",
                "mB:av(av(alpha1))", nullptr, nullptr, small)
            .op(FieldOp::divide, "mB:cS.q", "mB:av(av(alphaB))",
                "mB:max(av2alpha1,small)")
            .op(FieldOp::clamp01, "mB:cS.new", "mB:cS.q")
            .store("metalBSurfaceFraction")
            .run(engine_);
    }
    else
    {
        op(FieldOp::maxUniform, "mB:max(av2alpha1,small)", "mB:av(av(alpha1))",
            nullptr, nullptr, small);
        op(FieldOp::divide, "mB:cS.q", "mB:av(av(alphaB))",
            "mB:max(av2alpha1,small)");
        op(FieldOp::clamp01, "mB:cS.new", "mB:cS.q");
        assign(cS_, "mB:cS.new");
    }
    engine_.evaluateBoundaries(cS_);

    if (metalBSigma_)
    {
        fvc(Fvc::grad, "gradMetalBSurfaceFraction", "metalBSurfaceFraction");
    }

    if (metalBVapour_)
    {
        // xB = molesB/((((1 - cS)*rho1)/MmA) + molesB), molesB = (cS*rhoB)/MmB
        fieldProgram p;
        auto step = [&]
        (
            const FieldOp o, const char* r, const char* a,
            const char* b = nullptr, const scalar s = 1
        )
        {
            if (fusedProperties_)
            {
                p.op(o, r, a, b, nullptr, s);
            }
            else
            {
                op(o, r, a, b, nullptr, s);
            }
        };
        step(FieldOp::scale, "mB:cS*rhoB", "metalBSurfaceFraction", nullptr, rhoB_);
        step(FieldOp::divide, "mB:molesB", "mB:cS*rhoB", "mB:MmB");
        step(FieldOp::oneMinus, "mB:1-cS", "metalBSurfaceFraction");
        step(FieldOp::scale, "mB:(1-cS)*rho1", "mB:1-cS", nullptr, phase1_.rho);
        step(FieldOp::divide, "mB:molesA", "mB:(1-cS)*rho1", "mB:MmA");
        step(FieldOp::add, "mB:moles", "mB:molesA", "mB:molesB");
        step(FieldOp::divide, "metalBMoleFraction", "mB:molesB", "mB:moles");
        if (fusedProperties_)
        {
            p.store().run(engine_);
        }
    }
}


void beamWeldFoamSolver::correctMetalBDensity(const bool flux)
{
    using gpufv::FieldOp;
    const scalar dRho = rhoB_ - phase1_.rho;
    const scalar c1 = phase1_.rho*phase1_.nu;

    // GPUFV_SPEEDUP bit 16: the operations below in one pass for rho and
    // nu, one for rhoPhi
    if (fusedProperties_)
    {
        fieldProgram p;
        p.op(FieldOp::scale, "mB:alphaB*dRho", "alpha.metalB", nullptr, nullptr, dRho)
         .op(FieldOp::add, "mB:rho.new", "rho", "mB:alphaB*dRho").store("rho");
        metalProperty(p, "mB:rhoMetal", phase1_.rho, rhoB_);
        p.op(FieldOp::scale, "mB:f*c2", "metalBFraction", nullptr, nullptr,
             rhoB_*nuB_ - c1)
         .op(FieldOp::add, "mB:metalNu.num", "mB:c1", "mB:f*c2")
         .op(FieldOp::divide, "mB:metalNu", "mB:metalNu.num", "mB:rhoMetal")
         .op(FieldOp::multiply, "mB:la*rhoMetal", "limitedAlpha1", "mB:rhoMetal")
         .op(FieldOp::multiply, "mB:la*rhoMetal*nuMetal", "mB:la*rhoMetal",
             "mB:metalNu")
         .op(FieldOp::add, "nu.num", "mB:la*rhoMetal*nuMetal", "(1-la)*rho2*nu2")
         .store()
         .op(FieldOp::add, "nu.den", "mB:la*rhoMetal", "(1-la)*rho2").store()
         .op(FieldOp::divide, "nu", "nu.num", "nu.den").store()
         .run(engine_);
        if (flux)
        {
            fieldProgram()
                .op(FieldOp::scale, "mB:alphaPhiB*dRho", "alphaPhi.metalB",
                    nullptr, nullptr, dRho)
                .op(FieldOp::add, "mB:rhoPhi.new", "rhoPhi", "mB:alphaPhiB*dRho")
                .store("rhoPhi")
                .run(engine_);
        }
        return;
    }

    // rho = ((alpha1*rho1) + (alpha2*rho2)) + (alphaB*(rhoB - rho1)): the
    // first sum is correctMixture's rho (same alpha1, alpha2)
    op(FieldOp::scale, "mB:alphaB*dRho", "alpha.metalB", nullptr, nullptr, dRho);
    op(FieldOp::add, "mB:rho.new", "rho", "mB:alphaB*dRho");
    assign(rho_, "mB:rho.new");

    // rhoPhi likewise with alphaPhi.metalB
    if (flux)
    {
        op(FieldOp::scale, "mB:alphaPhiB*dRho", "alphaPhi.metalB", nullptr,
            nullptr, dRho);
        op(FieldOp::add, "mB:rhoPhi.new", "rhoPhi", "mB:alphaPhiB*dRho");
        assign(id("rhoPhi"), "mB:rhoPhi.new");
    }

    // nu = ((la*rhoM)*nuM + ((1 - la)*rho2)*nu2)/((la*rhoM) + (1 - la)*rho2)
    // with the local metal's density rhoM = metalProperty(rho1, rhoB) and
    // viscosity nuM = ((rho1*nu1) + f*((rhoB*nuB) - (rho1*nu1)))/rhoM
    // (metalNu). "nu.num" is also the energy equation's mu (T6).
    metalProperty("mB:rhoMetal", phase1_.rho, rhoB_);
    op(FieldOp::scale, "mB:f*c2", "metalBFraction", nullptr, nullptr,
        rhoB_*nuB_ - c1);
    op(FieldOp::add, "mB:metalNu.num", "mB:c1", "mB:f*c2");
    op(FieldOp::divide, "mB:metalNu", "mB:metalNu.num", "mB:rhoMetal");
    op(FieldOp::multiply, "mB:la*rhoMetal", "limitedAlpha1", "mB:rhoMetal");
    op(FieldOp::multiply, "mB:la*rhoMetal*nuMetal", "mB:la*rhoMetal",
        "mB:metalNu");
    op(FieldOp::add, "nu.num", "mB:la*rhoMetal*nuMetal", "(1-la)*rho2*nu2");
    op(FieldOp::add, "nu.den", "mB:la*rhoMetal", "(1-la)*rho2");
    op(FieldOp::divide, "nu", "nu.num", "nu.den");
}


// ************************************************************************* //
