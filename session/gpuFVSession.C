#include "gpuFVSession.H"

#include "IOobjectList.H"
#include "linear.H"
#include "fixedFluxPressureFvPatchScalarField.H"
#include "totalPressureFvPatchScalarField.H"
#include "OSspecific.H"

#include "DynamicList.H"
#include "ListOps.H"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#include <dlfcn.h>
#include <unistd.h>

#include "fieldAdapter.H"
#include "meshAdapter.H"
#include "solverLog.H"
#include "gpufv/Error.hpp"

extern char** environ;

#ifndef GPUFV_GIT_SHA
#define GPUFV_GIT_SHA "unknown"
#endif

using json = nlohmann::json;

namespace Foam
{
namespace gpuFV
{

const char* stateName(const gpufv_state s)
{
    switch (s)
    {
        case GPUFV_STATE_CREATED: return "created";
        case GPUFV_STATE_LOADED: return "loaded";
        case GPUFV_STATE_READY: return "ready";
        case GPUFV_STATE_RUNNING: return "running";
        case GPUFV_STATE_PAUSED: return "paused";
        case GPUFV_STATE_FINISHED: return "finished";
        case GPUFV_STATE_FAILED: return "failed";
    }
    return "unknown";
}


namespace
{

bool parseBool(const std::string& key, const std::string& value)
{
    if (value == "yes" || value == "true" || value == "on" || value == "1")
    {
        return true;
    }
    if (value == "no" || value == "false" || value == "off" || value == "0")
    {
        return false;
    }
    throw gpufv::Error
    (
        gpufv::ErrorCode::invalidArgument,
        "option " + key + ": expected yes/no, got '" + value + "'"
    );
}

const char* kindName(const gpufv::FieldKind k)
{
    switch (k)
    {
        case gpufv::FieldKind::volScalar: return "volScalarField";
        case gpufv::FieldKind::volVector: return "volVectorField";
        case gpufv::FieldKind::surfaceScalar: return "surfaceScalarField";
        case gpufv::FieldKind::volTensor: return "volTensorField";
        case gpufv::FieldKind::surfaceVector: return "surfaceVectorField";
    }
    return "unknown";
}

//- Bitwise comparison of two value arrays
json compareBitwise(const std::vector<double>& a, const std::vector<double>& b)
{
    json r;
    r["values"] = a.size();
    if (a.size() != b.size())
    {
        r["mismatches"] = -1;
        r["error"] = "size mismatch";
        return r;
    }

    std::size_t mismatches = 0;
    double maxAbs = 0;
    double maxRel = 0;
    for (std::size_t i = 0; i < a.size(); i++)
    {
        if (std::memcmp(&a[i], &b[i], sizeof(double)) != 0)
        {
            mismatches++;
            const double d = std::abs(a[i] - b[i]);
            maxAbs = std::max(maxAbs, d);
            maxRel = std::max(maxRel, d/std::max(std::abs(b[i]), 1e-300));
        }
    }
    r["mismatches"] = mismatches;
    r["max_abs_diff"] = maxAbs;
    r["max_rel_diff"] = maxRel;
    return r;
}

std::string hostName()
{
    char buf[256] = {};
    if (gethostname(buf, sizeof(buf) - 1) != 0)
    {
        return "";
    }
    return buf;
}

//- The process running the session (run.json "process", case_loaded):
//  frontends find and identify the run without scanning /proc
json processJson()
{
    json cmd = json::array();
    std::ifstream in("/proc/self/cmdline", std::ios::binary);
    for (std::string arg; std::getline(in, arg, '\0');)
    {
        cmd.push_back(arg);
    }
    char cwd[4096] = {};
    const char* user = std::getenv("USER");
    return
    {
        {"pid", long(getpid())},
        {"host", hostName()},
        {"user", user ? user : ""},
        {"cwd", getcwd(cwd, sizeof(cwd) - 1) ? cwd : ""},
        {"command_line", cmd}
    };
}

//- The shared object (or executable) holding an address
std::string objectPath(const void* address)
{
    Dl_info info;
    if (dladdr(address, &info) && info.dli_fname)
    {
        std::error_code ec;
        const auto p = std::filesystem::canonical(info.dli_fname, ec);
        return ec ? std::string(info.dli_fname) : p.string();
    }
    return "";
}

//- The binaries of this run (run.json "binaries")
json binariesJson()
{
    std::error_code ec;
    const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    return
    {
        {"executable", ec ? std::string() : exe.string()},
        {"session_library", objectPath(reinterpret_cast<const void*>(&stateName))},
        {"core_library", objectPath(reinterpret_cast<const void*>(&gpufv::coreVersion))},
        {"git", GPUFV_GIT_SHA}
    };
}

//- Every GPUFV_* environment variable of the process, as set
json gpufvEnvJson()
{
    json env = json::object();
    for (char** e = environ; e && *e; e++)
    {
        const char* eq = std::strchr(*e, '=');
        if (eq && std::strncmp(*e, "GPUFV_", 6) == 0)
        {
            env[std::string(*e, std::size_t(eq - *e))] = std::string(eq + 1);
        }
    }
    return env;
}

} // namespace


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Session::Session()
{
    snapshot_.state = GPUFV_STATE_CREATED;
    snapshot_.eta_seconds = -1;
}


Session::~Session()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopRequested_ = true;
        stopWrite_ = false;
        pauseRequested_ = false;
    }
    cv_.notify_all();
    if (worker_.joinable())
    {
        worker_.join();
    }

    // Release GPU objects before the OpenFOAM objects they reference
    solver_.clear();
    engine_.reset();
}


// * * * * * * * * * * * * * * * State handling  * * * * * * * * * * * * * //

gpufv_state Session::state() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}


void Session::setState(const gpufv_state s)
{
    gpufv_state old;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        old = state_;
        state_ = s;
        snapshot_.state = s;
    }
    cv_.notify_all();

    if (old != s)
    {
        events_.emit("state", {{"from", stateName(old)}, {"to", stateName(s)}});
    }
}


void Session::requireState
(
    std::initializer_list<gpufv_state> allowed,
    const char* what
) const
{
    const gpufv_state s = state();
    for (const gpufv_state a : allowed)
    {
        if (s == a)
        {
            return;
        }
    }
    throw gpufv::Error
    (
        gpufv::ErrorCode::invalidState,
        std::string(what) + ": not allowed in state '" + stateName(s) + "'"
    );
}


// * * * * * * * * * * * * * * * * * Options  * * * * * * * * * * * * * * * //

void Session::setOption(const std::string& key, const std::string& value)
{
    requireState({GPUFV_STATE_CREATED}, "set_option");

    if (key == "device")
    {
        options_.device = std::stoi(value);
    }
    else if (key == "solver")
    {
        options_.solver = value;
    }
    else if (key == "max_steps")
    {
        options_.maxSteps = std::stoll(value);
    }
    else if (key == "write_at_end")
    {
        options_.writeAtEnd = parseBool(key, value);
    }
    else if (key == "events_file")
    {
        options_.eventsFile = parseBool(key, value);
    }
    else if (key == "command_file")
    {
        options_.commandFile = parseBool(key, value);
    }
    else if (key == "log")
    {
        options_.log = parseBool(key, value);
    }
    else if (key == "function_objects")
    {
        options_.functionObjects = parseBool(key, value);
    }
    else if (key == "status_interval")
    {
        options_.statusInterval = std::stod(value);
    }
    else if (key == "check")
    {
        std::stringstream ss(value);
        std::string item;
        while (std::getline(ss, item, ','))
        {
            if (item == "roundtrip")
            {
                options_.checkRoundTrip = true;
            }
            else if (item == "boundaries")
            {
                options_.checkBoundaries = true;
            }
            else if (item == "columns")
            {
                options_.checkColumns = true;
            }
            else if (!item.empty())
            {
                throw gpufv::Error
                (
                    gpufv::ErrorCode::invalidArgument,
                    "option check: unknown check '" + item + "'"
                );
            }
        }
    }
    else
    {
        throw gpufv::Error
        (
            gpufv::ErrorCode::invalidArgument,
            "unknown option '" + key + "'"
        );
    }
}


// * * * * * * * * * * * * * * * * Load case  * * * * * * * * * * * * * * * //

void Session::loadCase(const std::string& caseDir)
{
    requireState({GPUFV_STATE_CREATED}, "load_case");

    // OpenFOAM must report fatal errors as exceptions, never exit the
    // process of a frontend
    FatalError.throwExceptions();
    FatalIOError.throwExceptions();

    if (!options_.log)
    {
        messageStream::level = 0;
    }

    caseDir_ = caseDir;

    argStorage_ = {"gpuFVRun", "-case", caseDir};
    if (!options_.functionObjects)
    {
        argStorage_.push_back("-noFunctionObjects");
    }
    argPtrs_.clear();
    for (std::string& s : argStorage_)
    {
        argPtrs_.push_back(&s[0]);
    }
    argPtrs_.push_back(nullptr);
    argc_ = int(argStorage_.size());
    argv_ = argPtrs_.data();

    args_.reset(new argList(argc_, argv_));
    if (!args_->checkRootCase())
    {
        throw gpufv::Error
        (
            gpufv::ErrorCode::invalidArgument,
            "not an OpenFOAM case: " + caseDir
        );
    }

    Info<< "Create time\n" << endl;
    runTime_.reset(new Time(Time::controlDictName, *args_));

    Info<< "Create mesh for time = " << runTime_->name() << nl << endl;
    mesh_.reset
    (
        new fvMesh
        (
            IOobject
            (
                fvMesh::defaultRegion,
                runTime_->name(),
                *runTime_,
                IOobject::MUST_READ
            )
        )
    );

    solverName_ =
        options_.solver.empty()
      ? runTime_->controlDict().lookupOrDefault<word>("solver", word::null)
      : word(options_.solver);

    if (solverName_.empty())
    {
        throw gpufv::Error
        (
            gpufv::ErrorCode::invalidArgument,
            "no solver: set 'solver' in controlDict or the 'solver' option"
        );
    }

    deltaTFactor_ =
        runTime_->controlDict().lookupOrDefault<scalar>("deltaTFactor", 1.2);
    nOuterCorrectors_ =
        mesh_->solution().subOrEmptyDict("PIMPLE")
       .lookupOrDefault<label>("nOuterCorrectors", 1);

    readFields();

    if (options_.checkBoundaries)
    {
        prepareBoundaryCheckInputs();
    }

    // Run record, event file and command file
    manifest_.create(caseDir_);
    if (options_.eventsFile)
    {
        events_.openFile(manifest_.dir() + "/events.jsonl");
    }
    if (options_.commandFile)
    {
        commandChannel_.open(caseDir_ + "/gpuFV/commands.jsonl");
    }

    json& m = manifest_.doc();
    m["status"] = "loaded";
    m["case"] = caseJson();
    m["case"]["hash"] = caseHash(caseDir_, runTime_->name());
    m["engine"] =
    {
        {"version", gpufv::coreVersion()},
        {"build", gpufv::coreBuildFlavour()},
        {"api", std::to_string(GPUFV_API_VERSION_MAJOR) + "."
              + std::to_string(GPUFV_API_VERSION_MINOR)},
        {"git", GPUFV_GIT_SHA}
    };
    m["process"] = processJson();
    m["binaries"] = binariesJson();
    // Effective options: the session's, every GPUFV_* variable as set, and
    // (at initialize) the values the engine resolved from them
    m["options"] =
    {
        {"session",
            {
                {"device", options_.device},
                {"max_steps", options_.maxSteps},
                {"write_at_end", options_.writeAtEnd},
                {"events_file", options_.eventsFile},
                {"command_file", options_.commandFile},
                {"function_objects", options_.functionObjects},
                {"status_interval", options_.statusInterval}
            }
        },
        {"env", gpufvEnvJson()}
    };
    m["timing"] = {{"loaded", isoTime()}};
    manifest_.write();

    setState(GPUFV_STATE_LOADED);

    events_.emit
    (
        "case_loaded",
        {
            {"case", caseJson()},
            {"run_id", manifest_.id()},
            {"run_dir", manifest_.dir()},
            {"command_file", commandChannel_.path()},
            {"process", m["process"]}
        }
    );
    writeStatus(true);

    // Settings that run but where gpuFV differs from OpenFOAM
    std::vector<std::pair<std::string, std::string>> warnings;
    if (options_.functionObjects)
    {
        warnings.push_back
        ({
            "function_objects_stale_fields",
            "function objects read the OpenFOAM fields, which gpuFV updates"
            " only at write times: probes, fieldMinMax etc. report the last"
            " written values between writes"
        });
    }
    if (nOuterCorrectors_ > 1)
    {
        warnings.push_back
        ({
            "outer_correctors_unvalidated",
            "PIMPLE nOuterCorrectors " + std::to_string(nOuterCorrectors_)
          + ": gpuFV runs a fixed number of outer correctors (no"
            " outerCorrectorResidualControl) and this path is not validated"
            " against OpenFOAM"
        });
    }
    for (const auto& w : warnings)
    {
        Info<< "gpuFV warning (" << w.first.c_str() << "): "
            << w.second.c_str() << nl << endl;
        m["warnings"].push_back({{"code", w.first}, {"message", w.second}});
        events_.emit("warning", {{"code", w.first}, {"message", w.second}});
    }
    if (!warnings.empty())
    {
        manifest_.write();
    }
}


void Session::readFields()
{
    const word& timeName = runTime_->name();
    IOobjectList objects(*mesh_, timeName);

    for (const word& name : objects.sortedNames(volScalarField::typeName))
    {
        scalarFields_.append
        (
            new volScalarField
            (
                IOobject
                (
                    name, timeName, *mesh_,
                    IOobject::MUST_READ, IOobject::AUTO_WRITE
                ),
                *mesh_
            )
        );
    }

    for (const word& name : objects.sortedNames(volVectorField::typeName))
    {
        vectorFields_.append
        (
            new volVectorField
            (
                IOobject
                (
                    name, timeName, *mesh_,
                    IOobject::MUST_READ, IOobject::AUTO_WRITE
                ),
                *mesh_
            )
        );
    }

    if (objects.lookupClass(surfaceScalarField::typeName).found("phi"))
    {
        phi_.reset
        (
            new surfaceScalarField
            (
                IOobject
                (
                    "phi", timeName, *mesh_,
                    IOobject::MUST_READ, IOobject::AUTO_WRITE
                ),
                *mesh_
            )
        );
    }

    Info<< "Fields: " << objects.sortedNames(volScalarField::typeName)
        << " " << objects.sortedNames(volVectorField::typeName)
        << (phi_ ? " phi" : "") << nl << endl;
}


int Session::addOutputField(volScalarField* field)
{
    scalarFields_.append(field);
    FieldEntry e;
    e.name = field->name();
    e.kind = gpufv::FieldKind::volScalar;
    e.vs = field;
    e.write = (field->writeOpt() == IOobject::AUTO_WRITE);
    e.id = engine_->addField(fieldUpload(*field).view());
    fields_.push_back(e);
    return e.id;
}


int Session::addOutputField(volVectorField* field)
{
    vectorFields_.append(field);
    FieldEntry e;
    e.name = field->name();
    e.kind = gpufv::FieldKind::volVector;
    e.vv = field;
    e.write = (field->writeOpt() == IOobject::AUTO_WRITE);
    e.id = engine_->addField(fieldUpload(*field).view());
    fields_.push_back(e);
    return e.id;
}


int Session::ensureFlux(const word& UName)
{
    if (!phi_)
    {
        const volVectorField& U = mesh_->lookupObject<volVectorField>(UName);
        phi_.reset
        (
            new surfaceScalarField
            (
                IOobject
                (
                    "phi", runTime_->name(), *mesh_,
                    IOobject::NO_READ, IOobject::AUTO_WRITE
                ),
                linearInterpolate(U) & mesh_->Sf()
            )
        );
        FieldEntry e;
        e.name = phi_->name();
        e.kind = gpufv::FieldKind::surfaceScalar;
        e.ss = phi_.get();
        e.write = true;
        e.id = engine_->addField(fieldUpload(*phi_).view());
        fields_.push_back(e);
        return e.id;
    }

    for (const FieldEntry& e : fields_)
    {
        if (e.ss == phi_.get())
        {
            return e.id;
        }
    }
    throw gpufv::Error
    (
        gpufv::ErrorCode::invalidState,
        "ensureFlux: phi is not on the device"
    );
}


void Session::prepareBoundaryCheckInputs()
{
    // The boundary self-check compares OpenFOAM's and the GPU's evaluation
    // of every boundary condition. To exercise all branches the inputs are
    // perturbed in memory: fluxes with mixed signs and non-zero velocities.
    // Nothing is written afterwards (the session refuses to run).
    perturbedForChecks_ = true;
    const word& timeName = runTime_->name();

    if (!phi_)
    {
        phi_.reset
        (
            new surfaceScalarField
            (
                IOobject("phi", timeName, *mesh_),
                *mesh_,
                dimensionedScalar(dimVolume/dimTime, 0)
            )
        );
    }

    surfaceScalarField& phi = *phi_;
    forAll(phi, facei)
    {
        phi[facei] = std::sin(1.7*facei + 0.3);
    }
    forAll(phi.boundaryField(), patchi)
    {
        fvsPatchScalarField& pf = phi.boundaryFieldRef()[patchi];
        const label start = mesh_->boundaryMesh()[patchi].start();
        forAll(pf, i)
        {
            pf[i] = std::sin(1.7*(start + i) + 0.3);
        }
    }

    forAll(vectorFields_, fieldi)
    {
        vectorField& U = vectorFields_[fieldi].primitiveFieldRef();
        forAll(U, celli)
        {
            U[celli] +=
                0.1*vector
                (
                    std::sin(1.0*celli), std::cos(1.3*celli), std::sin(0.7*celli)
                );
        }
    }

    // Density for totalPressure on pressure-dimension fields
    bool needRho = false;
    forAll(scalarFields_, fieldi)
    {
        const volScalarField& f = scalarFields_[fieldi];
        if (dimensionsOf(f.dimensions()) == gpufv::Dimensions::pressure)
        {
            forAll(f.boundaryField(), patchi)
            {
                if (isA<totalPressureFvPatchScalarField>(f.boundaryField()[patchi]))
                {
                    needRho = true;
                }
            }
        }
    }

    if (needRho && !mesh_->foundObject<volScalarField>("rho"))
    {
        volScalarField* rho = new volScalarField
        (
            IOobject("rho", timeName, *mesh_),
            *mesh_,
            dimensionedScalar(dimDensity, 1)
        );
        forAll(*rho, celli)
        {
            (*rho)[celli] = 1 + 0.5*std::sin(0.3*celli);
        }
        forAll(rho->boundaryField(), patchi)
        {
            fvPatchScalarField& pf = rho->boundaryFieldRef()[patchi];
            forAll(pf, i)
            {
                pf[i] = 1 + 0.5*std::cos(0.2*i + patchi);
            }
        }
        scalarFields_.append(rho);
    }
}


// * * * * * * * * * * * * * * * * Initialize * * * * * * * * * * * * * * * //

void Session::initialize()
{
    requireState({GPUFV_STATE_LOADED}, "initialize");

    gpufv::EngineOptions eo;
    eo.device = options_.device;

    // Mesh backend (GPUFV_MESH_BACKEND, default auto): on a single-block
    // blockMesh the structured backend computes the cell->face addressing
    // from (i, j, k) instead of reading it (same faces in the same order,
    // so the same results; the operator oracle checks both backends).
    eo.meshBackend = gpufv::MeshBackend::automatic;
    if (const char* backend = std::getenv("GPUFV_MESH_BACKEND"))
    {
        if (std::strcmp(backend, "structured") == 0)
        {
            eo.meshBackend = gpufv::MeshBackend::structured;
        }
        else if (std::strcmp(backend, "unstructured") == 0)
        {
            eo.meshBackend = gpufv::MeshBackend::unstructured;
        }
        else if (std::strcmp(backend, "auto") != 0)
        {
            FatalErrorInFunction
                << "GPUFV_MESH_BACKEND: auto, structured or unstructured,"
                << " not " << backend << exit(FatalError);
        }
    }
    engine_ = gpufv::Engine::create(eo);

    {
        meshAdapter ma(*mesh_);
        engine_->setMesh(ma.view());
    }
    meshClosure_ = engine_->maxCellClosure();
    {
        const gpufv::MeshSummary s = engine_->meshSummary();
        if (s.structured)
        {
            Info<< "gpuFV: structured mesh backend (single block "
                << s.blockSize[0] << " x " << s.blockSize[1] << " x "
                << s.blockSize[2] << ")" << endl;
        }
        else
        {
            Info<< "gpuFV: unstructured mesh backend" << endl;
        }
        // Fp32Kernel bits in effect (GPUFV_FP32_KERNELS or the default)
        const unsigned fp32 = engine_->fp32Kernels();
        if (fp32)
        {
            Info<< "gpuFV: FP32 arithmetic in kernels " << label(fp32)
                << " (GPUFV_FP32_KERNELS; 0 for the FP64 path)" << endl;
        }
        else
        {
            Info<< "gpuFV: FP64 arithmetic in every kernel" << endl;
        }

        json resolved =
        {
            {"mesh_backend", s.structured ? "structured" : "unstructured"},
            {"fp32_kernels", fp32}
        };
        if (s.structured)
        {
            resolved["structured_block"] =
                {s.blockSize[0], s.blockSize[1], s.blockSize[2]};
        }
        manifest_.doc()["options"]["resolved"] = resolved;
    }

    auto add = [&](FieldEntry e, const gpufv::FieldView& view)
    {
        e.id = engine_->addField(view);
        fields_.push_back(e);
    };

    if (phi_)
    {
        FieldEntry e;
        e.name = phi_->name();
        e.kind = gpufv::FieldKind::surfaceScalar;
        e.ss = phi_.get();
        e.write = (phi_->writeOpt() == IOobject::AUTO_WRITE);
        add(e, fieldUpload(*phi_).view());
    }
    forAll(scalarFields_, fieldi)
    {
        FieldEntry e;
        e.name = scalarFields_[fieldi].name();
        e.kind = gpufv::FieldKind::volScalar;
        e.vs = &scalarFields_[fieldi];
        e.write = (scalarFields_[fieldi].writeOpt() == IOobject::AUTO_WRITE);
        add(e, fieldUpload(scalarFields_[fieldi]).view());
    }
    forAll(vectorFields_, fieldi)
    {
        FieldEntry e;
        e.name = vectorFields_[fieldi].name();
        e.kind = gpufv::FieldKind::volVector;
        e.vv = &vectorFields_[fieldi];
        e.write = (vectorFields_[fieldi].writeOpt() == IOobject::AUTO_WRITE);
        add(e, fieldUpload(vectorFields_[fieldi]).view());
    }

    solver_ = newSolverModule(solverName_, *this);
    solver_->initialize();
    engine_->synchronize();

    json& m = manifest_.doc();
    m["status"] = "ready";
    m["device"] = deviceJson();
    m["mesh"] = meshJson();
    m["fields"] = fieldsJson();
    m["timing"]["initialized"] = isoTime();
    manifest_.write();

    updateSnapshot();
    setState(GPUFV_STATE_READY);
    writeStatus(true);

    events_.emit
    (
        "initialized",
        {
            {"device", deviceJson()},
            {"mesh", meshJson()},
            {"fields", fieldsJson()},
            {"solver", solverName_}
        }
    );

    Info<< "GPU: " << engine_->deviceInfo().name
        << ", mesh " << mesh_->nCells() << " cells, "
        << fields_.size() << " fields on the device" << nl << endl;

    runChecks();
}


namespace
{

// Verbatim port of beamWeldFoam's findUniqueCoordinates/buildCellColumns
// (heatSource.C, serial branch), the reference for the GPU column builder

void appendUnique
(
    const scalarList& values,
    const scalar tol,
    DynamicList<scalar>& unique
)
{
    forAll(values, i)
    {
        if (unique.empty() || values[i] - unique.last() >= tol)
        {
            unique.append(values[i]);
        }
    }
}

scalarList uniqueCoordinates
(
    const vectorField& C,
    const direction cmpt,
    const scalar tol
)
{
    scalarList values(C.component(cmpt));
    sort(values);
    DynamicList<scalar> unique;
    appendUnique(values, tol, unique);
    return scalarList(unique);
}

label findSortedCoordinate
(
    const scalarList& sorted,
    const scalar v,
    const scalar tol
)
{
    const scalar* iter =
        std::lower_bound(sorted.begin(), sorted.end(), v - tol);
    if (iter != sorted.end() && mag(*iter - v) < tol)
    {
        return label(iter - sorted.begin());
    }
    return -1;
}

labelListList beamWeldFoamCellColumns(const fvMesh& mesh)
{
    const scalar coordTolerance = 1e-7;
    const vectorField& C = mesh.C().primitiveField();

    const scalarList xs = uniqueCoordinates(C, vector::X, coordTolerance);
    const scalarList ys = uniqueCoordinates(C, vector::Y, coordTolerance);
    const scalarList zs = uniqueCoordinates(C, vector::Z, coordTolerance);
    const label nx = xs.size();

    List<DynamicList<label>> columns(nx*zs.size());
    forAll(C, celli)
    {
        const vector& Ci = C[celli];
        const label xi = findSortedCoordinate(xs, Ci.x(), coordTolerance);
        const label zi = findSortedCoordinate(zs, Ci.z(), coordTolerance);
        if
        (
            xi >= 0
         && zi >= 0
         && findSortedCoordinate(ys, Ci.y(), coordTolerance) >= 0
        )
        {
            columns[zi*nx + xi].append(celli);
        }
    }

    labelListList cellColumns(columns.size());
    forAll(columns, columni)
    {
        const DynamicList<label>& column = columns[columni];
        scalarList y(column.size());
        forAll(column, i)
        {
            y[i] = C[column[i]].y();
        }
        labelList order;
        sortedOrder(y, order);
        labelList& cellColumn = cellColumns[columni];
        cellColumn.setSize(column.size());
        forAll(order, i)
        {
            cellColumn[i] = column[order[i]];
        }
    }
    return cellColumns;
}

} // namespace


void Session::runChecks()
{
    if
    (
        !options_.checkRoundTrip
     && !options_.checkBoundaries
     && !options_.checkColumns
    )
    {
        return;
    }

    bool ok = true;

    if (options_.checkColumns)
    {
        const gpufv::ColumnsSummary cs =
            engine_->buildColumns(gpufv::Axis::y, 1e-7);
        std::vector<gpufv::label> offsets, cells;
        engine_->columns(offsets, cells);

        const labelListList reference = beamWeldFoamCellColumns(*mesh_);

        long long differing = 0;
        bool sameCount = (label(offsets.size()) == reference.size() + 1);
        if (sameCount)
        {
            forAll(reference, columni)
            {
                const labelList& ref = reference[columni];
                const label n = offsets[columni + 1] - offsets[columni];
                bool same = (n == ref.size());
                for (label i = 0; same && i < n; i++)
                {
                    same = (cells[offsets[columni] + i] == ref[i]);
                }
                if (!same)
                {
                    differing++;
                }
            }
        }

        const bool colOk = sameCount && differing == 0;
        ok = ok && colOk;

        events_.emit
        (
            "check",
            {
                {"check", "columns"},
                {"passed", colOk},
                {"columns", cs.nColumns},
                {"reference_columns", reference.size()},
                {"differing_columns", differing},
                {"cells_in_columns", cs.nCellsInColumns},
                {"min_column_size", cs.minColumnSize},
                {"max_column_size", cs.maxColumnSize},
                {"results", json::array()}
            }
        );

        Info<< "Column check (beam ray-trace columns along y): "
            << cs.nColumns << " columns of " << cs.minColumnSize << ".."
            << cs.maxColumnSize << " cells, "
            << (colOk ? "identical to beamWeldFoam's" : "DIFFERENT") << endl;
    }

    if (options_.checkRoundTrip)
    {
        json results = json::array();
        for (const FieldEntry& e : fields_)
        {
            const int nCmpt = gpufv::nComponents(e.kind);
            const bool surface = (e.kind == gpufv::FieldKind::surfaceScalar);
            const std::vector<double> gpu =
                downloadFlat(*engine_, e.id, *mesh_, nCmpt, surface);
            const std::vector<double> host =
                e.vs ? flatValues(*e.vs)
              : e.vv ? flatValues(*e.vv)
              : flatValues(*e.ss);

            json r = compareBitwise(gpu, host);
            r["field"] = e.name;

            // Also the exact path used for writing: download into a copy of
            // the OpenFOAM field
            std::vector<double> written;
            if (e.vs)
            {
                volScalarField copy("gpuFVcheck:" + e.name, *e.vs);
                downloadInto(*engine_, e.id, copy);
                written = flatValues(copy);
            }
            else if (e.vv)
            {
                volVectorField copy("gpuFVcheck:" + e.name, *e.vv);
                downloadInto(*engine_, e.id, copy);
                written = flatValues(copy);
            }
            else
            {
                surfaceScalarField copy("gpuFVcheck:" + e.name, *e.ss);
                downloadInto(*engine_, e.id, copy);
                written = flatValues(copy);
            }
            const json w = compareBitwise(written, host);
            r["write_path_mismatches"] = w["mismatches"];

            ok = ok && r["mismatches"] == 0 && w["mismatches"] == 0;
            results.push_back(r);
        }
        // The device mesh must be closed (sum of outward Sf per cell ~ 0)
        const bool closed = meshClosure_ >= 0 && meshClosure_ < 1e-10;
        ok = ok && closed;

        events_.emit
        (
            "check",
            {
                {"check", "roundtrip"},
                {"max_cell_closure", meshClosure_},
                {"results", results}
            }
        );
        Info<< "Mesh closure on the device: max |sum(Sf)|/sum|Sf| = "
            << meshClosure_ << (closed ? "" : "  TOO LARGE") << nl
            << "Round-trip check: " << (ok ? "PASSED" : "FAILED") << endl;
    }

    if (options_.checkBoundaries)
    {
        // Evaluate on both sides, vector fields first (totalPressure reads
        // the velocity boundary values)
        std::vector<const FieldEntry*> order;
        for (const FieldEntry& e : fields_)
        {
            if (e.vv) order.push_back(&e);
        }
        for (const FieldEntry& e : fields_)
        {
            if (e.vs) order.push_back(&e);
        }

        for (const FieldEntry* e : order)
        {
            if (e->vs)
            {
                volScalarField& f = *e->vs;
                forAll(f.boundaryField(), patchi)
                {
                    fvPatchScalarField& pf = f.boundaryFieldRef()[patchi];
                    if (isA<fixedFluxPressureFvPatchScalarField>(pf))
                    {
                        fixedFluxPressureFvPatchScalarField& ffp =
                            refCast<fixedFluxPressureFvPatchScalarField>(pf);
                        ffp.updateCoeffs(scalarField(ffp.gradient()));
                    }
                }
                f.correctBoundaryConditions();
            }
            else
            {
                e->vv->correctBoundaryConditions();
            }
            engine_->evaluateBoundaries(e->id);
        }

        bool bcOk = true;
        json results = json::array();
        for (const FieldEntry* e : order)
        {
            const int nCmpt = gpufv::nComponents(e->kind);
            const std::vector<double> gpu =
                downloadFlat(*engine_, e->id, *mesh_, nCmpt, false);
            const std::vector<double> host =
                e->vs ? flatValues(*e->vs) : flatValues(*e->vv);

            json r = compareBitwise(gpu, host);
            r["field"] = e->name;

            // Per-patch breakdown
            const label nInternal = nCmpt*mesh_->nCells();
            std::size_t offset = nInternal;
            json patches = json::array();
            forAll(mesh_->boundary(), patchi)
            {
                const label n = nCmpt*mesh_->boundary()[patchi].size();
                std::vector<double> a(gpu.begin() + offset, gpu.begin() + offset + n);
                std::vector<double> b(host.begin() + offset, host.begin() + offset + n);
                json pr = compareBitwise(a, b);
                pr["patch"] = mesh_->boundary()[patchi].name();
                pr["type"] =
                    e->vs
                  ? e->vs->boundaryField()[patchi].type()
                  : e->vv->boundaryField()[patchi].type();
                patches.push_back(pr);
                offset += n;
            }
            r["patches"] = patches;
            bcOk = bcOk && r["mismatches"] == 0;
            results.push_back(r);
        }

        events_.emit
        (
            "check",
            {
                {"check", "boundaries"},
                {"bitwise", bcOk},
                {"core_build", gpufv::coreBuildFlavour()},
                {"results", results}
            }
        );

        Info<< "Boundary check: "
            << (bcOk ? "PASSED (bitwise)" : "values differ") << endl;

        // Only the oracle build is expected to match bitwise; the release
        // build may differ by FMA rounding
        if (!bcOk && std::string(gpufv::coreBuildFlavour()) == "oracle")
        {
            ok = false;
        }
        if (!bcOk)
        {
            for (const json& r : results)
            {
                if (r["mismatches"] != 0)
                {
                    Info<< "    " << r["field"].get<std::string>().c_str()
                        << ": " << label(r["mismatches"].get<long long>())
                        << " values differ, max rel diff "
                        << r["max_rel_diff"].get<double>() << endl;
                }
            }
        }
    }

    if (!ok)
    {
        throw gpufv::Error(gpufv::ErrorCode::internal, "self-check failed");
    }
}


// * * * * * * * * * * * * * * * * Time loop  * * * * * * * * * * * * * * * //

bool Session::transient() const
{
    return !mesh_->schemes().steady();
}


void Session::setInitialDeltaT()
{
    // foamRun's setDeltaT
    Time& runTime = *runTime_;
    if
    (
        runTime.timeIndex() == 0
     && runTime.controlDict().lookupOrDefault<bool>("adjustTimeStep", false)
     && transient()
    )
    {
        const scalar deltaT =
            min(solver_->maxDeltaT(), runTime.functionObjects().maxDeltaT());

        if (deltaT < rootVGreat)
        {
            runTime.setDeltaT(min(runTime.deltaTValue(), deltaT));
        }
    }
}


void Session::adjustDeltaT()
{
    // foamRun's adjustDeltaT
    Time& runTime = *runTime_;
    if
    (
        runTime.controlDict().lookupOrDefault<bool>("adjustTimeStep", false)
     && transient()
    )
    {
        const scalar deltaT =
            min(solver_->maxDeltaT(), runTime.functionObjects().maxDeltaT());

        if (deltaT < rootVGreat)
        {
            runTime.setDeltaT(min(deltaTFactor_*runTime.deltaTValue(), deltaT));
            Info<< "deltaT = " << runTime.deltaTValue() << endl;
        }
    }
}


void Session::requireIdle(const char* what) const
{
    // Only READY may start a time loop: PAUSED means a loop is blocked in
    // waitWhilePaused and would be stepped by two threads after resume
    requireState({GPUFV_STATE_READY}, what);

    std::lock_guard<std::mutex> lock(mutex_);
    if (workerActive_)
    {
        throw gpufv::Error
        (
            gpufv::ErrorCode::invalidState,
            std::string(what) + ": an asynchronous run is in progress"
        );
    }
}


void Session::step(const long long n)
{
    requireIdle("step");
    runLoop(n);
}


void Session::run()
{
    requireIdle("run");
    runLoop(-1);
}


void Session::runAsync()
{
    requireState({GPUFV_STATE_READY}, "run_async");

    {
        // Check and claim the worker in one critical section, so that two
        // concurrent calls cannot both start a loop
        std::lock_guard<std::mutex> lock(mutex_);
        if (workerActive_)
        {
            throw gpufv::Error
            (
                gpufv::ErrorCode::invalidState,
                "run_async: an asynchronous run is in progress"
            );
        }
        workerActive_ = true;
        workerError_.clear();
        workerErrorCode_ = 0;
    }

    // The previous worker has finished (workerActive_ was false)
    if (worker_.joinable())
    {
        worker_.join();
    }

    try
    {
        worker_ = std::thread
        (
            [this]()
            {
                try
                {
                    runLoop(-1);
                }
                catch (const gpufv::Error& e)
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    workerErrorCode_ = int(e.code());
                    workerError_ = e.what();
                }
                catch (const Foam::error& e)
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    workerErrorCode_ = GPUFV_ERR_OPENFOAM;
                    workerError_ = e.message();
                }
                catch (const std::exception& e)
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    workerErrorCode_ = GPUFV_ERR_INTERNAL;
                    workerError_ = e.what();
                }

                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    workerActive_ = false;
                }
                cv_.notify_all();
            }
        );
    }
    catch (...)
    {
        // The thread did not start: release the claim
        std::lock_guard<std::mutex> lock(mutex_);
        workerActive_ = false;
        throw;
    }
}


bool Session::wait(const double timeoutSeconds)
{
    std::unique_lock<std::mutex> lock(mutex_);
    auto done = [this]() { return !workerActive_; };

    if (timeoutSeconds < 0)
    {
        cv_.wait(lock, done);
    }
    else if
    (
        !cv_.wait_for
        (
            lock,
            std::chrono::duration<double>(timeoutSeconds),
            done
        )
    )
    {
        return false;
    }

    lock.unlock();
    if (worker_.joinable())
    {
        worker_.join();
    }
    return true;
}


std::pair<int, std::string> Session::workerResult() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return {workerErrorCode_, workerError_};
}


void Session::runLoop(const long long nSteps)
{
    if (perturbedForChecks_)
    {
        throw gpufv::Error
        (
            gpufv::ErrorCode::invalidState,
            "this session perturbed its fields for the boundary self-check;"
            " it cannot run (start a new session without 'check boundaries')"
        );
    }

    try
    {
        std::unique_lock<std::recursive_mutex> stepLock(stepMutex_);

        if (!loopStarted_)
        {
            setInitialDeltaT();
            loopStarted_ = true;
            // The start time is on disk already
            lastWriteIndex_ = runTime_->timeIndex();

            manifest_.doc()["status"] = "running";
            manifest_.doc()["timing"]["started"] = isoTime();
            manifest_.write();

            events_.emit
            (
                "run_started",
                {
                    {"time", runTime_->value()},
                    {"end_time", runTime_->endTime().value()},
                    {"delta_t", runTime_->deltaTValue()},
                    {"max_steps", options_.maxSteps}
                }
            );

            Info<< nl << "Starting time loop\n" << endl;
        }

        setState(GPUFV_STATE_RUNNING);
        writeStatus(true);
        stepLock.unlock();

        long long done = 0;
        for (;;)
        {
            processCommands();
            waitWhilePaused();

            // Released at the end of the iteration, or on return/throw
            stepLock.lock();

            bool stopNow, stopWrite;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                stopNow = stopRequested_;
                stopWrite = stopWrite_;
            }

            if (stopNow)
            {
                if (stopWrite)
                {
                    writeNow();
                }
                finishRun("stopped");
                return;
            }

            if (options_.maxSteps >= 0 && stepsDone_ >= options_.maxSteps)
            {
                if (options_.writeAtEnd)
                {
                    writeIfNotWritten();
                }
                finishRun("max_steps");
                return;
            }

            if (nSteps >= 0 && done >= nSteps)
            {
                setState(GPUFV_STATE_READY);
                writeStatus(true);
                return;
            }

            if (!runTime_->run())
            {
                // endTime off the write grid: without this the steps after
                // the last write time are lost
                if (options_.writeAtEnd)
                {
                    writeIfNotWritten();
                }
                finishRun("end_time");
                return;
            }

            timeStep();
            done++;

            stepLock.unlock();
        }
    }
    catch (const gpufv::Error& e)
    {
        failRun(int(e.code()), e.what());
        throw;
    }
    catch (const Foam::error& e)
    {
        failRun(GPUFV_ERR_OPENFOAM, e.message());
        throw;
    }
    catch (const std::exception& e)
    {
        failRun(GPUFV_ERR_INTERNAL, e.what());
        throw;
    }
}


void Session::timeStep()
{
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();

    Time& runTime = *runTime_;

    // This step's record of the logged solves and values starts empty
    takeStepRecord();

    solver_->preSolve();
    adjustDeltaT();
    {
        const scalar dt = runTime.deltaTValue();
        if (!std::isfinite(dt) || dt <= 0)
        {
            throw gpufv::Error
            (
                gpufv::ErrorCode::invalidState,
                "diverged at t = " + std::to_string(runTime.value())
              + ": deltaT is " + std::to_string(dt)
              + " (the last write is the latest good state)"
            );
        }
    }
    runTime++;

    // Whether this step writes is known before the solver runs, as with
    // OpenFOAM's writeNow (Time::operator++), so write-time-only
    // diagnostics are computed for requested writes too
    bool forceWrite;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        forceWrite = writeRequested_;
        writeRequested_ = false;
    }
    writingThisStep_ = runTime.writeTime() || forceWrite;
    if (writingThisStep_)
    {
        diagnosticsTimeIndex_ = runTime.timeIndex();
    }

    Info<< "Time = " << runTime.userTimeName() << nl << endl;

    for (label outer = 0; outer < nOuterCorrectors_; outer++)
    {
        solver_->prePredictor();
        solver_->momentumPredictor();
        solver_->thermophysicalPredictor();
        solver_->pressureCorrector();
    }

    solver_->postSolve();
    engine_->synchronize();

    const bool writing = writingThisStep_;
    writingThisStep_ = false;

    // Before anything is written: a diverged step fails the run and the
    // last good write stays the latest time
    checkFinite();

    if (writing)
    {
        solver_->updateDeferredFields();
        syncFieldsToHost();
    }
    if (forceWrite && !runTime.writeTime())
    {
        runTime.writeNow();
    }
    else
    {
        runTime.write();
    }
    if (writing)
    {
        lastWriteIndex_ = runTime.timeIndex();
    }

    const double wall =
        std::chrono::duration<double>(clock::now() - t0).count();
    stepsDone_++;
    wallSeconds_ += wall;
    secondsPerStep_ =
        secondsPerStep_ < 0 ? wall : 0.9*secondsPerStep_ + 0.1*wall;

    updateSnapshot();

    json stepEvent =
    {
        {"time_index", runTime.timeIndex()},
        {"time", runTime.value()},
        {"delta_t", runTime.deltaTValue()},
        {"steps_done", stepsDone_},
        {"wall_step", wall},
        {"seconds_per_step", secondsPerStep_},
        {"eta_seconds", status().eta_seconds}
    };
    // The module's values plus what the step logged: the solves per field
    // (number, first and last residuals, iterations), epsilon loop, phase-1
    // volume, Courant numbers, continuity errors
    json info = solver_->stepInfo();
    const json record = takeStepRecord();
    for (const auto& [key, value] : record.items())
    {
        info[key] = value;
    }
    if (!info.empty())
    {
        stepEvent["solver"] = info;
    }
    events_.emit("step", stepEvent);

    reportEngineFields();

    if (writing)
    {
        events_.emit
        (
            "write",
            {
                {"time", runTime.value()},
                {"time_name", runTime.name()},
                {"time_index", runTime.timeIndex()}
            }
        );
        manifest_.doc()["timing"]["last_write"] = runTime.value();
        manifest_.doc()["timing"]["steps"] = stepsDone_;
        manifest_.doc()["timing"]["wall_seconds"] = wallSeconds_;
        manifest_.write();
    }

    Info<< "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
        << "  ClockTime = " << runTime.elapsedClockTime() << " s"
        << nl << endl;

    writeStatus(writing);
}


void Session::syncFieldsToHost()
{
    for (const FieldEntry& e : fields_)
    {
        if (!e.write)
        {
            continue;
        }
        if (e.vs)
        {
            downloadInto(*engine_, e.id, *e.vs);
        }
        else if (e.vv)
        {
            downloadInto(*engine_, e.id, *e.vv);
        }
        else if (e.ss)
        {
            downloadInto(*engine_, e.id, *e.ss);
        }
    }
}


void Session::writeNow()
{
    // A write between steps (stop with write, write at end): unless the
    // step that ran was a write step, it did not compute the
    // write-time-only diagnostics
    if (solver_.valid() && runTime_->timeIndex() != diagnosticsTimeIndex_)
    {
        solver_->prepareWrite();
        engine_->synchronize();
        diagnosticsTimeIndex_ = runTime_->timeIndex();
    }
    if (solver_.valid())
    {
        solver_->updateDeferredFields();
    }
    syncFieldsToHost();
    runTime_->writeNow();
    lastWriteIndex_ = runTime_->timeIndex();
    events_.emit
    (
        "write",
        {
            {"time", runTime_->value()},
            {"time_name", runTime_->name()},
            {"time_index", runTime_->timeIndex()},
            {"forced", true}
        }
    );
}


void Session::writeIfNotWritten()
{
    if (runTime_->timeIndex() != lastWriteIndex_)
    {
        writeNow();
    }
}


void Session::checkFinite()
{
    const std::string bad = stepNonFinite();
    if (bad.empty())
    {
        return;
    }
    throw gpufv::Error
    (
        gpufv::ErrorCode::invalidState,
        "diverged at t = " + std::to_string(runTime_->value())
      + " (time index " + std::to_string(runTime_->timeIndex()) + "): "
      + bad + " (this step is not written; the last write is the latest"
        " good state)"
    );
}


void Session::reportEngineFields()
{
    const int n = engine_->nFields();
    if (n == fieldsReported_)
    {
        return;
    }
    fieldsReported_ = n;

    // Estimated from the mesh sizes: vol fields hold the cells and the
    // boundary faces, surface fields all faces; the boundary-condition
    // data of vol fields (BoundarySet), matrices and solver work arrays are
    // not counted, the difference to the allocated bytes shows them
    const gpufv::MeshSummary ms = engine_->meshSummary();
    json list = json::array();
    std::size_t total = 0;
    for (int id = 0; id < n; id++)
    {
        const gpufv::FieldKind k = engine_->fieldKind(id);
        const bool surf =
            k == gpufv::FieldKind::surfaceScalar
         || k == gpufv::FieldKind::surfaceVector;
        const std::size_t values =
            std::size_t(gpufv::nComponents(k))
           *std::size_t(surf ? ms.nFaces : ms.nCells + ms.nBoundaryFaces);
        const std::size_t bytes = values*sizeof(gpufv::scalar);
        total += bytes;
        list.push_back
        (
            {
                {"name", std::string(engine_->fieldName(id))},
                {"kind", int(k)},
                {"bytes", bytes}
            }
        );
    }
    const gpufv::MemoryInfo mi = engine_->memoryInfo();
    json buckets = json::object();
    for (const auto& b : mi.buckets)
    {
        buckets[b.first] = b.second;
    }
    json doc =
    {
        {"time", runTime_->value()},
        {"time_index", runTime_->timeIndex()},
        {"n_cells", ms.nCells},
        {"n_faces", ms.nFaces},
        {"n_fields", n},
        {"field_bytes_estimate", total},
        {"device_bytes_allocated", mi.allocatedBytes},
        {"device_bytes_by_bucket", buckets},
        {"fields", list}
    };
    try
    {
        const std::string dir = caseDir_ + "/gpuFV";
        const std::string tmp = dir + "/engine_fields.json.tmp";
        {
            std::ofstream os(tmp);
            os << doc.dump(1) << '\n';
        }
        std::rename(tmp.c_str(), (dir + "/engine_fields.json").c_str());
    }
    catch (...)
    {
        // A report only: never fails the run (and not logged: the solver
        // log stays OpenFOAM's)
    }
}


void Session::finishRun(const std::string& reason)
{
    json& m = manifest_.doc();
    m["status"] = "finished";
    m["result"] = {{"reason", reason}};
    m["timing"]["finished"] = isoTime();
    m["timing"]["steps"] = stepsDone_;
    m["timing"]["wall_seconds"] = wallSeconds_;
    m["timing"]["seconds_per_step"] = secondsPerStep_;
    m["timing"]["end_time_reached"] = runTime_->value();
    manifest_.write();

    updateSnapshot();
    setState(GPUFV_STATE_FINISHED);
    writeStatus(true);

    events_.emit
    (
        "run_finished",
        {
            {"reason", reason},
            {"time", runTime_->value()},
            {"steps", stepsDone_},
            {"wall_seconds", wallSeconds_}
        }
    );

    Info<< "End\n" << endl;
}


void Session::failRun(const int code, const std::string& message)
{
    std::lock_guard<std::recursive_mutex> stepLock(stepMutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        snapshot_.last_error = code;
    }

    if (manifest_.created())
    {
        json& m = manifest_.doc();
        m["status"] = "failed";
        m["result"] = {{"reason", "error"}, {"code", code}, {"message", message}};
        m["timing"]["finished"] = isoTime();
        manifest_.write();
    }

    setState(GPUFV_STATE_FAILED);
    writeStatus(true);
    events_.emit("error", {{"code", code}, {"message", message}});
}


void Session::updateSnapshot()
{
    gpufv_status s;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        s = snapshot_;
    }

    if (runTime_)
    {
        s.time_index = runTime_->timeIndex();
        s.time = runTime_->value();
        s.delta_t = runTime_->deltaTValue();
        s.end_time = runTime_->endTime().value();
    }
    s.steps_done = stepsDone_;
    s.wall_seconds = wallSeconds_;
    s.seconds_per_step = secondsPerStep_;
    s.eta_seconds =
        (secondsPerStep_ > 0 && s.delta_t > 0)
      ? std::max(0.0, (s.end_time - s.time)/s.delta_t)*secondsPerStep_
      : -1;

    if (engine_ && (stepsDone_ % 10 == 0))
    {
        const gpufv::MemoryInfo mi = engine_->memoryInfo();
        s.device_bytes_used = mi.allocatedBytes;
        s.device_bytes_free = mi.deviceFree;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    s.state = state_;
    s.last_error = snapshot_.last_error;
    snapshot_ = s;
}


void Session::writeStatus(const bool force)
{
    if (options_.statusInterval < 0 || caseDir_.empty() || !manifest_.created())
    {
        return;
    }
    using clock = std::chrono::steady_clock;
    const clock::time_point now = clock::now();
    if
    (
        !force
     && lastStatusWrite_ != clock::time_point{}
     && std::chrono::duration<double>(now - lastStatusWrite_).count()
      < options_.statusInterval
    )
    {
        return;
    }
    lastStatusWrite_ = now;

    try
    {
        json j = statusJson();
        j["schema"] = "gpufv.status/1";
        j["state"] = stateName(state());
        j["updated"] = isoTime();
        j["interval_seconds"] = options_.statusInterval;
        j["pid"] = long(getpid());
        j["host"] = hostName();
        j["run_id"] = manifest_.id();
        j["run_dir"] = manifest_.dir();
        j["case"] = caseDir_;
        j["solver"] = std::string(solverName_);
        // seconds_per_step is the recent rate (0.9/0.1 moving average of
        // the step wall times), as in the API status; also the true average
        j["seconds_per_step_average"] =
            stepsDone_ > 0 ? wallSeconds_/double(stepsDone_) : -1.0;
        const json& timing = manifest_.doc()["timing"];
        if (timing.contains("last_write"))
        {
            j["last_write"] = timing["last_write"];
        }

        namespace fs = std::filesystem;
        const fs::path dir = fs::path(caseDir_)/"gpuFV";
        const fs::path tmp = dir/("status.json.tmp" + std::to_string(getpid()));
        {
            std::ofstream out(tmp);
            out << j.dump(2) << '\n';
            if (!out)
            {
                return;
            }
        }
        std::error_code ec;
        fs::rename(tmp, dir/"status.json", ec);
        if (ec)
        {
            fs::remove(tmp, ec);
        }
    }
    catch (const std::exception&)
    {
        // A monitor's convenience: never fail the run for it
    }
}


// * * * * * * * * * * * * * * * * Commands * * * * * * * * * * * * * * * * //

void Session::pause()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        pauseRequested_ = true;
    }
    cv_.notify_all();
}


void Session::resume()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        pauseRequested_ = false;
    }
    cv_.notify_all();
}


void Session::stop(const bool writeFields)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopRequested_ = true;
        stopWrite_ = writeFields;
    }
    cv_.notify_all();
}


void Session::requestWrite()
{
    std::lock_guard<std::mutex> lock(mutex_);
    writeRequested_ = true;
}


void Session::command(const std::string& jsonText)
{
    json c = json::parse(jsonText, nullptr, false);
    if (c.is_discarded() || !c.is_object())
    {
        throw gpufv::Error
        (
            gpufv::ErrorCode::invalidArgument,
            "command is not a JSON object"
        );
    }

    // Flow commands take effect immediately (thread-safe flags); the rest
    // are applied by the loop at the next step boundary
    const std::string name =
        c.contains("command") && c["command"].is_string()
      ? c["command"].get<std::string>()
      : std::string();
    if (name == "pause" || name == "resume" || name == "stop")
    {
        if (!handleCommand(c))
        {
            throw gpufv::Error
            (
                gpufv::ErrorCode::invalidArgument,
                "command '" + name + "' rejected (see the command event)"
            );
        }
        return;
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        pendingCommands_.push_back(c);
    }
    cv_.notify_all();
}


void Session::processCommands()
{
    // Commands may change OpenFOAM state (set_end_time)
    std::lock_guard<std::recursive_mutex> stepLock(stepMutex_);

    std::vector<json> commands;
    if (commandChannel_.isOpen())
    {
        commands = commandChannel_.poll();
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        while (!pendingCommands_.empty())
        {
            commands.push_back(pendingCommands_.front());
            pendingCommands_.pop_front();
        }
    }
    for (const json& c : commands)
    {
        handleCommand(c);
    }
}


bool Session::handleCommand(const json& c)
{
    // Every field is type-checked: a malformed command (e.g. a typo in
    // commands.jsonl during an overnight run) is rejected with an
    // acknowledgement event and never throws into the time loop
    const json id = c.is_object() && c.contains("id") ? c["id"] : json();
    const json* nameValue =
        c.is_object() && c.contains("command") ? &c["command"] : nullptr;
    const std::string name =
        nameValue && nameValue->is_string()
      ? nameValue->get<std::string>()
      : std::string();

    auto ack = [&](const bool accepted, const std::string& message)
    {
        events_.emit
        (
            "command",
            {
                {"id", id},
                {"command", name},
                {"status", accepted ? "accepted" : "rejected"},
                {"message", message}
            }
        );
        if (!accepted)
        {
            Info<< "Command rejected: " << message << endl;
        }
        return accepted;
    };

    if (!c.is_object())
    {
        return ack(false, "not a JSON object");
    }
    if (c.contains("invalid"))
    {
        const json& line = c["invalid"];
        return ack
        (
            false,
            "not a JSON object: "
          + (line.is_string() ? line.get<std::string>() : line.dump())
        );
    }
    if (!nameValue || !nameValue->is_string())
    {
        return ack(false, "'command' must be a string");
    }

    json args = json::object();
    if (c.contains("args"))
    {
        if (!c["args"].is_object())
        {
            return ack(false, "'args' must be an object");
        }
        args = c["args"];
    }

    try
    {
        if (name == "pause")
        {
            pause();
            return ack(true, "");
        }
        else if (name == "resume")
        {
            resume();
            return ack(true, "");
        }
        else if (name == "stop")
        {
            bool write = true;
            if (args.contains("write"))
            {
                if (!args["write"].is_boolean())
                {
                    return ack(false, "stop: args.write must be true or false");
                }
                write = args["write"].get<bool>();
            }
            stop(write);
            return ack(true, "");
        }
        else if (name == "write")
        {
            requestWrite();
            return ack(true, "");
        }
        else if (name == "set_end_time")
        {
            if (!args.contains("value") || !args["value"].is_number())
            {
                return ack(false, "set_end_time needs args.value (number)");
            }
            if (!runTime_)
            {
                return ack(false, "no case loaded");
            }
            runTime_->setEndTime(args["value"].get<double>());
            updateSnapshot();
            return ack(true, "");
        }
        else if (name == "status")
        {
            events_.emit("status", statusJson());
            return ack(true, "");
        }
        return ack(false, "unknown command '" + name + "'");
    }
    catch (const json::exception& e)
    {
        return ack(false, std::string("malformed command: ") + e.what());
    }
}


void Session::waitWhilePaused()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!pauseRequested_ || stopRequested_)
        {
            return;
        }
    }

    setState(GPUFV_STATE_PAUSED);
    writeStatus(true);
    Info<< "Paused" << endl;

    for (;;)
    {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait_for
            (
                lock,
                std::chrono::milliseconds(250),
                [this]()
                {
                    return
                        !pauseRequested_ || stopRequested_
                     || !pendingCommands_.empty();
                }
            );
            if (!pauseRequested_ || stopRequested_)
            {
                break;
            }
        }

        // Commands from the file (e.g. resume) while paused
        processCommands();
    }

    setState(GPUFV_STATE_RUNNING);
    writeStatus(true);
    Info<< "Resumed" << endl;
}


// * * * * * * * * * * * * * * * * * Queries  * * * * * * * * * * * * * * * //

gpufv_status Session::status() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return snapshot_;
}


json Session::statusJson() const
{
    const gpufv_status s = status();
    return
    {
        {"state", stateName(s.state)},
        {"time_index", s.time_index},
        {"steps_done", s.steps_done},
        {"time", s.time},
        {"delta_t", s.delta_t},
        {"end_time", s.end_time},
        {"wall_seconds", s.wall_seconds},
        {"seconds_per_step", s.seconds_per_step},
        {"eta_seconds", s.eta_seconds},
        {"device_bytes_used", s.device_bytes_used},
        {"device_bytes_free", s.device_bytes_free},
        {"last_error", s.last_error}
    };
}


json Session::meshJson() const
{
    json patches = json::array();
    const polyBoundaryMesh& pbm = mesh_->boundaryMesh();
    forAll(pbm, patchi)
    {
        patches.push_back
        (
            {
                {"name", pbm[patchi].name()},
                {"type", pbm[patchi].type()},
                {"start", pbm[patchi].start()},
                {"size", pbm[patchi].size()}
            }
        );
    }

    json j =
    {
        {"cells", mesh_->nCells()},
        {"faces", mesh_->nFaces()},
        {"internal_faces", mesh_->nInternalFaces()},
        {"points", mesh_->nPoints()},
        {"patches", patches}
    };

    if (engine_)
    {
        const gpufv::MeshSummary s = engine_->meshSummary();
        j["max_faces_per_cell"] = s.maxFacesPerCell;
        j["total_volume"] = s.totalVolume;
        j["max_cell_closure"] = meshClosure_;
        j["backend"] = s.structured ? "structured" : "unstructured";
    }
    return j;
}


json Session::fieldsJson() const
{
    json list = json::array();

    auto describe = [&](const std::string& name, const char* kind,
                        const auto& boundaryField, const int id)
    {
        json patches = json::array();
        forAll(boundaryField, patchi)
        {
            patches.push_back
            (
                {
                    {"patch", mesh_->boundary()[patchi].name()},
                    {"type", boundaryField[patchi].type()}
                }
            );
        }
        list.push_back
        (
            {{"name", name}, {"kind", kind}, {"id", id}, {"patches", patches}}
        );
    };

    for (const FieldEntry& e : fields_)
    {
        if (e.vs)
        {
            describe(e.name, kindName(e.kind), e.vs->boundaryField(), e.id);
        }
        else if (e.vv)
        {
            describe(e.name, kindName(e.kind), e.vv->boundaryField(), e.id);
        }
        else if (e.ss)
        {
            list.push_back
            (
                {{"name", e.name}, {"kind", kindName(e.kind)}, {"id", e.id}}
            );
        }
    }
    return list;
}


json Session::deviceJson() const
{
    if (!engine_)
    {
        return json::object();
    }
    const gpufv::DeviceInfo d = engine_->deviceInfo();
    const gpufv::MemoryInfo m = engine_->memoryInfo();
    return
    {
        {"name", d.name},
        {"compute_capability",
            std::to_string(d.computeMajor) + "." + std::to_string(d.computeMinor)},
        {"multiprocessors", d.multiProcessorCount},
        {"total_memory", d.totalMemory},
        {"free_memory", m.deviceFree},
        {"gpufv_allocated", m.allocatedBytes},
        {"gpufv_allocations", m.allocationCount},
        {"cuda_driver", d.driverVersion},
        {"cuda_runtime", d.runtimeVersion}
    };
}


json Session::caseJson() const
{
    if (!runTime_)
    {
        return json::object();
    }
    const dictionary& cd = runTime_->controlDict();
    return
    {
        {"path", caseDir_},
        {"solver", solverName_},
        {"start_time", runTime_->value()},
        {"end_time", runTime_->endTime().value()},
        {"delta_t", runTime_->deltaTValue()},
        {"adjust_time_step", cd.lookupOrDefault<bool>("adjustTimeStep", false)},
        {"max_co", cd.lookupOrDefault<scalar>("maxCo", vGreat)},
        {"max_delta_t", cd.lookupOrDefault<scalar>("maxDeltaT", vGreat)},
        {"write_control", cd.lookupOrDefault<word>("writeControl", "timeStep")},
        {"write_interval", cd.lookupOrDefault<scalar>("writeInterval", 1)},
        {"n_outer_correctors", nOuterCorrectors_}
    };
}


std::string Session::query(const std::string& what) const
{
    json j;
    if (what == "status")
    {
        // From the lock-free snapshot
        j = statusJson();
        return j.dump();
    }

    // The other queries read OpenFOAM objects, the engine or the manifest,
    // which the loop changes while it steps: wait for a step boundary
    std::lock_guard<std::recursive_mutex> stepLock(stepMutex_);

    if (what == "mesh")
    {
        requireState
        (
            {GPUFV_STATE_LOADED, GPUFV_STATE_READY, GPUFV_STATE_PAUSED,
             GPUFV_STATE_FINISHED, GPUFV_STATE_FAILED},
            "query mesh"
        );
        j = meshJson();
    }
    else if (what == "fields")
    {
        j = fieldsJson();
    }
    else if (what == "device")
    {
        j = deviceJson();
    }
    else if (what == "case")
    {
        j = caseJson();
    }
    else if (what == "run")
    {
        j = manifest_.doc();
    }
    else
    {
        throw gpufv::Error
        (
            gpufv::ErrorCode::invalidArgument,
            "unknown query '" + what + "'"
        );
    }
    return j.dump();
}


void Session::getField
(
    const std::string& name,
    double* values,
    const std::size_t n
)
{
    requireState
    (
        {GPUFV_STATE_READY, GPUFV_STATE_PAUSED, GPUFV_STATE_FINISHED},
        "get_field"
    );

    // A resume between the check and the download must not let the loop
    // write the field while it is copied: hold the step lock and check again
    std::lock_guard<std::recursive_mutex> stepLock(stepMutex_);
    requireState
    (
        {GPUFV_STATE_READY, GPUFV_STATE_PAUSED, GPUFV_STATE_FINISHED},
        "get_field"
    );

    for (const FieldEntry& e : fields_)
    {
        if (e.name != name)
        {
            continue;
        }
        const int nCmpt = gpufv::nComponents(e.kind);
        const std::size_t expected =
            std::size_t(nCmpt)
           *(e.ss ? mesh_->nInternalFaces() : mesh_->nCells());
        if (n != expected)
        {
            throw gpufv::Error
            (
                gpufv::ErrorCode::invalidArgument,
                "get_field " + name + ": expected " + std::to_string(expected)
              + " values, got " + std::to_string(n)
            );
        }
        // Fields the solver computes only when read (p, ddte1 with
        // GPUFV_SPEEDUP)
        if (solver_.valid())
        {
            solver_->updateDeferredFields();
        }
        gpufv::FieldOutView out;
        out.internal = values;
        engine_->downloadField(e.id, out);
        return;
    }

    throw gpufv::Error(gpufv::ErrorCode::notFound, "no field '" + name + "'");
}


int Session::subscribe(const EventBus::Callback callback, void* userData)
{
    return events_.subscribe(callback, userData);
}


bool Session::unsubscribe(const int id)
{
    return events_.unsubscribe(id);
}

} // namespace gpuFV
} // namespace Foam
