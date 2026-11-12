/*---------------------------------------------------------------------------*\
    gpuFV session layer

Class
    Foam::gpuFV::Session

Description
    One OpenFOAM case on one GPU. Owns the OpenFOAM objects (argList, Time,
    fvMesh, fields) used for input/output, the GPU engine, the solver module
    and the time loop, which reproduces foamRun's semantics (initial and
    adjusted time step, step order, writing).

    The session is the implementation behind the C API (api/gpufv.h). It is
    UI-ready: every state change, step, write and command acknowledgement is
    an event; commands are applied only at step boundaries; status queries
    read a snapshot and never block the solver.

    State machine:

        CREATED -> LOADED -> READY <-> RUNNING <-> PAUSED
                                         |
                                  FINISHED / FAILED

\*---------------------------------------------------------------------------*/

#ifndef gpuFVSession_H
#define gpuFVSession_H

#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"
#include "surfaceFields.H"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "gpufv.h"
#include "gpufv/Engine.hpp"

#include "commandChannel.H"
#include "eventBus.H"
#include "runManifest.H"
#include "solverModule.H"

namespace Foam
{
namespace gpuFV
{

class Session
{
public:

    struct Options
    {
        int device = 0;
        std::string solver;
        long long maxSteps = -1;
        bool writeAtEnd = false;
        bool eventsFile = true;
        bool commandFile = true;
        bool log = true;
        bool functionObjects = false;
        bool checkRoundTrip = false;
        bool checkBoundaries = false;
        bool checkColumns = false;
        //- <case>/gpuFV/status.json at most every this many seconds (and at
        //  every state change); 0: every step; negative: not written
        double statusInterval = 5;
    };

    struct FieldEntry
    {
        std::string name;
        gpufv::FieldKind kind = gpufv::FieldKind::volScalar;
        int id = -1;                     //!< engine field id
        volScalarField* vs = nullptr;
        volVectorField* vv = nullptr;
        surfaceScalarField* ss = nullptr;
        bool write = true;               //!< copied back at write times
    };

private:

    Options options_;

    // State shared with API threads (guarded by mutex_)
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    gpufv_state state_ = GPUFV_STATE_CREATED;
    gpufv_status snapshot_ = {};
    bool pauseRequested_ = false;
    bool stopRequested_ = false;
    bool stopWrite_ = false;
    bool writeRequested_ = false;
    std::deque<nlohmann::json> pendingCommands_;
    std::thread worker_;
    bool workerActive_ = false;
    std::string workerError_;
    int workerErrorCode_ = 0;

    // Held by the time loop while it steps, writes or applies commands (not
    // while it waits in a pause), and by the API calls that read OpenFOAM
    // or engine state (get_field, queries). Recursive, so an event callback
    // on the loop thread may query. Lock order: stepMutex_ before mutex_.
    mutable std::recursive_mutex stepMutex_;

    // OpenFOAM objects
    std::vector<std::string> argStorage_;
    std::vector<char*> argPtrs_;
    int argc_ = 0;
    char** argv_ = nullptr;
    std::unique_ptr<argList> args_;
    std::unique_ptr<Time> runTime_;
    std::unique_ptr<fvMesh> mesh_;
    PtrList<volScalarField> scalarFields_;
    PtrList<volVectorField> vectorFields_;
    std::unique_ptr<surfaceScalarField> phi_;
    std::string caseDir_;
    word solverName_;

    // GPU
    std::unique_ptr<gpufv::Engine> engine_;
    std::vector<FieldEntry> fields_;
    autoPtr<solverModule> solver_;

    // Run bookkeeping
    EventBus events_;
    CommandChannel commandChannel_;
    RunManifest manifest_;
    bool loopStarted_ = false;
    bool perturbedForChecks_ = false;
    long long stepsDone_ = 0;
    double wallSeconds_ = 0;
    double secondsPerStep_ = -1;
    scalar deltaTFactor_ = 1.2;
    label nOuterCorrectors_ = 1;
    double meshClosure_ = -1;

    // The current step writes (scheduled or requested); set after
    // runTime++, before the solver runs
    bool writingThisStep_ = false;
    // Time index whose write-time-only diagnostics are on the GPU
    label diagnosticsTimeIndex_ = -1;
    // Time index of the last write (the start time counts as written): a
    // write at the end of the run is skipped when the last step wrote
    label lastWriteIndex_ = -1;
    // Engine fields when <case>/gpuFV/engine_fields.json was last written
    int fieldsReported_ = 0;
    // Last write of <case>/gpuFV/status.json
    std::chrono::steady_clock::time_point lastStatusWrite_{};


    // Private member functions

        void setState(gpufv_state s);
        gpufv_state state() const;
        void requireState(std::initializer_list<gpufv_state> allowed, const char* what) const;

        //- READY and no asynchronous run active (before starting a loop)
        void requireIdle(const char* what) const;

        void readFields();
        void prepareBoundaryCheckInputs();
        void runChecks();

        void runLoop(long long nSteps);
        void timeStep();
        void setInitialDeltaT();
        void adjustDeltaT();
        bool transient() const;

        void processCommands();
        //- Apply one command and emit its acknowledgement; false if it was
        //  rejected. Never throws on a malformed command.
        bool handleCommand(const nlohmann::json& command);
        void waitWhilePaused();

        void syncFieldsToHost();
        void writeNow();

        //- writeNow unless the current time index was written already
        void writeIfNotWritten();

        //- Throw (the run fails, the last write is kept) when the step
        //  went non-finite: a NaN/Inf residual in its solves or a
        //  non-finite or non-positive deltaT
        void checkFinite();

        //- <case>/gpuFV/engine_fields.json: the engine's fields with their
        //  estimated device bytes, when their number changed
        void reportEngineFields();
        void finishRun(const std::string& reason);
        void failRun(int code, const std::string& message);
        void updateSnapshot();

        //- Rewrite <case>/gpuFV/status.json (atomically) when the status
        //  interval has passed, or always when forced (state changes).
        //  Never throws: a failed write only skips that update.
        void writeStatus(bool force);

        nlohmann::json statusJson() const;
        nlohmann::json meshJson() const;
        nlohmann::json fieldsJson() const;
        nlohmann::json deviceJson() const;
        nlohmann::json caseJson() const;


public:

    Session();
    ~Session();

    Session(const Session&) = delete;
    void operator=(const Session&) = delete;


    // API

        void setOption(const std::string& key, const std::string& value);
        void loadCase(const std::string& caseDir);
        void initialize();

        void step(long long n);
        void run();
        void runAsync();

        //- Wait for an asynchronous run; false on timeout. The outcome of
        //  the run is available from workerResult().
        bool wait(double timeoutSeconds);

        //- gpufv_code and message of the last asynchronous run (0 if ok)
        std::pair<int, std::string> workerResult() const;

        void pause();
        void resume();
        void stop(bool writeFields);
        void requestWrite();
        void command(const std::string& jsonText);

        gpufv_status status() const;
        std::string query(const std::string& what) const;
        void getField(const std::string& name, double* values, std::size_t n);

        int subscribe(EventBus::Callback callback, void* userData);
        bool unsubscribe(int id);


    // Access for solver modules

        Time& runTime()
        {
            return *runTime_;
        }

        fvMesh& mesh()
        {
            return *mesh_;
        }

        gpufv::Engine& engine()
        {
            return *engine_;
        }

        EventBus& events()
        {
            return events_;
        }

        //- Whether the current step writes its fields: OpenFOAM's
        //  writeTime() or a requested write. Solver modules use it for
        //  write-time-only diagnostics instead of runTime().writeTime().
        bool writingThisStep() const
        {
            return writingThisStep_;
        }

        const std::vector<FieldEntry>& fields() const
        {
            return fields_;
        }

        //- Engine id of the flux phi. A case without one gets OpenFOAM's
        //  incompressible default, linearInterpolate(U) & Sf, computed by
        //  OpenFOAM, uploaded and written with the other fields.
        int ensureFlux(const word& UName);

        //- Take a field a solver module creates (e.g. p of the VoF
        //  solvers), upload it and copy it back at write times; returns
        //  its engine id
        int addOutputField(volScalarField* field);

        int addOutputField(volVectorField* field);
};

//- Name of a state, for events and JSON
const char* stateName(gpufv_state s);

} // namespace gpuFV
} // namespace Foam

#endif
