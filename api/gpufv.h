/*
 * gpufv.h: the stable C API of gpuFV.
 *
 * Every frontend (the gpuFVRun CLI, Python bindings, a future UI) talks to
 * the solver only through this header. The API is versioned with semantic
 * versioning: GPUFV_API_VERSION_MAJOR changes on incompatible changes, the
 * minor version when functions are added.
 *
 * Conventions
 *  - All functions return a gpufv_code; on failure gpufv_last_error()
 *    returns the message of the most recent failure on that session.
 *  - Structured data (status details, field lists, events, commands) is
 *    exchanged as UTF-8 JSON text; the schemas are in schemas/.
 *  - A session runs one OpenFOAM case on one GPU. Calls on one session must
 *    not be made concurrently from several threads, except: get_status,
 *    command, pause, resume, stop, request_write, query, get_field and
 *    last_error, which are safe while an asynchronous run is in progress.
 *    query (other than "status") and get_field wait for the current step to
 *    finish; get_field is rejected unless the run is paused or not running.
 *  - step, run and run_async start a time loop only from the READY state
 *    (not while another loop is running or paused).
 *  - Event callbacks run on the solver thread: keep them short.
 */

#ifndef GPUFV_H
#define GPUFV_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GPUFV_API_VERSION_MAJOR 0
#define GPUFV_API_VERSION_MINOR 1

typedef struct gpufv_session gpufv_session;

typedef enum gpufv_code
{
    GPUFV_OK = 0,
    GPUFV_ERR_CUDA = 1,
    GPUFV_ERR_INVALID_ARGUMENT = 2,
    GPUFV_ERR_UNSUPPORTED = 3,
    GPUFV_ERR_NOT_FOUND = 4,
    GPUFV_ERR_INVALID_STATE = 5,
    GPUFV_ERR_INTERNAL = 6,
    GPUFV_ERR_OPENFOAM = 7,    /* OpenFOAM reported a fatal error */
    GPUFV_ERR_TIMEOUT = 8
} gpufv_code;

typedef enum gpufv_state
{
    GPUFV_STATE_CREATED = 0,      /* session exists, no case */
    GPUFV_STATE_LOADED = 1,       /* case read, nothing on the GPU yet */
    GPUFV_STATE_READY = 2,        /* mesh and fields on the GPU */
    GPUFV_STATE_RUNNING = 3,
    GPUFV_STATE_PAUSED = 4,
    GPUFV_STATE_FINISHED = 5,     /* reached endTime, a step limit or stop */
    GPUFV_STATE_FAILED = 6
} gpufv_state;

typedef struct gpufv_status
{
    gpufv_state state;
    long long time_index;       /* OpenFOAM time index */
    long long steps_done;       /* steps run by this session */
    double time;                /* current simulation time */
    double delta_t;
    double end_time;
    double wall_seconds;        /* wall time spent stepping */
    double seconds_per_step;    /* moving average */
    double eta_seconds;         /* estimate to endTime, < 0 if unknown */
    size_t device_bytes_used;   /* bytes held by gpuFV on the device */
    size_t device_bytes_free;
    int last_error;             /* gpufv_code of the last failure */
} gpufv_status;

/* Event callback: one JSON event per call (see schemas/events.json) */
typedef void (*gpufv_event_callback)(const char* event_json, void* user_data);


/* ---- Version ---------------------------------------------------------- */

void gpufv_api_version(int* major, int* minor);

/* Version of the engine library (core + session), e.g. "0.1.0" */
const char* gpufv_engine_version(void);


/* ---- Session lifecycle ------------------------------------------------- */

gpufv_code gpufv_session_create(gpufv_session** session);

/* Stops a running session if needed and releases everything */
void gpufv_session_destroy(gpufv_session* session);

/*
 * Message of the most recent failure on this session ("" if none). The
 * text is a copy owned by the calling thread, valid until that thread calls
 * gpufv_last_error again.
 */
const char* gpufv_last_error(const gpufv_session* session);

/*
 * Options, set before gpufv_session_load_case:
 *   "device"            CUDA device index (default "0")
 *   "solver"            solver name; default: the controlDict "solver" entry
 *   "max_steps"         stop after this many steps (default unlimited)
 *   "write_at_end"      "yes": write fields at the end of the run (max_steps,
 *                       or endTime off the write times) unless the last
 *                       step wrote
 *   "events_file"       "yes"/"no": write events.jsonl (default "yes")
 *   "command_file"      "yes"/"no": poll gpuFV/commands.jsonl (default "yes")
 *   "log"               "yes"/"no": OpenFOAM-style log on stdout (default "yes")
 *   "function_objects"  "yes"/"no": run controlDict functions (default "no")
 *   "status_interval"   seconds between rewrites of <case>/gpuFV/status.json
 *                       (schemas/status.json; also at every state change and
 *                       write step); "0": every step; negative: not written
 *                       (default "5")
 *   "check"            comma-separated self-checks run by
 *                       gpufv_session_initialize: "roundtrip" (GPU <->
 *                       OpenFOAM values, incl. the write path), "boundaries"
 *                       (boundary conditions vs OpenFOAM; perturbs the
 *                       in-memory inputs, so the session cannot run after),
 *                       "columns" (beam ray-trace columns vs beamWeldFoam)
 */
gpufv_code gpufv_session_set_option
(
    gpufv_session* session,
    const char* key,
    const char* value
);

/* Read the OpenFOAM case (mesh, fields, dictionaries) */
gpufv_code gpufv_session_load_case(gpufv_session* session, const char* case_dir);

/* Upload mesh and fields to the GPU and set up the solver */
gpufv_code gpufv_session_initialize(gpufv_session* session);


/* ---- Running ------------------------------------------------------------ */

/* Run n time steps on the calling thread (stops early at endTime) */
gpufv_code gpufv_session_step(gpufv_session* session, long long n);

/* Run to the end on the calling thread */
gpufv_code gpufv_session_run(gpufv_session* session);

/* Run to the end on a worker thread; returns immediately */
gpufv_code gpufv_session_run_async(gpufv_session* session);

/* Wait for an asynchronous run; timeout_seconds < 0 waits forever */
gpufv_code gpufv_session_wait(gpufv_session* session, double timeout_seconds);

/* Pause/resume at the next step boundary */
gpufv_code gpufv_session_pause(gpufv_session* session);
gpufv_code gpufv_session_resume(gpufv_session* session);

/* Stop at the next step boundary, optionally writing the fields */
gpufv_code gpufv_session_stop(gpufv_session* session, int write_fields);

/* Write the fields at the next step boundary */
gpufv_code gpufv_session_request_write(gpufv_session* session);

/* Submit a command as JSON (see schemas/commands.json) */
gpufv_code gpufv_session_command(gpufv_session* session, const char* command_json);


/* ---- Queries ------------------------------------------------------------ */

gpufv_code gpufv_session_get_status(gpufv_session* session, gpufv_status* status);

/*
 * JSON queries: what = "status", "mesh", "fields", "device", "case",
 * "run". The text is written to buffer (always NUL-terminated when size >
 * 0); *needed receives the full length + 1. Returns
 * GPUFV_ERR_INVALID_ARGUMENT if the buffer was too small.
 */
gpufv_code gpufv_session_query
(
    gpufv_session* session,
    const char* what,
    char* buffer,
    size_t size,
    size_t* needed
);

/*
 * Copy the internal (cell) values of a field into values (interleaved for
 * vectors). n_values must equal n_components*n_cells. Not allowed while
 * running (pause first).
 */
gpufv_code gpufv_session_get_field
(
    gpufv_session* session,
    const char* name,
    double* values,
    size_t n_values
);


/* ---- Events ------------------------------------------------------------- */

gpufv_code gpufv_session_subscribe
(
    gpufv_session* session,
    gpufv_event_callback callback,
    void* user_data,
    int* subscription
);

gpufv_code gpufv_session_unsubscribe(gpufv_session* session, int subscription);

#ifdef __cplusplus
}
#endif

#endif
