/*---------------------------------------------------------------------------*\
    gpuFV API contract test

    A client written only against api/gpufv.h, exercising what a UI needs:
    lifecycle, queries, synchronous and asynchronous runs, pause/resume,
    commands through the API and through the command file, field access
    while paused, stopping with a write, error codes, and the consistency
    of the event stream with the events file and the run manifest.

    Usage: gpufvApiTest <case directory (a disposable copy)>
\*---------------------------------------------------------------------------*/

#include <chrono>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "gpufv.h"

using json = nlohmann::json;

namespace
{

int failures = 0;
int checks = 0;

#define CHECK(cond)                                                           \
    do {                                                                      \
        checks++;                                                             \
        if (!(cond)) {                                                        \
            failures++;                                                       \
            std::printf("FAILED line %d: %s\n", __LINE__, #cond);             \
        }                                                                     \
    } while (0)

struct Collector
{
    std::mutex mutex;
    std::vector<json> events;
};

void collect(const char* text, void* user)
{
    Collector& c = *static_cast<Collector*>(user);
    std::lock_guard<std::mutex> lock(c.mutex);
    c.events.push_back(json::parse(text));
}

std::vector<json> eventsOf(Collector& c, const std::string& type)
{
    std::lock_guard<std::mutex> lock(c.mutex);
    std::vector<json> out;
    for (const json& e : c.events)
    {
        if (e["type"] == type) out.push_back(e);
    }
    return out;
}

gpufv_state stateOf(gpufv_session* s)
{
    gpufv_status st;
    gpufv_session_get_status(s, &st);
    return st.state;
}

bool waitForState(gpufv_session* s, gpufv_state target, double seconds)
{
    const auto end =
        std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (std::chrono::steady_clock::now() < end)
    {
        if (stateOf(s) == target) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return stateOf(s) == target;
}

//- A JSON query. The text can grow between the size probe and the read
//  while a run steps (e.g. "case" has the current time), so a too-small
//  buffer is retried with the new size, as gpufv.h asks of clients.
json query(gpufv_session* s, const char* what)
{
    size_t needed = 0;
    gpufv_session_query(s, what, nullptr, 0, &needed);
    for (int attempt = 0; attempt < 10; attempt++)
    {
        const size_t probed = needed;
        std::string buf(needed + 64, '\0');
        const gpufv_code c = gpufv_session_query(s, what, &buf[0], buf.size(), &needed);
        if (c == GPUFV_OK)
        {
            if (needed != probed)
            {
                std::fprintf(stderr, "gpufvApiTest: query %s changed size between calls (%zu -> %zu)\n",
                             what, probed, needed);
            }
            return json::parse(buf.c_str());
        }
        if (c != GPUFV_ERR_INVALID_ARGUMENT || needed <= buf.size())
        {
            std::fprintf(stderr, "gpufvApiTest: query %s failed (code %d)\n", what, int(c));
            return json();
        }
        std::fprintf(stderr, "gpufvApiTest: query %s grew to %zu bytes: retried\n", what, needed);
    }
    std::fprintf(stderr, "gpufvApiTest: query %s kept growing\n", what);
    return json();
}

void appendCommand(const std::string& file, const json& command)
{
    std::ofstream out(file, std::ios::app);
    out << command.dump() << '\n';
}

} // namespace


int main(int argc, char* argv[])
{
    if (argc != 2)
    {
        std::printf("Usage: gpufvApiTest <case copy>\n");
        return 2;
    }
    const std::string caseDir = argv[1];

    // Version
    int major = -1, minor = -1;
    gpufv_api_version(&major, &minor);
    CHECK(major == GPUFV_API_VERSION_MAJOR && minor >= GPUFV_API_VERSION_MINOR);
    CHECK(std::string(gpufv_engine_version()).size() > 0);

    // A case that does not exist: an error code, not a dead process
    {
        gpufv_session* bad = nullptr;
        CHECK(gpufv_session_create(&bad) == GPUFV_OK);
        gpufv_session_set_option(bad, "log", "no");
        const gpufv_code c = gpufv_session_load_case(bad, "/nonexistent/case");
        CHECK(c != GPUFV_OK);
        CHECK(std::string(gpufv_last_error(bad)).size() > 0);
        gpufv_session_destroy(bad);
    }

    gpufv_session* s = nullptr;
    CHECK(gpufv_session_create(&s) == GPUFV_OK);
    CHECK(stateOf(s) == GPUFV_STATE_CREATED);

    Collector events;
    int sub = -1;
    CHECK(gpufv_session_subscribe(s, collect, &events, &sub) == GPUFV_OK);

    CHECK(gpufv_session_set_option(s, "solver", "none") == GPUFV_OK);
    CHECK(gpufv_session_set_option(s, "log", "no") == GPUFV_OK);
    CHECK(gpufv_session_set_option(s, "bogus", "1") == GPUFV_ERR_INVALID_ARGUMENT);

    // Calls in the wrong state
    CHECK(gpufv_session_step(s, 1) == GPUFV_ERR_INVALID_STATE);
    CHECK(gpufv_session_initialize(s) == GPUFV_ERR_INVALID_STATE);

    CHECK(gpufv_session_load_case(s, caseDir.c_str()) == GPUFV_OK);
    CHECK(stateOf(s) == GPUFV_STATE_LOADED);
    CHECK(gpufv_session_set_option(s, "device", "0") == GPUFV_ERR_INVALID_STATE);

    CHECK(gpufv_session_initialize(s) == GPUFV_OK);
    CHECK(stateOf(s) == GPUFV_STATE_READY);

    // Queries
    const json mesh = query(s, "mesh");
    CHECK(mesh.value("cells", 0) > 0);
    CHECK(mesh["patches"].size() > 0);
    const json fields = query(s, "fields");
    CHECK(fields.is_array() && fields.size() > 0);
    const json device = query(s, "device");
    CHECK(device.contains("name") && device.contains("total_memory"));
    const json caseInfo = query(s, "case");
    CHECK(caseInfo.value("solver", "") == "none");
    CHECK(query(s, "run").value("status", "") == "ready");
    {
        char small[4];
        size_t needed = 0;
        CHECK
        (
            gpufv_session_query(s, "mesh", small, sizeof(small), &needed)
         == GPUFV_ERR_INVALID_ARGUMENT
        );
        CHECK(needed > sizeof(small));
    }
    CHECK(gpufv_session_query(s, "nope", nullptr, 0, nullptr) == GPUFV_ERR_INVALID_ARGUMENT);

    // Field access
    const long long nCells = mesh.value("cells", 0LL);
    std::vector<double> T0(nCells), T1(nCells);
    CHECK(gpufv_session_get_field(s, "Temperature", T0.data(), T0.size()) == GPUFV_OK);
    CHECK(gpufv_session_get_field(s, "Temperature", T0.data(), 3) == GPUFV_ERR_INVALID_ARGUMENT);
    CHECK(gpufv_session_get_field(s, "noField", T0.data(), T0.size()) == GPUFV_ERR_NOT_FOUND);

    // Synchronous steps
    CHECK(gpufv_session_step(s, 3) == GPUFV_OK);
    gpufv_status st;
    gpufv_session_get_status(s, &st);
    CHECK(st.state == GPUFV_STATE_READY);
    CHECK(st.steps_done == 3);
    CHECK(st.time > 0 && st.delta_t > 0);
    CHECK(eventsOf(events, "step").size() == 3);
    CHECK(eventsOf(events, "run_started").size() == 1);

    // Time step growth: foamRun's min(1.2*deltaT, maxDeltaT)
    {
        const std::vector<json> steps = eventsOf(events, "step");
        for (std::size_t i = 1; i < steps.size(); i++)
        {
            const double prev = steps[i - 1]["delta_t"];
            const double cur = steps[i]["delta_t"];
            CHECK(cur <= 1.2*prev*(1 + 1e-12));
        }
    }

    // Device allocations before the run: the time loop must not allocate
    const long long allocationsBefore =
        query(s, "device").value("gpufv_allocations", -1LL);
    CHECK(query(s, "mesh").value("max_cell_closure", 1.0) < 1e-10);

    // Asynchronous run, pause through the API
    CHECK(gpufv_session_run_async(s) == GPUFV_OK);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    CHECK(gpufv_session_pause(s) == GPUFV_OK);
    CHECK(waitForState(s, GPUFV_STATE_PAUSED, 10));

    gpufv_session_get_status(s, &st);
    const long long pausedAt = st.steps_done;
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    gpufv_session_get_status(s, &st);
    CHECK(st.steps_done == pausedAt);  // really paused

    // Field access while paused; the pass-through solver changes nothing
    CHECK(gpufv_session_get_field(s, "Temperature", T1.data(), T1.size()) == GPUFV_OK);
    CHECK(T0 == T1);

    // No second time loop while one is paused (it would step the same
    // engine from two threads after resume; run_async used to hang)
    CHECK(gpufv_session_step(s, 1) == GPUFV_ERR_INVALID_STATE);
    CHECK(gpufv_session_run(s) == GPUFV_ERR_INVALID_STATE);
    CHECK(gpufv_session_run_async(s) == GPUFV_ERR_INVALID_STATE);
    CHECK(stateOf(s) == GPUFV_STATE_PAUSED);

    // A badly typed flow command through the API: an error code, the run
    // goes on
    CHECK
    (
        gpufv_session_command
        (
            s, R"({"id": "api-2", "command": "stop", "args": {"write": "yes"}})"
        )
     == GPUFV_ERR_INVALID_ARGUMENT
    );
    CHECK(std::string(gpufv_last_error(s)).find("rejected") != std::string::npos);
    CHECK(stateOf(s) == GPUFV_STATE_PAUSED);

    // Write request through a JSON command, then resume
    CHECK
    (
        gpufv_session_command(s, R"({"id": "api-1", "command": "write"})")
     == GPUFV_OK
    );
    CHECK(gpufv_session_command(s, "not json") == GPUFV_ERR_INVALID_ARGUMENT);
    CHECK(gpufv_session_resume(s) == GPUFV_OK);
    CHECK(waitForState(s, GPUFV_STATE_RUNNING, 10));

    // Pause and resume through the command file, as an external UI would
    const std::string commandFile = caseDir + "/gpuFV/commands.jsonl";
    appendCommand(commandFile, {{"id", "file-1"}, {"command", "pause"}});
    CHECK(waitForState(s, GPUFV_STATE_PAUSED, 10));
    appendCommand(commandFile, {{"id", "file-2"}, {"command", "resume"}});
    CHECK(waitForState(s, GPUFV_STATE_RUNNING, 10));
    appendCommand(commandFile, {{"id", "file-3"}, {"command", "frobnicate"}});

    // Badly typed lines in the command file: rejected, the run survives
    appendCommand
    (
        commandFile,
        {{"id", "file-4"}, {"command", "stop"}, {"args", {{"write", "yes"}}}}
    );
    appendCommand(commandFile, {{"id", "file-5"}, {"command", "write"}, {"args", 5}});
    appendCommand(commandFile, {{"id", "file-6"}, {"command", 5}});
    appendCommand(commandFile, {{"id", "file-7"}, {"invalid", 3}});
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    CHECK(stateOf(s) == GPUFV_STATE_RUNNING);

    // Queries that read OpenFOAM state while running (wait for a step
    // boundary)
    CHECK(query(s, "case").value("solver", "") == "none");
    CHECK(query(s, "run").value("status", "") == "running");
    CHECK(query(s, "fields").is_array());

    // Stop with a final write
    CHECK(gpufv_session_stop(s, 1) == GPUFV_OK);
    CHECK(gpufv_session_wait(s, 30) == GPUFV_OK);
    CHECK(stateOf(s) == GPUFV_STATE_FINISHED);
    CHECK(gpufv_session_run_async(s) == GPUFV_ERR_INVALID_STATE);
    CHECK
    (
        query(s, "device").value("gpufv_allocations", -2LL) == allocationsBefore
    );

    // Command acknowledgements
    std::set<std::string> accepted, rejected;
    for (const json& e : eventsOf(events, "command"))
    {
        const std::string id = e["id"].is_string() ? e["id"].get<std::string>() : "";
        (e["status"] == "accepted" ? accepted : rejected).insert(id);
    }
    CHECK(accepted.count("api-1") == 1);
    CHECK(accepted.count("file-1") == 1);
    CHECK(accepted.count("file-2") == 1);
    CHECK(rejected.count("file-3") == 1);
    CHECK(rejected.count("api-2") == 1);
    CHECK(rejected.count("file-4") == 1);
    CHECK(rejected.count("file-5") == 1);
    CHECK(rejected.count("file-6") == 1);
    CHECK(rejected.count("file-7") == 1);

    // Writes: the requested one and the final forced one
    const std::vector<json> writes = eventsOf(events, "write");
    CHECK(writes.size() >= 2);

    const std::vector<json> finished = eventsOf(events, "run_finished");
    CHECK(finished.size() == 1);
    CHECK(!finished.empty() && finished[0]["reason"] == "stopped");

    // Event stream: common fields and contiguous sequence numbers
    std::vector<json> all;
    {
        std::lock_guard<std::mutex> lock(events.mutex);
        all = events.events;
    }
    bool wellFormed = true;
    for (std::size_t i = 0; i < all.size(); i++)
    {
        const json& e = all[i];
        wellFormed = wellFormed
         && e.value("schema", "") == "gpufv.event/1"
         && e.contains("type") && e.contains("wall_time")
         && e.value("seq", 0LL)
         == all[0].value("seq", 0LL) + static_cast<long long>(i);
    }
    CHECK(wellFormed);

    // The events file holds the same events; the manifest is final
    const json run = query(s, "run");
    CHECK(run.value("status", "") == "finished");
    CHECK(run["result"].value("reason", "") == "stopped");
    const std::string runDir =
        caseDir + "/gpuFV/runs/" + run.value("id", std::string());
    {
        std::ifstream in(runDir + "/events.jsonl");
        std::string line;
        long long n = 0;
        while (std::getline(in, line)) n++;
        // The file also has events emitted before this client subscribed
        CHECK(n >= static_cast<long long>(all.size()));

        std::ifstream manifest(runDir + "/run.json");
        const json m = json::parse(manifest, nullptr, false);
        CHECK(!m.is_discarded() && m.value("status", "") == "finished");
        CHECK(m["timing"].value("steps", 0LL) > 0);
    }

    CHECK(gpufv_session_unsubscribe(s, sub) == GPUFV_OK);
    CHECK(gpufv_session_unsubscribe(s, sub) == GPUFV_ERR_NOT_FOUND);

    gpufv_session_destroy(s);

    std::printf
    (
        "gpufvApiTest: %d checks, %d failed, %zu events\n",
        checks, failures, all.size()
    );
    return failures ? 1 : 0;
}
