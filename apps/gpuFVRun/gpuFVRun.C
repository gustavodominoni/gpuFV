/*---------------------------------------------------------------------------*\
    gpuFV

Application
    gpuFVRun

Description
    Command-line frontend of gpuFV: runs an OpenFOAM case on the GPU.
    Uses only the public C API (api/gpufv.h), like any other frontend.

Usage
    gpuFVRun [options]

      -case <dir>         case directory (default: current directory)
      -solver <name>      GPU solver (default: controlDict 'solver' entry)
      -steps <n>          stop after n time steps
      -writeAtEnd         write the fields at the end of the run (step limit,
                          or endTime off the write times) unless the last
                          step wrote
      -device <n>         CUDA device (default 0)
      -check <list>       run self-checks and exit: roundtrip,boundaries
      -functionObjects    run the controlDict functions (off by default:
                          they would see stale host fields)
      -noEventsFile       do not write events.jsonl
      -noCommandFile      do not poll gpuFV/commands.jsonl
      -statusInterval <s> rewrite gpuFV/status.json at most every s seconds
                          (default 5; 0 every step; negative: not written)
      -quiet              no OpenFOAM-style log
      -help

    Ctrl+C stops at the next step boundary and writes the fields.

\*---------------------------------------------------------------------------*/

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "gpufv.h"

namespace
{

std::atomic<bool> interrupted(false);

void onSignal(int)
{
    interrupted = true;
}

void usage(const char* exe)
{
    std::printf
    (
        "Usage: %s [-case dir] [-solver name] [-steps n] [-writeAtEnd]\n"
        "       [-device n] [-check roundtrip,boundaries] [-functionObjects]\n"
        "       [-noEventsFile] [-noCommandFile] [-statusInterval s] [-quiet]\n"
        "       [-help]\n",
        exe
    );
}

//- Print the events a terminal user needs beyond the OpenFOAM-style log
void onEvent(const char* text, void*)
{
    const nlohmann::json e = nlohmann::json::parse(text, nullptr, false);
    if (e.is_discarded())
    {
        return;
    }
    const std::string type = e.value("type", "");

    if (type == "check" && e.value("check", "") == "columns")
    {
        std::printf
        (
            "\nSelf-check 'columns': %s (%lld columns, %lld differ from"
            " beamWeldFoam's)\n",
            e.value("passed", false) ? "passed" : "FAILED",
            e.value("columns", 0LL),
            e.value("differing_columns", 0LL)
        );
    }
    else if (type == "check")
    {
        std::printf("\nSelf-check '%s':\n", e.value("check", "").c_str());
        for (const auto& r : e["results"])
        {
            std::printf
            (
                "    %-16s %10lld values, %lld differ",
                r.value("field", "").c_str(),
                r.value("values", 0LL),
                r.value("mismatches", 0LL)
            );
            if (r.value("mismatches", 0LL) != 0)
            {
                std::printf
                (
                    " (max rel diff %.3g)", r.value("max_rel_diff", 0.0)
                );
            }
            std::printf("\n");

            if (r.contains("patches"))
            {
                for (const auto& p : r["patches"])
                {
                    std::printf
                    (
                        "        %-14s %-28s %8lld values, %lld differ\n",
                        p.value("patch", "").c_str(),
                        p.value("type", "").c_str(),
                        p.value("values", 0LL),
                        p.value("mismatches", 0LL)
                    );
                }
            }
        }
    }
    else if (type == "command")
    {
        std::printf
        (
            "Command %s: %s %s\n",
            e.value("command", "").c_str(),
            e.value("status", "").c_str(),
            e.value("message", "").c_str()
        );
    }
    else if (type == "error")
    {
        std::fprintf
        (
            stderr, "\ngpuFV error %d: %s\n",
            e.value("code", 0), e.value("message", "").c_str()
        );
    }
    else if (type == "case_loaded")
    {
        std::printf
        (
            "gpuFV run %s\n    record: %s\n    commands: %s\n\n",
            e.value("run_id", "").c_str(),
            e.value("run_dir", "").c_str(),
            e.value("command_file", "").c_str()
        );
    }
    std::fflush(stdout);
}

int fail(gpufv_session* s, const char* what, const gpufv_code code)
{
    std::fprintf
    (
        stderr, "gpuFVRun: %s failed (code %d): %s\n",
        what, int(code), gpufv_last_error(s)
    );
    gpufv_session_destroy(s);
    return 1;
}

} // namespace


int main(int argc, char* argv[])
{
    std::string caseDir = ".";
    std::vector<std::pair<std::string, std::string>> options;
    bool checkOnly = false;

    for (int i = 1; i < argc; i++)
    {
        const std::string a = argv[i];
        auto next = [&]() -> std::string
        {
            if (i + 1 >= argc)
            {
                std::fprintf(stderr, "gpuFVRun: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };

        if (a == "-case") caseDir = next();
        else if (a == "-solver") options.push_back({"solver", next()});
        else if (a == "-steps") options.push_back({"max_steps", next()});
        else if (a == "-writeAtEnd") options.push_back({"write_at_end", "yes"});
        else if (a == "-device") options.push_back({"device", next()});
        else if (a == "-check")
        {
            options.push_back({"check", next()});
            checkOnly = true;
        }
        else if (a == "-functionObjects") options.push_back({"function_objects", "yes"});
        else if (a == "-noEventsFile") options.push_back({"events_file", "no"});
        else if (a == "-noCommandFile") options.push_back({"command_file", "no"});
        else if (a == "-statusInterval") options.push_back({"status_interval", next()});
        else if (a == "-quiet") options.push_back({"log", "no"});
        else if (a == "-help" || a == "--help" || a == "-h")
        {
            usage(argv[0]);
            return 0;
        }
        else
        {
            std::fprintf(stderr, "gpuFVRun: unknown option %s\n", a.c_str());
            usage(argv[0]);
            return 2;
        }
    }

    int apiMajor = 0, apiMinor = 0;
    gpufv_api_version(&apiMajor, &apiMinor);
    if (apiMajor != GPUFV_API_VERSION_MAJOR)
    {
        std::fprintf(stderr, "gpuFVRun: incompatible gpuFV API %d.%d\n",
                     apiMajor, apiMinor);
        return 1;
    }

    gpufv_session* s = nullptr;
    if (gpufv_session_create(&s) != GPUFV_OK)
    {
        std::fprintf(stderr, "gpuFVRun: cannot create a session\n");
        return 1;
    }

    gpufv_session_subscribe(s, onEvent, nullptr, nullptr);

    for (const auto& [key, value] : options)
    {
        const gpufv_code c = gpufv_session_set_option(s, key.c_str(), value.c_str());
        if (c != GPUFV_OK)
        {
            return fail(s, "option", c);
        }
    }

    gpufv_code code = gpufv_session_load_case(s, caseDir.c_str());
    if (code != GPUFV_OK)
    {
        return fail(s, "load_case", code);
    }

    // After load_case: OpenFOAM installs its own signal handlers there
    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);

    code = gpufv_session_initialize(s);
    if (code != GPUFV_OK)
    {
        return fail(s, "initialize", code);
    }

    if (checkOnly)
    {
        std::printf("\nSelf-checks passed\n");
        gpufv_session_destroy(s);
        return 0;
    }

    code = gpufv_session_run_async(s);
    if (code != GPUFV_OK)
    {
        return fail(s, "run", code);
    }

    bool stopSent = false;
    for (;;)
    {
        code = gpufv_session_wait(s, 0.25);
        if (code != GPUFV_ERR_TIMEOUT)
        {
            break;
        }
        if (interrupted && !stopSent)
        {
            std::printf("\nInterrupted: stopping at the next step and writing\n");
            gpufv_session_stop(s, 1);
            stopSent = true;
        }
    }

    if (code != GPUFV_OK)
    {
        return fail(s, "run", code);
    }

    // The run's average s/step last (scripts read the last "N s/step");
    // seconds_per_step is a moving average, so it carries the final write
    gpufv_status st;
    gpufv_session_get_status(s, &st);
    std::printf
    (
        "gpuFV: %lld steps, %.3f s stepping (last steps %.3g s/step),"
        " %.4g s/step\n",
        st.steps_done, st.wall_seconds, st.seconds_per_step,
        st.steps_done > 0 ? st.wall_seconds/double(st.steps_done) : 0.0
    );

    gpufv_session_destroy(s);
    return 0;
}
