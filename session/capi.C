// Implementation of the C API (api/gpufv.h) on top of Foam::gpuFV::Session.
// Every entry point converts exceptions into a gpufv_code and records the
// message for gpufv_last_error().

#include "gpuFVSession.H"

#include <cstring>
#include <mutex>
#include <string>

#include "gpufv.h"
#include "gpufv/Error.hpp"

struct gpufv_session
{
    std::unique_ptr<Foam::gpuFV::Session> impl;
    mutable std::mutex errorMutex;
    std::string lastError;

    gpufv_code fail(const gpufv_code code, const std::string& message)
    {
        std::lock_guard<std::mutex> lock(errorMutex);
        lastError = message;
        return code;
    }
};

namespace
{

template<class F>
gpufv_code guard(gpufv_session* s, F&& f)
{
    if (!s || !s->impl)
    {
        return GPUFV_ERR_INVALID_ARGUMENT;
    }
    try
    {
        f(*s->impl);
        return GPUFV_OK;
    }
    catch (const gpufv::Error& e)
    {
        return s->fail(static_cast<gpufv_code>(e.code()), e.what());
    }
    catch (const Foam::error& e)
    {
        return s->fail(GPUFV_ERR_OPENFOAM, e.message());
    }
    catch (const std::exception& e)
    {
        return s->fail(GPUFV_ERR_INTERNAL, e.what());
    }
    catch (...)
    {
        return s->fail(GPUFV_ERR_INTERNAL, "unknown exception");
    }
}

} // namespace


extern "C"
{

void gpufv_api_version(int* major, int* minor)
{
    if (major) *major = GPUFV_API_VERSION_MAJOR;
    if (minor) *minor = GPUFV_API_VERSION_MINOR;
}


const char* gpufv_engine_version(void)
{
    return gpufv::coreVersion();
}


gpufv_code gpufv_session_create(gpufv_session** session)
{
    if (!session)
    {
        return GPUFV_ERR_INVALID_ARGUMENT;
    }
    try
    {
        gpufv_session* s = new gpufv_session;
        s->impl.reset(new Foam::gpuFV::Session);
        *session = s;
        return GPUFV_OK;
    }
    catch (...)
    {
        *session = nullptr;
        return GPUFV_ERR_INTERNAL;
    }
}


void gpufv_session_destroy(gpufv_session* session)
{
    if (session)
    {
        try
        {
            session->impl.reset();
        }
        catch (...)
        {}
        delete session;
    }
}


const char* gpufv_last_error(const gpufv_session* session)
{
    if (!session)
    {
        return "invalid session";
    }
    // A per-thread copy: another thread's failure may replace lastError
    // while the caller reads the returned text. Valid until this thread's
    // next gpufv_last_error call.
    thread_local std::string copy;
    {
        std::lock_guard<std::mutex> lock(session->errorMutex);
        copy = session->lastError;
    }
    return copy.c_str();
}


gpufv_code gpufv_session_set_option
(
    gpufv_session* session,
    const char* key,
    const char* value
)
{
    return guard
    (
        session,
        [&](Foam::gpuFV::Session& s)
        {
            if (!key || !value)
            {
                throw gpufv::Error
                (
                    gpufv::ErrorCode::invalidArgument, "null key or value"
                );
            }
            s.setOption(key, value);
        }
    );
}


gpufv_code gpufv_session_load_case(gpufv_session* session, const char* caseDir)
{
    return guard
    (
        session,
        [&](Foam::gpuFV::Session& s)
        {
            if (!caseDir)
            {
                throw gpufv::Error
                (
                    gpufv::ErrorCode::invalidArgument, "null case directory"
                );
            }
            s.loadCase(caseDir);
        }
    );
}


gpufv_code gpufv_session_initialize(gpufv_session* session)
{
    return guard(session, [](Foam::gpuFV::Session& s) { s.initialize(); });
}


gpufv_code gpufv_session_step(gpufv_session* session, const long long n)
{
    return guard(session, [n](Foam::gpuFV::Session& s) { s.step(n); });
}


gpufv_code gpufv_session_run(gpufv_session* session)
{
    return guard(session, [](Foam::gpuFV::Session& s) { s.run(); });
}


gpufv_code gpufv_session_run_async(gpufv_session* session)
{
    return guard(session, [](Foam::gpuFV::Session& s) { s.runAsync(); });
}


gpufv_code gpufv_session_wait(gpufv_session* session, const double timeout)
{
    bool finished = false;
    const gpufv_code code = guard
    (
        session,
        [&](Foam::gpuFV::Session& s) { finished = s.wait(timeout); }
    );
    if (code != GPUFV_OK)
    {
        return code;
    }
    if (!finished)
    {
        return session->fail(GPUFV_ERR_TIMEOUT, "run still in progress");
    }
    const std::pair<int, std::string> result = session->impl->workerResult();
    if (result.first)
    {
        return session->fail(static_cast<gpufv_code>(result.first), result.second);
    }
    return GPUFV_OK;
}


gpufv_code gpufv_session_pause(gpufv_session* session)
{
    return guard(session, [](Foam::gpuFV::Session& s) { s.pause(); });
}


gpufv_code gpufv_session_resume(gpufv_session* session)
{
    return guard(session, [](Foam::gpuFV::Session& s) { s.resume(); });
}


gpufv_code gpufv_session_stop(gpufv_session* session, const int writeFields)
{
    return guard
    (
        session,
        [writeFields](Foam::gpuFV::Session& s) { s.stop(writeFields != 0); }
    );
}


gpufv_code gpufv_session_request_write(gpufv_session* session)
{
    return guard(session, [](Foam::gpuFV::Session& s) { s.requestWrite(); });
}


gpufv_code gpufv_session_command(gpufv_session* session, const char* command)
{
    return guard
    (
        session,
        [&](Foam::gpuFV::Session& s)
        {
            if (!command)
            {
                throw gpufv::Error
                (
                    gpufv::ErrorCode::invalidArgument, "null command"
                );
            }
            s.command(command);
        }
    );
}


gpufv_code gpufv_session_get_status(gpufv_session* session, gpufv_status* status)
{
    return guard
    (
        session,
        [&](Foam::gpuFV::Session& s)
        {
            if (!status)
            {
                throw gpufv::Error
                (
                    gpufv::ErrorCode::invalidArgument, "null status"
                );
            }
            *status = s.status();
        }
    );
}


gpufv_code gpufv_session_query
(
    gpufv_session* session,
    const char* what,
    char* buffer,
    const size_t size,
    size_t* needed
)
{
    return guard
    (
        session,
        [&](Foam::gpuFV::Session& s)
        {
            const std::string text = s.query(what ? what : "");
            if (needed)
            {
                *needed = text.size() + 1;
            }
            if (buffer && size > 0)
            {
                const size_t n = std::min(size - 1, text.size());
                std::memcpy(buffer, text.data(), n);
                buffer[n] = '\0';
            }
            if (!buffer || size < text.size() + 1)
            {
                throw gpufv::Error
                (
                    gpufv::ErrorCode::invalidArgument,
                    "query buffer too small: need "
                  + std::to_string(text.size() + 1) + " bytes"
                );
            }
        }
    );
}


gpufv_code gpufv_session_get_field
(
    gpufv_session* session,
    const char* name,
    double* values,
    const size_t nValues
)
{
    return guard
    (
        session,
        [&](Foam::gpuFV::Session& s)
        {
            if (!name || !values)
            {
                throw gpufv::Error
                (
                    gpufv::ErrorCode::invalidArgument, "null name or buffer"
                );
            }
            s.getField(name, values, nValues);
        }
    );
}


gpufv_code gpufv_session_subscribe
(
    gpufv_session* session,
    gpufv_event_callback callback,
    void* userData,
    int* subscription
)
{
    return guard
    (
        session,
        [&](Foam::gpuFV::Session& s)
        {
            if (!callback)
            {
                throw gpufv::Error
                (
                    gpufv::ErrorCode::invalidArgument, "null callback"
                );
            }
            const int id = s.subscribe(callback, userData);
            if (subscription)
            {
                *subscription = id;
            }
        }
    );
}


gpufv_code gpufv_session_unsubscribe(gpufv_session* session, const int subscription)
{
    return guard
    (
        session,
        [&](Foam::gpuFV::Session& s)
        {
            if (!s.unsubscribe(subscription))
            {
                throw gpufv::Error
                (
                    gpufv::ErrorCode::notFound, "no such subscription"
                );
            }
        }
    );
}

} // extern "C"
