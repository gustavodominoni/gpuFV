// Error reporting for the gpuFV core.
//
// Every failure in the core is thrown as gpufv::Error. The code is stable and
// is forwarded unchanged to the C API and the event stream, so frontends can
// react to error classes without parsing messages.

#pragma once

#include <stdexcept>
#include <string>

namespace gpufv
{

enum class ErrorCode : int
{
    ok = 0,
    cuda = 1,             //!< CUDA runtime/driver failure
    invalidArgument = 2,  //!< inconsistent input (mesh, field, options)
    unsupported = 3,      //!< valid input that gpuFV does not implement yet
    notFound = 4,         //!< unknown field or object name
    invalidState = 5,     //!< call not allowed in the current state
    internal = 6          //!< bug: an internal consistency check failed
};

class Error
:
    public std::runtime_error
{
    ErrorCode code_;

public:

    Error(const ErrorCode code, const std::string& message)
    :
        std::runtime_error(message),
        code_(code)
    {}

    ErrorCode code() const noexcept
    {
        return code_;
    }
};

//- Name of an error code, for messages and events
const char* errorCodeName(ErrorCode code) noexcept;

} // namespace gpufv
