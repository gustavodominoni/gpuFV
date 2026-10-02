// Basic types shared by the core and its clients.
//
// The public headers in core/include/gpufv are plain C++ (no CUDA, no
// OpenFOAM types) so the OpenFOAM-side session layer can include them with
// the system compiler.

#pragma once

#include <cstdint>

namespace gpufv
{

//- Index type, matches OpenFOAM's Int32 build (label)
using label = std::int32_t;

//- Floating-point type of the solution state (FP64)
using scalar = double;

//- Coordinate directions
enum class Axis : std::int32_t
{
    x = 0,
    y = 1,
    z = 2
};

} // namespace gpufv
