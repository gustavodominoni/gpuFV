// Names of enumerations and the library version.

#include "gpufv/Engine.hpp"
#include "gpufv/Error.hpp"
#include "gpufv/FieldView.hpp"

namespace gpufv
{

const char* errorCodeName(const ErrorCode code) noexcept
{
    switch (code)
    {
        case ErrorCode::ok: return "ok";
        case ErrorCode::cuda: return "cuda";
        case ErrorCode::invalidArgument: return "invalidArgument";
        case ErrorCode::unsupported: return "unsupported";
        case ErrorCode::notFound: return "notFound";
        case ErrorCode::invalidState: return "invalidState";
        case ErrorCode::internal: return "internal";
    }
    return "unknown";
}


const char* bcTypeName(const BcType type) noexcept
{
    switch (type)
    {
        case BcType::calculated: return "calculated";
        case BcType::zeroGradient: return "zeroGradient";
        case BcType::fixedValue: return "fixedValue";
        case BcType::fixedGradient: return "fixedGradient";
        case BcType::mixed: return "mixed";
        case BcType::empty: return "empty";
        case BcType::symmetryPlane: return "symmetryPlane";
        case BcType::slip: return "slip";
        case BcType::noSlip: return "noSlip";
        case BcType::inletOutlet: return "inletOutlet";
        case BcType::pressureInletOutletVelocity:
            return "pressureInletOutletVelocity";
        case BcType::fixedFluxPressure: return "fixedFluxPressure";
        case BcType::totalPressure: return "totalPressure";
        case BcType::symmetry: return "symmetry";
        case BcType::prghTotalPressure: return "prghTotalPressure";
    }
    return "unknown";
}


const char* coreVersion() noexcept
{
    return GPUFV_VERSION_STRING;
}


const char* coreBuildFlavour() noexcept
{
#ifdef GPUFV_ORACLE_BUILD
    return "oracle";
#else
    return "release";
#endif
}

} // namespace gpufv
