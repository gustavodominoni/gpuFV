/*---------------------------------------------------------------------------*\
    gpuFV test tool: libgpuFVSourceT

    Preloaded into OpenFOAM's foamRun (LD_PRELOAD), it makes the momentum
    transport models' dev2(T(fvc::grad(U))) evaluate as OpenFOAM's sources
    specify.

    The OpenFOAM 13 package's compiled copy of
        Foam::T<volMesh, Field>(const tmp<volTensorField>&)
    (libincompressibleMomentumTransportModels.so) transposes a reused
    temporary in place and gets yx wrong for the first tensor of every
    internal pair (2k, 2k+1): yx = a.yx instead of a.xy (docs/status.md,
    Phase 4). This library exports the same function compiled from the
    headers; a preloaded definition precedes the package's in symbol lookup,
    so every call through the dynamic linker uses it.
\*---------------------------------------------------------------------------*/

#include "volFields.H"

namespace Foam
{
    template tmp<volTensorField> T(const tmp<volTensorField>&);
}

// ************************************************************************* //
