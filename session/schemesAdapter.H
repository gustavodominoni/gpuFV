/*---------------------------------------------------------------------------*\
    gpuFV session layer

Description
    Passes the case's fvSchemes to an engine: every entry of the scheme
    categories (with OpenFOAM's defaults for missing interpolationSchemes
    and snGradSchemes), and the fluxRequired state of named fields as
    OpenFOAM reports it.

\*---------------------------------------------------------------------------*/

#ifndef gpuFVSchemesAdapter_H
#define gpuFVSchemesAdapter_H

#include "fvMesh.H"

#include "gpufv/Engine.hpp"

namespace Foam
{
namespace gpuFV
{

//- Give the engine the scheme entries of mesh.schemes()
void uploadSchemes(gpufv::Engine& engine, const fvMesh& mesh);

//- Mark the fields OpenFOAM considers fluxRequired (fvSchemes and solver
//  settings) as such in the engine
void uploadFluxRequired
(
    gpufv::Engine& engine,
    const fvMesh& mesh,
    const wordList& fieldNames
);

} // namespace gpuFV
} // namespace Foam

#endif
