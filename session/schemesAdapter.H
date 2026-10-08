/*---------------------------------------------------------------------------*\
    gpuFV session layer

Description
    Passes the case's fvSchemes to an engine: every entry of the scheme
    categories (with OpenFOAM's defaults for missing interpolationSchemes
    and snGradSchemes), and the fluxRequired state of named fields as
    OpenFOAM reports it. Passes fvSolution's solvers dictionary, as
    OpenFOAM has read it ($-substitutions expanded, old-style entries
    upgraded), with full-precision numbers.

\*---------------------------------------------------------------------------*/

#ifndef gpuFVSchemesAdapter_H
#define gpuFVSchemesAdapter_H

#include "fvMesh.H"

#include "gpufv/Engine.hpp"

#include <vector>

namespace Foam
{
namespace gpuFV
{

//- Give the engine the scheme entries of mesh.schemes(), plus extra
//  entries a solver hard-wires (looked up through a call's scheme
//  override), e.g. {"divSchemes", "gpuFV:alphaUpwind", "Gauss upwind"}
void uploadSchemes
(
    gpufv::Engine& engine,
    const fvMesh& mesh,
    const std::vector<gpufv::SchemeEntry>& extra = {}
);

//- Mark the fields OpenFOAM considers fluxRequired (fvSchemes and solver
//  settings) as such in the engine
void uploadFluxRequired
(
    gpufv::Engine& engine,
    const fvMesh& mesh,
    const wordList& fieldNames
);

//- Give the engine the entries of a solvers dictionary
void uploadSolvers(gpufv::Engine& engine, const dictionary& solvers);

//- Give the engine the case's solvers (mesh.solution().solversDict())
void uploadSolvers(gpufv::Engine& engine, const fvMesh& mesh);

} // namespace gpuFV
} // namespace Foam

#endif
