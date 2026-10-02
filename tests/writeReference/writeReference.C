/*---------------------------------------------------------------------------*\
    gpuFV test utility

Application
    writeReference

Description
    OpenFOAM-only reference for the write round trip: reads every vol field
    of the start time exactly as a solver does (patch-field constructors
    apply OpenFOAM's semantics, e.g. fixedFluxPressure without a gradient
    takes the internal value) and writes them unchanged at the given time.
    gpuFV's pass-through run must write identical files.

Usage
    writeReference <time> [-case dir]

\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"
#include "IOobjectList.H"

using namespace Foam;

int main(int argc, char* argv[])
{
    argList::validArgs.append("time");
    argList::noParallel();

    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"

    const scalar t = args.argRead<scalar>(1);

    IOobjectList objects(mesh, runTime.name());
    PtrList<volScalarField> scalarFields;
    PtrList<volVectorField> vectorFields;

    for (const word& name : objects.sortedNames(volScalarField::typeName))
    {
        scalarFields.append
        (
            new volScalarField
            (
                IOobject(name, runTime.name(), mesh, IOobject::MUST_READ),
                mesh
            )
        );
    }
    for (const word& name : objects.sortedNames(volVectorField::typeName))
    {
        vectorFields.append
        (
            new volVectorField
            (
                IOobject(name, runTime.name(), mesh, IOobject::MUST_READ),
                mesh
            )
        );
    }

    runTime.setTime(t, 1);

    forAll(scalarFields, i)
    {
        scalarFields[i].instance() = runTime.name();
        scalarFields[i].write();
    }
    forAll(vectorFields, i)
    {
        vectorFields[i].instance() = runTime.name();
        vectorFields[i].write();
    }

    Info<< "Wrote " << scalarFields.size() + vectorFields.size()
        << " fields at time " << runTime.name() << endl;

    return 0;
}
