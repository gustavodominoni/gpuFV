/*---------------------------------------------------------------------------*\
    gpuFV

Class
    Foam::dumpSolver

Description
    An lduMatrix solver that wraps another one: it writes the system the
    inner solver is given (the segregated system of fvMatrix::solve: diagonal
    with the boundary internal coefficients, source with the boundary
    coefficients, lower/upper), solves it with the inner solver, times the
    solve and writes the solution and solver performance. Used to take real
    linear systems out of an unmodified OpenFOAM solver (beamWeldFoam) for
    gpuFV's solver acceptance tests and timings.

    Load the library in controlDict and wrap a solver entry in fvSolution:

        libs ("libgpuFVDump.so");

        p_rgh
        {
            solver          dump;
            inner
            {
                solver          GAMG;
                smoother        DICGaussSeidel;
                tolerance       1e-12;
                relTol          0;
            }
            dumpTimeIndices (5 50);   // time steps whose solves are written
            maxPerStep      3;        // solves written per field and step
        }

    Instead of an "inner" sub-dictionary, the entry may keep its own
    controls and name the wrapped solver with innerSolver (so that a case's
    entries can be wrapped by changing two keywords):

        p_rgh
        {
            solver          dump;
            innerSolver     GAMG;
            smoother        DICGaussSeidel;
            ...
        }

    Dumps go to <case>/gpuFV/dump/<timeIndex>/<field>.<k>/ (serial runs
    only); every run prints, per time step and field, the number and wall
    time of the inner solves (the maximum over the processors in parallel).

    The log lines of the inner solver are unchanged.

SourceFiles
    dumpSolver.C

\*---------------------------------------------------------------------------*/

#ifndef gpuFVDumpSolver_H
#define gpuFVDumpSolver_H

#include "lduMatrix.H"
#include "labelList.H"

namespace Foam
{

class dumpSolver
:
    public lduMatrix::solver
{
    // Private Member Functions

        //- The wrapped solver's controls
        dictionary innerControls() const;

        //- Write the system and the solution
        void write
        (
            const fileName& dir,
            const scalarField& psi0,
            const scalarField& psi,
            const scalarField& source,
            const solverPerformance& perf,
            const scalar ms
        ) const;


public:

    TypeName("dump");


    // Constructors

        dumpSolver
        (
            const word& fieldName,
            const lduMatrix& matrix,
            const FieldField<Field, scalar>& interfaceBouCoeffs,
            const FieldField<Field, scalar>& interfaceIntCoeffs,
            const lduInterfaceFieldPtrsList& interfaces,
            const dictionary& solverControls
        );


    //- Destructor
    virtual ~dumpSolver()
    {}


    // Member Functions

        virtual solverPerformance solve
        (
            scalarField& psi,
            const scalarField& source,
            const direction cmpt = 0
        ) const;
};

} // End namespace Foam

#endif
