#include "dumpSolver.H"

#include "Time.H"
#include "OFstream.H"
#include "OSspecific.H"
#include "PstreamReduceOps.H"
#include "ListOps.H"

#include <chrono>
#include <fstream>
#include <map>

// * * * * * * * * * * * * * * Static Data Members * * * * * * * * * * * * * //

namespace Foam
{
    defineTypeNameAndDebug(dumpSolver, 0);

    lduMatrix::solver::addsymMatrixConstructorToTable<dumpSolver>
        adddumpSolverSymMatrixConstructorToTable_;

    lduMatrix::solver::addasymMatrixConstructorToTable<dumpSolver>
        adddumpSolverAsymMatrixConstructorToTable_;
}


namespace
{

//- Solves of a field in the current time step
struct FieldStats
{
    Foam::label timeIndex = -1;
    Foam::label nSolves = 0;
    double ms = 0;
};

std::map<Foam::word, FieldStats>& stats()
{
    static std::map<Foam::word, FieldStats> s;
    return s;
}

template<class T>
void writeRaw(const Foam::fileName& f, const T* data, const std::size_t n)
{
    std::ofstream os(f, std::ios::binary);
    os.write(reinterpret_cast<const char*>(data), n*sizeof(T));
}

} // namespace


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Foam::dumpSolver::dumpSolver
(
    const word& fieldName,
    const lduMatrix& matrix,
    const FieldField<Field, scalar>& interfaceBouCoeffs,
    const FieldField<Field, scalar>& interfaceIntCoeffs,
    const lduInterfaceFieldPtrsList& interfaces,
    const dictionary& solverControls
)
:
    lduMatrix::solver
    (
        fieldName,
        matrix,
        interfaceBouCoeffs,
        interfaceIntCoeffs,
        interfaces,
        solverControls
    )
{}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

Foam::dictionary Foam::dumpSolver::innerControls() const
{
    if (controlDict_.found("inner"))
    {
        return controlDict_.subDict("inner");
    }

    dictionary d(controlDict_);
    d.set("solver", controlDict_.lookup<word>("innerSolver"));
    d.remove("innerSolver");
    d.remove("dumpTimeIndices");
    d.remove("maxPerStep");
    return d;
}


void Foam::dumpSolver::write
(
    const fileName& dir,
    const scalarField& psi0,
    const scalarField& psi,
    const scalarField& source,
    const solverPerformance& perf,
    const scalar ms
) const
{
    mkDir(dir);

    const label n = psi.size();
    const lduAddressing& addr = matrix_.lduAddr();
    const label nf = addr.upperAddr().size();

    writeRaw(dir/"diag.bin", matrix_.diag().cdata(), n);
    if (matrix_.hasUpper())
    {
        writeRaw(dir/"upper.bin", matrix_.upper().cdata(), nf);
    }
    if (matrix_.hasLower())
    {
        writeRaw(dir/"lower.bin", matrix_.lower().cdata(), nf);
    }
    writeRaw(dir/"source.bin", source.cdata(), n);
    writeRaw(dir/"psi0.bin", psi0.cdata(), n);
    writeRaw(dir/"psi.bin", psi.cdata(), n);
    writeRaw(dir/"lowerAddr.bin", addr.lowerAddr().cdata(), nf);
    writeRaw(dir/"upperAddr.bin", addr.upperAddr().cdata(), nf);

    const Time& runTime = matrix_.mesh().thisDb().time();

    dictionary d;
    d.add("field", fieldName_);
    d.add("time", runTime.value());
    d.add("timeIndex", runTime.timeIndex());
    d.add("deltaT", runTime.deltaTValue());
    d.add("nCells", n);
    d.add("nFaces", nf);
    d.add("hasLower", matrix_.hasLower());
    d.add("hasUpper", matrix_.hasUpper());
    d.add("symmetric", matrix_.symmetric());
    d.add("controls", innerControls());
    d.add("solverName", perf.solverName());
    d.add("initialResidual", perf.initialResidual());
    d.add("finalResidual", perf.finalResidual());
    d.add("nIterations", perf.nIterations());
    d.add("converged", perf.converged());
    d.add("wallTimeMs", ms);

    OFstream os(dir/"system");
    os.precision(17);
    d.write(os, false);
}


Foam::solverPerformance Foam::dumpSolver::solve
(
    scalarField& psi,
    const scalarField& source,
    const direction cmpt
) const
{
    const Time& runTime = matrix_.mesh().thisDb().time();
    const label timeIndex = runTime.timeIndex();

    // Per field and time step: number and time of the solves, reported
    // when the next step begins
    FieldStats& st = stats()[fieldName_];
    if (st.timeIndex != timeIndex)
    {
        if (st.nSolves)
        {
            Info<< "gpuFVDump: " << fieldName_ << " time step "
                << st.timeIndex << ": " << st.nSolves << " solves, "
                << st.ms << " ms" << endl;
        }
        st = FieldStats();
        st.timeIndex = timeIndex;
    }
    const label k = ++st.nSolves;

    // Written in serial runs without coupled interfaces only
    bool coupled = false;
    forAll(interfaces_, i)
    {
        coupled = coupled || interfaces_.set(i);
    }
    const labelList dumpTimeIndices
    (
        controlDict_.lookupOrDefault<labelList>("dumpTimeIndices", labelList())
    );
    const label maxPerStep =
        controlDict_.lookupOrDefault<label>("maxPerStep", 3);
    const bool dump =
        !Pstream::parRun() && !coupled
     && findIndex(dumpTimeIndices, timeIndex) != -1
     && k <= maxPerStep;

    const scalarField psi0(dump ? psi : scalarField());

    autoPtr<lduMatrix::solver> inner = lduMatrix::solver::New
    (
        fieldName_,
        matrix_,
        interfaceBouCoeffs_,
        interfaceIntCoeffs_,
        interfaces_,
        innerControls()
    );

    const auto t0 = std::chrono::steady_clock::now();
    const solverPerformance perf = inner->solve(psi, source, cmpt);
    const auto t1 = std::chrono::steady_clock::now();
    scalar ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    reduce(ms, maxOp<scalar>());
    st.ms += ms;

    if (dump)
    {
        write
        (
            runTime.path()/"gpuFV"/"dump"/Foam::name(timeIndex)
           /(fieldName_ + "." + Foam::name(k)),
            psi0, psi, source, perf, ms
        );
    }

    return perf;
}


// ************************************************************************* //
