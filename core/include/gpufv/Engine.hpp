// gpufv::Engine: the GPU side of a gpuFV session.
//
// An engine owns one device, the mesh uploaded to it and a registry of named
// fields. Solvers (added in later phases) operate on the engine's fields.
// This header is plain C++ so the OpenFOAM-side session can include it.

#pragma once

#include <utility>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "gpufv/FieldView.hpp"
#include "gpufv/MeshView.hpp"
#include "gpufv/Operators.hpp"
#include "gpufv/Types.hpp"

namespace gpufv
{

//- Mesh backend of the operators' cell->face connectivity
enum class MeshBackend : std::int32_t
{
    unstructured = 0,  //!< OpenFOAM polyMesh addressing (any mesh)
    structured = 1,    //!< arithmetic addressing of a single blockMesh
                       //  block; setMesh fails on other meshes
    automatic = 2      //!< structured if the mesh is a single blockMesh
                       //  block (checked face by face), else unstructured
};

struct EngineOptions
{
    int device = 0;
    MeshBackend meshBackend = MeshBackend::unstructured;

    //- Kernels with FP32 arithmetic (Fp32Kernel bits, mesh/
    //  UnstructuredMesh.hpp): -1 takes GPUFV_FP32_KERNELS if set, else
    //  the default 7 (interfaceNormal, the compression flux and the MULES
    //  limiter, validated on the 1 ms melt check); 0 is the FP64 path
    //  (bitwise oracle)
    int fp32Kernels = -1;
};

struct DeviceInfo
{
    char name[256] = {};
    int computeMajor = 0;
    int computeMinor = 0;
    int multiProcessorCount = 0;
    std::size_t totalMemory = 0;
    int driverVersion = 0;    //!< e.g. 12040 for CUDA 12.4
    int runtimeVersion = 0;
};

struct MemoryInfo
{
    std::size_t deviceFree = 0;
    std::size_t deviceTotal = 0;

    //- Bytes currently held by gpuFV device buffers (all engines)
    std::size_t allocatedBytes = 0;

    //- Number of device allocations made so far (monotonic). A time loop
    //  that does not allocate leaves this unchanged between steps.
    std::size_t allocationCount = 0;

    //- allocatedBytes by what the buffers are for (name, bytes): mesh,
    //  fields, boundaryConditions, matrices, multigrid, rays, scratch (the
    //  operators' reusable work arrays) and other (the rest)
    std::vector<std::pair<std::string, std::size_t>> buckets;
};

class Engine
{
public:

    //- Create an engine on the given device
    static std::unique_ptr<Engine> create(const EngineOptions& options = {});

    virtual ~Engine() = default;


    // Device

        virtual DeviceInfo deviceInfo() const = 0;

        virtual MemoryInfo memoryInfo() const = 0;

        //- The Fp32Kernel bits in effect (EngineOptions::fp32Kernels)
        virtual unsigned fp32Kernels() const = 0;

        //- Wait for all queued GPU work of this engine
        virtual void synchronize() = 0;

        //- Profiling mark: records a CUDA event on the engine's stream, the
        //  host time, the device allocation count and an NVTX marker named
        //  what. The interval since the previous mark is charged to what.
        //  No synchronisation.
        virtual void stageMark(const char* what) = 0;

        //- Per-stage table of the intervals since the last report: GPU time
        //  (between the marks' events, idle gaps included), host time and
        //  device allocations, divided by nSteps, in order of first
        //  appearance. Synchronises; starts a new interval.
        virtual std::string stageReport(int nSteps) = 0;


    // Mesh

        //- Upload the mesh. Must be called once, before adding fields.
        virtual void setMesh(const MeshView& mesh) = 0;

        virtual MeshSummary meshSummary() const = 0;

        //- Largest relative cell closure error |sum(+-Sf)|/sum(|Sf|),
        //  computed on the device with the cell->face gather
        virtual double maxCellClosure() = 0;

        //- Group the cells into columns along the given axis (port of
        //  beamWeldFoam's findUniqueCoordinates/buildCellColumns)
        virtual ColumnsSummary buildColumns(Axis axis, scalar tolerance) = 0;

        //- Host copy of the column CSR built by buildColumns
        virtual void columns
        (
            std::vector<label>& offsets,
            std::vector<label>& cells
        ) const = 0;


    // Fields

        //- Upload a new field, returns its id
        virtual int addField(const FieldView& field) = 0;

        //- Id of the named field, or -1
        virtual int findField(const char* name) const = 0;

        virtual int nFields() const = 0;

        virtual const char* fieldName(int id) const = 0;

        //- Give back the internal values' memory of an operator result
        //  that is not read again before an operator makes it anew (its
        //  boundary values stay). The memory serves other released results
        //  when they are made again; the field's values are then zero until
        //  the operator writes them (GPUFV_FIELD_POOL=2: NaN, to catch a
        //  read before that). Reading a released field is an error
        virtual void releaseField(int id) = 0;

        virtual FieldKind fieldKind(int id) const = 0;

        //- Copy a field back into OpenFOAM's layout
        virtual void downloadField(int id, const FieldOutView& out) = 0;

        //- Update and evaluate the boundary conditions of a vol field, the
        //  equivalent of OpenFOAM's correctBoundaryConditions()
        virtual void evaluateBoundaries(int id) = 0;

        //- Register oldField as the old-time value of field (oldTime())
        virtual void setOldTime(int field, int oldField) = 0;

        //- target = source: internal and boundary values of two fields of
        //  the same type (the boundary conditions are not evaluated)
        virtual void assignField(int target, int source) = 0;


    // Discretisation settings

        //- Set the fvSchemes entries used to select schemes
        virtual void setSchemes(const SchemeEntry* entries, int n) = 0;

        //- Mark a field as needing face-flux corrections from its matrices
        //  (OpenFOAM's fluxRequired)
        virtual void setFluxRequired(const char* field) = 0;

        //- Current and previous time-step sizes
        virtual void setDeltaT(scalar deltaT, scalar deltaT0) = 0;

        //- Set the entries of fvSolution's solvers dictionary
        virtual void setSolvers(const SolverEntry* entries, int n) = 0;


    // Operators (see Operators.hpp)

        //- Evaluate an explicit operator, returns the result field id
        virtual int fvc(const FvcCall& call) = 0;

        //- Assemble an implicit operator, returns a new matrix id
        virtual int fvm(const FvmCall& call) = 0;

        //- A matrix for the field given in OpenFOAM's layout (e.g. a
        //  system taken from an OpenFOAM run), returns a new matrix id
        virtual int uploadMatrix(int field, const MatrixInView& in) = 0;


    // Field algebra and flux helpers (EngineAlgebra.cu)

        //- Evaluate a FieldOp, returns the result field id
        virtual int fieldOp(const FieldOpCall& call) = 0;

        //- Evaluate a chain of elementwise FieldOps in one pass (see
        //  FieldProgramCall)
        virtual void fieldProgram(const FieldProgramCall& call) = 0;

        //- target = source for the internal values (if internal) and the
        //  boundary values of the patches with patchMask[patch] != 0 (all
        //  patches if null); boundary conditions are not evaluated. This
        //  is OpenFOAM's field assignment with patchMask = assignable(),
        //  and constrainHbyA with internal false and the complement.
        virtual void assignValues
        (
            int target,
            int source,
            bool internal,
            const std::int8_t* patchMask
        ) = 0;

        //- OpenFOAM's MULES::correct with the limiter (see MulesCall);
        //  returns the number of limiter passes run
        virtual int mulesCorrect(const MulesCall& call) = 0;

        //- Face values of the interfaceCompression scheme (see
        //  InterfaceCompressionCall); returns the result field's id
        virtual int interfaceCompression
        (
            const InterfaceCompressionCall& call
        ) = 0;

        //- interfaceProperties' nHatf and K (see InterfaceNormalCall);
        //  returns nHatf's id
        virtual int interfaceNormal(const InterfaceNormalCall& call) = 0;

        //- OpenFOAM's adjustPhi(phi, U, p) for a p that needs a reference:
        //  fixed[patch] != 0 for patches whose U fixes the value and is not
        //  inletOutlet. Throws ErrorCode::invalidState where OpenFOAM
        //  stops ("Continuity error cannot be removed ...").
        virtual AdjustPhiResult adjustPhi
        (
            int phi,
            const std::int8_t* fixed
        ) = 0;

        //- beamWeldFoam's heat source (see BeamHeatSourceCall); returns
        //  the number of columns that deposit energy with call.count, else
        //  -1 (no synchronisation)
        virtual label beamHeatSource(const BeamHeatSourceCall& call) = 0;

        //- The lattice for beamRayTrace (see RayGridView); copied
        virtual void setRayGrid(const RayGridView& grid) = 0;

        //- A laser heat source by ray tracing (see BeamRayTraceCall); needs
        //  setRayGrid first
        virtual BeamRayTraceResult beamRayTrace
        (
            const BeamRayTraceCall& call
        ) = 0;

        //- beamWeldFoam's viscous dissipation tau && gradU with
        //  tau = ((mu*gradU) + (mu*gradU.T())) - ((((2.0/3.0)*mu)*divPhi)*I),
        //  the double dot a nine-term running sum (xx ... zz), every
        //  operation rounded; internal and boundary values. Returns the
        //  result field's id.
        virtual int beamViscousDissipation
        (
            const char* result,
            const char* mu,
            const char* gradU,
            const char* divPhi
        ) = 0;

        //- beamWeldFoam's per-iteration energy-equation fields (see
        //  BeamThermoCall)
        virtual void beamThermoSources(const BeamThermoCall& call) = 0;

        //- beamWeldFoam's latent heat term in one pass (see
        //  BeamLatentRhsCall). Returns false, doing nothing, when the
        //  divergence scheme is not Gauss linear or GPUFV_THERMAL_FUSED
        //  lacks bit 4: the caller then runs the separate operations.
        virtual bool beamLatentRhs(const BeamLatentRhsCall& call) = 0;

        //- beamWeldFoam's momentum-equation fields (see BeamMomentumCall)
        virtual void beamMomentumSources(const BeamMomentumCall& call) = 0;

        //- beamWeldFoam's epsilon update; returns the residual (see
        //  BeamEpsilonCall; synchronises the stream)
        virtual scalar beamEpsilonUpdate(const BeamEpsilonCall& call) = 0;

        //- beamWeldFoam's energy equation of an epsilon-corrector iteration
        //  (see BeamTemperatureMatrixCall)
        virtual void beamTemperatureMatrix
        (
            const BeamTemperatureMatrixCall& call
        ) = 0;

        //- OpenFOAM's constrainPressure(p, U, phiHbyA, rAUf) without MRF:
        //  on p's fixedFluxPressure patches, gradient = (phiHbyA_b -
        //  (Sf & U_b))/(magSf*rAUf_b)
        virtual void constrainPressure
        (
            int p,
            int U,
            int phiHbyA,
            int rAUf
        ) = 0;

        //- Courant numbers of a volumetric flux
        virtual CourantNumber courantNumber(int phi, scalar deltaT) = 0;

        //- twoPhaseVoFSolver::correctCoNum's interface Courant numbers: the
        //  flux sums weighted by pos0(alpha - 0.01)*pos0(0.99 - alpha)
        virtual CourantNumber interfaceCourantNumber
        (
            int phi,
            int alpha,
            scalar deltaT
        ) = 0;

        //- Weighted average, min and max of a vol scalar's internal values
        virtual VolumeFractionStats volumeFractionStats(int alpha) = 0;

        //- Continuity errors of a volumetric flux
        virtual ContinuityErrors continuityErrors(int phi, scalar deltaT) = 0;

        //- Add weight*sum(the surface scalar's boundary values on the
        //  patch) to each patch's running sum (zero at the first call). With
        //  a phase flux and weight deltaT: the phase volume that has left
        //  through each patch. Stays on the device (no synchronisation)
        virtual void accumulatePatchSums(int surfaceScalar, scalar weight) = 0;

        //- The running sums (a readback that synchronises)
        virtual PatchSums patchSums() = 0;


    // Matrices, with OpenFOAM fvMatrix semantics

        //- A copy of a matrix, returns the new matrix id
        virtual int copyMatrix(int id) = 0;

        //- target += other
        virtual void matrixAdd(int target, int other) = 0;

        //- target -= other
        virtual void matrixSubtract(int target, int other) = 0;

        //- matrix = -matrix
        virtual void matrixNegate(int id) = 0;

        //- sign > 0: matrix += su (source -= V*su);
        //  sign < 0: matrix -= su, as in matrix == su (source += V*su)
        virtual void matrixAddSource(int id, const char* field, int sign) = 0;

        //- fvMatrix::relax(alpha)
        virtual void matrixRelax(int id, scalar alpha) = 0;

        //- fvMatrix::setReference(cell, value) for a matrix that needs one
        virtual void matrixSetReference(int id, label cell, scalar value) = 0;

        //- A(), H(), H1() or flux() into a result field, returns its id
        virtual int matrixField(int id, MatrixField what, const char* result) = 0;

        //- Normalised residual of component cmpt at the current values of
        //  the solved-for field (synchronises the stream)
        virtual MatrixResidual matrixResidual(int id, int cmpt) = 0;

        //- fvMatrix::solve with the solver controls of fvSolution's
        //  solvers entry for name (e.g. "p_rgh" or "p_rghFinal"): updates
        //  the field and evaluates its boundary conditions. Synchronises
        //  the stream where OpenFOAM's solvers test convergence.
        virtual SolveResult solve(int id, const char* name) = 0;

        virtual MatrixInfo matrixInfo(int id) const = 0;

        virtual void downloadMatrix(int id, const MatrixOutView& out) = 0;

        virtual void destroyMatrix(int id) = 0;
};

//- Version string of the core library
const char* coreVersion() noexcept;

//- "release", or "oracle" for the bitwise-oracle build (no FMA contraction)
const char* coreBuildFlavour() noexcept;

} // namespace gpufv
