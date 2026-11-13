// Engine implementation class, shared by Engine.cpp (device, mesh, fields)
// and EngineOperators.cpp (fvc/fvm operators and matrices).

#pragma once

#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "device/Cuda.hpp"
#include "device/DeviceBuffer.hpp"
#include "fields/Field.hpp"
#include "fields/FieldArena.hpp"
#include "fv/FvMatrix.hpp"
#include "fv/Schemes.hpp"
#include "gpufv/Engine.hpp"
#include "linsolve/Amgx.hpp"
#include "linsolve/LduOps.hpp"
#include "linsolve/SolverControls.hpp"
#include "linsolve/StructuredMg.hpp"
#include "mesh/UnstructuredMesh.hpp"

namespace gpufv
{
namespace detail
{

class EngineImpl
:
    public Engine
{
    int device_ = 0;
    MeshBackend meshBackend_ = MeshBackend::unstructured;

    //- Fp32Kernel bits (GPUFV_FP32_KERNELS; 0: the FP64 path)
    unsigned fp32Kernels_ = 0;

    //- Epsilon-loop fusions, same results (GPUFV_THERMAL_FUSED bits,
    //  default 7; 0: separate kernels): 1 the energy matrix's relax in
    //  beamTemperatureMatrix's pass, 2 the epsilon update's maxima in its
    //  own kernel, 4 the latent heat term in one pass (beamLatentRhs)
    unsigned thermalFused_ = 7;

    //- beamTemperatureMatrix's fused relax: per cell, the sum of the
    //  off-diagonal magnitudes of matrix tmSumOffTarget_
    DeviceBuffer<scalar> tmSumOff_;
    int tmSumOffTarget_ = -1;

    cudaStream_t stream_ = nullptr;
    DeviceInfo info_;

    std::unique_ptr<UnstructuredMesh> mesh_;
    std::vector<std::unique_ptr<Field>> fields_;

    //- The operator results' shared boundary sets, by component count
    //  (GPUFV_SHARED_BCS=0: one set per field, as before 2026-11-13)
    std::map<int, std::shared_ptr<BoundarySet>> defaultBcs_;

    //- Memory of the released and re-made operator results (releaseField)
    FieldArena fieldArena_;
    std::unordered_map<std::string, int> fieldIndex_;


    // Discretisation settings and work memory

        fv::Schemes schemes_;
        linsolve::SolverSettings solvers_;
        std::set<std::string> fluxRequired_;
        scalar deltaT_ = 0;
        scalar deltaT0_ = 0;
        fv::ScratchPool scratch_;
        linsolve::Reductions reductions_;

        //- accumulatePatchSums: the running sums and one step's sums
        //  [nPatches]
        DeviceBuffer<scalar> patchSums_, patchStepSums_;

        //- AmgX hierarchies of the GAMG solves, by field
        linsolve::AmgxCache amgx_;

        //- Structured multigrids of the GAMG solves, by field
        linsolve::StructuredMgCache structuredMg_;

        //- Per-cell inverse of surfaceSum(SfHat*Sf) and per-face SfHat =
        //  Sf/magSf for fvc::reconstruct
        DeviceBuffer<scalar> reconstructInv_;
        DeviceBuffer<scalar> reconstructSfHat_;
        bool reconstructInvValid_ = false;


    // Matrices

        struct MatrixEntry
        {
            std::unique_ptr<fv::FvMatrix> M;
            int psi = -1;
        };

        std::unordered_map<int, MatrixEntry> matrices_;

        //- Matrices of destroyed ids, reused by later fvm calls of the same
        //  field type so a repeated sequence of operators does not allocate
        std::vector<std::unique_ptr<fv::FvMatrix>> matrixPool_;

        int nextMatrixId_ = 0;


    // Profiling (stageMark, stageReport; Engine.cpp)

        struct StageMark
        {
            std::string what;
            cudaEvent_t event = nullptr;
            double hostMs = 0;          //!< steady clock, ms
            std::size_t allocations = 0;
        };

        struct StageTotals
        {
            std::string what;
            double gpuMs = 0;
            double hostMs = 0;
            std::size_t allocations = 0;
            std::size_t count = 0;
        };

        //- Marks since the last report; the first is the previous
        //  report's last mark (the start of the interval)
        std::vector<StageMark> marks_;

        //- Recorded events of earlier reports, for reuse
        std::vector<cudaEvent_t> eventPool_;

        //- Totals by stage name since the last report, in order of first
        //  appearance
        std::vector<StageTotals> stageTotals_;

        //- Charge the completed marks to their stages (synchronises on
        //  the last one) and keep the last mark as the new start
        void drainStageMarks();


    // Helpers (Engine.cpp)

        void requireMesh(const char* what) const;

        Field& field(int id);

        //- field(id) without the check that it is not released
        Field& anyField(int id);

        void requireNotReleased(const Field& f) const;

        void releaseField(int id) override;

        const Field& field(int id) const;

        const Field* lookup(const std::string& name) const;

        //- The named field, or an ErrorCode::notFound error mentioning what
        Field& namedField(const char* name, const char* what);

        //- Fields a boundary set's evaluation depends on
        BcDependencies bcDependencies(const BoundarySet& bcs) const;


    // Helpers (EngineOperators.cpp)

        //- A vol field as an operator input (with its boundary conditions;
        //  withBcFlux: the flux needed by inletOutlet-type conditions must
        //  exist)
        fv::VolIn volIn(const Field& f, bool withBcFlux = true) const;

        fv::SurfIn surfIn(const Field& f) const;

        fv::VolOut volOut(Field& f);

        fv::SurfOut surfOut(Field& f);

        //- Id of the result field of an operator: created (calculated
        //  patches) on first use, reused afterwards. It must differ from
        //  the inputs.
        int resultField
        (
            const char* name,
            FieldKind kind,
            std::initializer_list<const Field*> inputs
        );

        //- oldTime(): the registered old-time field, or the field itself
        const Field& oldTimeOf(const Field& f) const;

        //- fvMatrix construction: psi.boundaryField().updateCoeffs()
        void updateCoeffs(Field& psi);

        //- OpenFOAM refuses matrix coefficients of calculated patches
        void requireCoefficientBcs(const Field& psi, const char* op) const;

        //- The face weights for the interpolation scheme (mesh weights for
        //  linear; scheme weights in w otherwise)
        const scalar* interpolationWeights
        (
            const fv::InterpScheme& scheme,
            const Field& vf,
            const Field* flux,
            fv::ScratchPool::Handle& w,
            fv::ScratchPool::Handle& grad
        );

        //- interpolate(vf) with the scheme (including its correction)
        void interpolateWith
        (
            const fv::InterpScheme& scheme,
            const Field& vf,
            const Field* flux,
            fv::SurfOut out
        );

        //- Check that the named gradient scheme is Gauss linear
        void checkGradScheme(const std::string& name) const;

        const Field* fluxFor
        (
            const fv::InterpScheme& scheme,
            const char* callFlux,
            const char* what
        );

        MatrixEntry& matrix(int id);

        const MatrixEntry& matrix(int id) const;

        //- A new empty matrix for the field psiId, returns its id
        int newMatrix(int psiId);

        //- OpenFOAM's needReference(): no patch fixes the value
        bool needReference(const Field& psi) const;

public:

    explicit EngineImpl(const EngineOptions& options);

    ~EngineImpl() override;


    // Device, mesh and fields (Engine.cpp)

        DeviceInfo deviceInfo() const override;

        MemoryInfo memoryInfo() const override;

        unsigned fp32Kernels() const override
        {
            return fp32Kernels_;
        }

        void synchronize() override;

        void stageMark(const char* what) override;

        std::string stageReport(int nSteps) override;

        void setMesh(const MeshView& view) override;

        MeshSummary meshSummary() const override;

        double maxCellClosure() override;

        ColumnsSummary buildColumns(Axis axis, scalar tolerance) override;

        void columns
        (
            std::vector<label>& offsets,
            std::vector<label>& cells
        ) const override;

        int addField(const FieldView& view) override;

        int findField(const char* name) const override;

        int nFields() const override;

        const char* fieldName(int id) const override;

        FieldKind fieldKind(int id) const override;

        void downloadField(int id, const FieldOutView& out) override;

        void evaluateBoundaries(int id) override;

        void setOldTime(int fieldId, int oldFieldId) override;

        void assignField(int target, int source) override;

        void setSchemes(const SchemeEntry* entries, int n) override;

        void setSolvers(const SolverEntry* entries, int n) override;

        void setFluxRequired(const char* name) override;

        void setDeltaT(scalar deltaT, scalar deltaT0) override;


    // Operators and matrices (EngineOperators.cpp)

        int fvc(const FvcCall& call) override;

        int fvm(const FvmCall& call) override;

        int uploadMatrix(int fieldId, const MatrixInView& in) override;

        void matrixAdd(int target, int other) override;

        void matrixSubtract(int target, int other) override;

        void matrixNegate(int id) override;

        void matrixAddSource(int id, const char* name, int sign) override;

        void matrixRelax(int id, scalar alpha) override;

        void matrixSetReference(int id, label cell, scalar value) override;

        int matrixField(int id, MatrixField what, const char* result) override;

        MatrixResidual matrixResidual(int id, int cmpt) override;

        SolveResult solve(int id, const char* name) override;

        MatrixInfo matrixInfo(int id) const override;

        void downloadMatrix(int id, const MatrixOutView& out) override;

        void destroyMatrix(int id) override;

        int copyMatrix(int id) override;


    // Field algebra and flux helpers (EngineAlgebra.cu)

        int fieldOp(const FieldOpCall& call) override;

        void fieldProgram(const FieldProgramCall& call) override;

        void assignValues
        (
            int target,
            int source,
            bool internal,
            const std::int8_t* patchMask
        ) override;

        AdjustPhiResult adjustPhi(int phi, const std::int8_t* fixed) override;

        int mulesCorrect(const MulesCall& call) override;

        int interfaceCompression(const InterfaceCompressionCall& call) override;

        int interfaceNormal(const InterfaceNormalCall& call) override;

        void constrainPressure(int p, int U, int phiHbyA, int rAUf) override;

        label beamHeatSource(const BeamHeatSourceCall& call) override;

        void setRayGrid(const RayGridView& grid) override;

        BeamRayTraceResult beamRayTrace(const BeamRayTraceCall& call) override;

        int beamViscousDissipation
        (
            const char* result,
            const char* mu,
            const char* gradU,
            const char* divPhi
        ) override;

        void beamThermoSources(const BeamThermoCall& call) override;

        bool beamLatentRhs(const BeamLatentRhsCall& call) override;

        void beamMomentumSources(const BeamMomentumCall& call) override;

        scalar beamEpsilonUpdate(const BeamEpsilonCall& call) override;

        void beamTemperatureMatrix
        (
            const BeamTemperatureMatrixCall& call
        ) override;

        CourantNumber courantNumber(int phi, scalar deltaT) override;

        void accumulatePatchSums(int surfaceScalar, scalar weight) override;

        PatchSums patchSums() override;

        CourantNumber interfaceCourantNumber
        (
            int phi,
            int alpha,
            scalar deltaT
        ) override;

        VolumeFractionStats volumeFractionStats(int alpha) override;

        ContinuityErrors continuityErrors(int phi, scalar deltaT) override;

private:

        //- max(x[0..n)) to the host (synchronises the stream); n > 0
        scalar deviceMax(const scalar* x, label n);

        //- min(x[0..n)) to the host (synchronises the stream); n > 0
        scalar deviceMin(const scalar* x, label n);

        //- max(x[0..n)) and min(x[0..n)) into a device scalar (no
        //  synchronisation); n > 0
        void deviceMaxTo(const scalar* x, label n, scalar* out);

        void deviceMinTo(const scalar* x, label n, scalar* out);

        //- The Courant numbers from surfaceSum(mag(phi)) and its ratio to V
        //  (one readback)
        CourantNumber courantFrom
        (
            const scalar* sumPhi,
            const scalar* perV,
            scalar deltaT
        );

        //- Device copies of the per-patch masks given to fieldProgram (and
        //  assignValues with GPUFV_SPEEDUP bit 2), by contents: uploaded
        //  once, constant afterwards
        std::map<std::vector<std::int8_t>, DeviceBuffer<std::int8_t>> patchMasks_;

        //- The device copy of a per-patch mask (one value per patch)
        const std::int8_t* devicePatchMask(const std::int8_t* mask);

        //- Work memory of the flux helpers
        DeviceBuffer<std::int8_t> patchFlags_;
        DeviceBuffer<unsigned char> maxTemp_;
        DeviceBuffer<scalar> maxResult_;
        PinnedBuffer<scalar> hostScalar_;
        DeviceBuffer<label> deposits_;

        //- beamRayTrace: the lattice (setRayGrid), the launch table (s_x,
        //  s_z, share per ray, made for rayTableSpacing_ and
        //  rayTableExtent_) and work memory (deposit records and their
        //  sorted copies, per-ray escaped and lost power, CUB temporary
        //  storage, the three diagnostic sums)
        label rayNx_ = 0, rayNy_ = 0, rayNz_ = 0;
        scalar rayY0_ = 0;
        DeviceBuffer<scalar> rayXe_, rayYe_, rayZe_;
        DeviceBuffer<label> rayCells_;
        scalar rayTableSpacing_ = -1, rayTableExtent_ = -1;
        label nRays_ = 0;
        DeviceBuffer<scalar> rayTable_;
        DeviceBuffer<label> rayKeys_, rayKeysSorted_;
        DeviceBuffer<scalar> rayPower_, rayPowerSorted_;
        DeviceBuffer<scalar> rayEscaped_, rayLost_;
        //- With diagnostics: per ray, where it left the lattice and its
        //  deposits in metal B
        DeviceBuffer<int> rayExit_;
        DeviceBuffer<scalar> rayAbsB_;
        DeviceBuffer<unsigned char> rayCubTemp_;
        DeviceBuffer<scalar> raySums_;

        //- beamRayTrace's ray paths (pathEvery): the launch table on the
        //  host, the recorded rays (made for rayPathEvery_ and the table)
        //  and their vertices, vertex counts and ends
        std::vector<scalar> rayTableHost_;
        label rayPathEvery_ = -1;
        DeviceBuffer<label> rayPathRays_;
        DeviceBuffer<scalar> rayPathV_;
        DeviceBuffer<int> rayPathN_, rayPathEnd_;
};

} // namespace detail
} // namespace gpufv
