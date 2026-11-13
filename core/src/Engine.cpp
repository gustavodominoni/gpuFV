// Engine implementation: device, mesh, field registry and settings.
// Operators and matrices are in EngineOperators.cpp.

#include "EngineImpl.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include <nvtx3/nvToolsExt.h>

#include "device/KernelTiming.hpp"
#include "mesh/MeshChecks.hpp"

namespace gpufv
{
namespace detail
{

// * * * * * * * * * * * * * * * * * Helpers  * * * * * * * * * * * * * * * //

namespace
{

std::uint64_t bitsOf(const scalar x)
{
    std::uint64_t b;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}


//- Whether a per-face quantity has the same bits for every face sharing an
//  index (the faces' 1-D or 2-D index of one direction)
struct IndexFunction
{
    std::vector<std::uint64_t> first;
    std::vector<char> seen;
    bool holds = true;

    explicit IndexFunction(const label n) : first(n), seen(n, 0) {}

    void add(const label idx, const scalar x)
    {
        const std::uint64_t b = bitsOf(x);
        if (!seen[idx])
        {
            seen[idx] = 1;
            first[idx] = b;
        }
        else if (first[idx] != b)
        {
            holds = false;
        }
    }
};


//- GPUFV_MESH_REPORT (Phase 8 step 0): geometry facts of a single
//  structured block, printed at setMesh; no behaviour change
void meshReport(const MeshView& v, const label n[3])
{
    const label nC = v.nCells;
    const label nF = v.nFaces;
    const label nI = v.nInternalFaces;
    const char* dirName = "xyz";
    const char* qName[4] = {"magSf", "weights", "deltaCoeffs", "nonOrthDeltaCoeffs"};
    const scalar* q[4] = {v.faceMagAreas, v.weights, v.deltaCoeffs, v.nonOrthDeltaCoeffs};

    struct Dir
    {
        label faces = 0;
        label offAxis = 0;        // a cross-direction Sf component not exactly 0
        label negZeroSf = 0;      // ... exactly -0
        label nonPositive = 0;    // the Sf component along it <= 0
        label corrNonZero = 0;    // a correction vector component not exactly 0
        label corrNegZero = 0;    // ... exactly -0
        std::vector<IndexFunction> along, across;  // per quantity
        std::set<std::uint64_t> distinct[4];
    } dir[3];
    for (int d = 0; d < 3; d++)
    {
        const label nAcross = nC/n[d];
        for (int k = 0; k < 4; k++)
        {
            dir[d].along.emplace_back(n[d]);
            dir[d].across.emplace_back(nAcross);
        }
    }

    // Internal faces in blockMesh's upper-triangular order (checked by
    // structuredBlock): each cell owns its +x, +y, +z faces
    label f = 0;
    for (label c = 0; c < nC; c++)
    {
        const label ijk[3] = {c % n[0], (c/n[0]) % n[1], c/(n[0]*n[1])};
        for (int d = 0; d < 3; d++)
        {
            if (ijk[d] == n[d] - 1)
            {
                continue;
            }
            Dir& D = dir[d];
            D.faces++;
            const int a = (d + 1) % 3, b = (d + 2) % 3;
            const label across =
                d == 0 ? ijk[1] + n[1]*ijk[2]
              : d == 1 ? ijk[0] + n[0]*ijk[2]
              : ijk[0] + n[0]*ijk[1];
            const scalar sa = v.faceAreas[3*f + a], sb = v.faceAreas[3*f + b];
            if (sa != 0 || sb != 0) D.offAxis++;
            if ((sa == 0 && std::signbit(sa)) || (sb == 0 && std::signbit(sb)))
            {
                D.negZeroSf++;
            }
            if (!(v.faceAreas[3*f + d] > 0)) D.nonPositive++;
            bool nz = false, neg = false;
            for (int e = 0; e < 3; e++)
            {
                const scalar x = v.nonOrthCorrectionVectors[3*f + e];
                nz = nz || x != 0;
                neg = neg || (x == 0 && std::signbit(x));
            }
            D.corrNonZero += nz;
            D.corrNegZero += neg;
            for (int k = 0; k < 4; k++)
            {
                D.along[k].add(ijk[d], q[k][f]);
                D.across[k].add(across, q[k][f]);
                D.distinct[k].insert(bitsOf(q[k][f]));
            }
            f++;
        }
    }

    std::string out = "gpuFV mesh report (GPUFV_MESH_REPORT)\n";
    char line[256];
    std::snprintf
    (
        line, sizeof(line), "  block %d x %d x %d, %d internal faces%s\n",
        int(n[0]), int(n[1]), int(n[2]), int(nI),
        f == nI ? "" : "  (face walk MISMATCH)"
    );
    out += line;
    for (int d = 0; d < 3; d++)
    {
        const Dir& D = dir[d];
        std::snprintf
        (
            line, sizeof(line),
            "  %c faces %d: Sf off-axis %d (-0 %d), Sf.%c <= 0 %d,"
            " nonOrthCorr nonzero %d (-0 %d)\n",
            dirName[d], int(D.faces), int(D.offAxis), int(D.negZeroSf),
            dirName[d], int(D.nonPositive), int(D.corrNonZero),
            int(D.corrNegZero)
        );
        out += line;
        for (int k = 0; k < 4; k++)
        {
            std::snprintf
            (
                line, sizeof(line),
                "    %-19s distinct %8zu  f(1-D along %c) %-3s"
                "  f(2-D across) %s\n",
                qName[k], D.distinct[k].size(), dirName[d],
                D.along[k].holds ? "yes" : "no",
                D.across[k].holds ? "yes" : "no"
            );
            out += line;
        }
    }

    // Boundary faces
    label bOff = 0, bCorr = 0;
    std::set<std::uint64_t> bDelta;
    for (label g = nI; g < nF; g++)
    {
        int zeros = 0;
        for (int e = 0; e < 3; e++)
        {
            zeros += v.faceAreas[3*g + e] == 0;
            bCorr += v.nonOrthCorrectionVectors[3*g + e] != 0;
        }
        bOff += zeros < 2;
        bDelta.insert(bitsOf(v.deltaCoeffs[g]));
    }
    std::snprintf
    (
        line, sizeof(line),
        "  boundary faces %d: Sf off-axis %d, nonOrthCorr nonzero components"
        " %d, deltaCoeffs distinct %zu\n",
        int(nF - nI), int(bOff), int(bCorr), bDelta.size()
    );
    out += line;

    // Cell volumes: distinct values, and whether V is a function of k only
    // or of (i, j) only
    std::set<std::uint64_t> vDistinct;
    IndexFunction vK(n[2]), vIJ(n[0]*n[1]);
    for (label c = 0; c < nC; c++)
    {
        vDistinct.insert(bitsOf(v.cellVolumes[c]));
        vK.add(c/(n[0]*n[1]), v.cellVolumes[c]);
        vIJ.add(c % (n[0]*n[1]), v.cellVolumes[c]);
    }
    std::snprintf
    (
        line, sizeof(line),
        "  V: distinct %zu, f(k) %s, f(i, j) %s\n",
        vDistinct.size(), vK.holds ? "yes" : "no", vIJ.holds ? "yes" : "no"
    );
    out += line;
    std::fputs(out.c_str(), stdout);
    std::fflush(stdout);
}

} // namespace


void EngineImpl::requireMesh(const char* what) const
{
    if (!mesh_)
    {
        throw Error
        (
            ErrorCode::invalidState,
            std::string(what) + ": no mesh has been set"
        );
    }
}


Field& EngineImpl::field(const int id)
{
    if (id < 0 || id >= int(fields_.size()))
    {
        throw Error
        (
            ErrorCode::notFound,
            "invalid field id " + std::to_string(id)
        );
    }
    requireNotReleased(*fields_[id]);
    return *fields_[id];
}


Field& EngineImpl::anyField(const int id)
{
    if (id < 0 || id >= int(fields_.size()))
    {
        throw Error
        (
            ErrorCode::notFound,
            "invalid field id " + std::to_string(id)
        );
    }
    return *fields_[id];
}


void EngineImpl::requireNotReleased(const Field& f) const
{
    if (f.released)
    {
        throw Error
        (
            ErrorCode::invalidState,
            "field '" + f.name + "' is used while released (releaseField):"
            " it must be an operator's result first"
        );
    }
}


void EngineImpl::releaseField(const int id)
{
    Field& f = anyField(id);
    if (f.released || f.internal.empty())
    {
        return;
    }
    if (!f.computed || f.oldTime >= 0)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "releaseField: " + f.name + " is not a plain operator result"
        );
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    if (f.internal.owned())
    {
        // Its own allocation (made before its first release): queued work
        // may still use it
        GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    else
    {
        fieldArena_.release(f.internal.data(), f.internal.size());
    }
    f.internal.release();
    f.released = true;
}


const Field& EngineImpl::field(const int id) const
{
    return const_cast<EngineImpl*>(this)->field(id);
}


const Field* EngineImpl::lookup(const std::string& name) const
{
    const auto iter = fieldIndex_.find(name);
    if (iter == fieldIndex_.end())
    {
        return nullptr;
    }
    requireNotReleased(*fields_[iter->second]);
    return fields_[iter->second].get();
}


Field& EngineImpl::namedField(const char* name, const char* what)
{
    const std::string n = name ? name : "";
    const auto iter = fieldIndex_.find(n);
    if (iter == fieldIndex_.end())
    {
        throw Error
        (
            ErrorCode::notFound,
            std::string(what) + ": field '" + n + "' does not exist"
        );
    }
    requireNotReleased(*fields_[iter->second]);
    return *fields_[iter->second];
}


BcDependencies EngineImpl::bcDependencies(const BoundarySet& bcs) const
{
    BcDependencies deps;

    if (bcs.needsPhi())
    {
        if (const Field* phi = lookup(bcs.phiName()))
        {
            deps.phiBoundary = phi->boundary.data();
        }
    }
    if (bcs.needsU())
    {
        if (const Field* U = lookup(bcs.UName()))
        {
            if (U->nCmpt != 3 || !U->bcs)
            {
                throw Error
                (
                    ErrorCode::invalidArgument,
                    bcs.UName() + " is not a vol vector field"
                );
            }
            deps.UBoundary = U->boundary.data();
            deps.UPatchHasTv = U->bcs->patchHasTvDevice();
            deps.UPatchTvMagSqr = U->bcs->patchTvMagSqrDevice();
        }
    }
    if (bcs.needsRho())
    {
        if (const Field* rho = lookup(bcs.rhoName()))
        {
            deps.rhoBoundary = rho->boundary.data();
        }
    }

    return deps;
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * //

EngineImpl::EngineImpl(const EngineOptions& options)
:
    device_(options.device),
    meshBackend_(options.meshBackend)
{
    int nDevices = 0;
    GPUFV_CUDA_CHECK(cudaGetDeviceCount(&nDevices));
    if (device_ < 0 || device_ >= nDevices)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "CUDA device " + std::to_string(device_)
          + " does not exist (" + std::to_string(nDevices)
          + " device(s) found)"
        );
    }

    // Kernels with FP32 arithmetic (Fp32Kernel bits, e.g. 7 for all): the
    // option, else GPUFV_FP32_KERNELS, else the validated default
    if (options.fp32Kernels >= 0)
    {
        fp32Kernels_ = unsigned(options.fp32Kernels);
    }
    else if (const char* e = std::getenv("GPUFV_FP32_KERNELS"))
    {
        fp32Kernels_ = unsigned(std::strtoul(e, nullptr, 0));
    }
    else
    {
        fp32Kernels_ = Fp32Kernel::defaults;
    }
    if (const char* e = std::getenv("GPUFV_THERMAL_FUSED"))
    {
        thermalFused_ = unsigned(std::strtoul(e, nullptr, 0));
    }

    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    GPUFV_CUDA_CHECK
    (
        cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)
    );

    cudaDeviceProp prop;
    GPUFV_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_));
    std::memcpy
    (
        info_.name, prop.name,
        std::min(std::strlen(prop.name), sizeof(info_.name) - 1)
    );
    info_.computeMajor = prop.major;
    info_.computeMinor = prop.minor;
    info_.multiProcessorCount = prop.multiProcessorCount;
    info_.totalMemory = prop.totalGlobalMem;
    GPUFV_CUDA_CHECK(cudaDriverGetVersion(&info_.driverVersion));
    GPUFV_CUDA_CHECK(cudaRuntimeGetVersion(&info_.runtimeVersion));
}


EngineImpl::~EngineImpl()
{
    // Finish queued work, then release device memory before the stream
    if (stream_)
    {
        cudaStreamSynchronize(stream_);
    }
    for (const StageMark& m : marks_)
    {
        cudaEventDestroy(m.event);
    }
    for (cudaEvent_t e : eventPool_)
    {
        cudaEventDestroy(e);
    }
    matrices_.clear();
    matrixPool_.clear();
    amgx_ = linsolve::AmgxCache();
    structuredMg_ = linsolve::StructuredMgCache();
    scratch_ = fv::ScratchPool();
    reconstructInv_.release();
    reconstructSfHat_.release();
    fields_.clear();
    defaultBcs_.clear();
    fieldArena_.clear();
    mesh_.reset();
    if (stream_)
    {
        cudaStreamDestroy(stream_);
    }
}


// * * * * * * * * * * * * * * * * * Device  * * * * * * * * * * * * * * * //

DeviceInfo EngineImpl::deviceInfo() const
{
    return info_;
}


MemoryInfo EngineImpl::memoryInfo() const
{
    MemoryInfo m;
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    GPUFV_CUDA_CHECK(cudaMemGetInfo(&m.deviceFree, &m.deviceTotal));
    m.allocatedBytes = DeviceAllocationStats::bytes();
    m.allocationCount = DeviceAllocationStats::count();
    for (int b = 0; b < int(DeviceBucket::count); b++)
    {
        m.buckets.emplace_back
        (
            deviceBucketName(b), DeviceAllocationStats::bucketBytes(b).load()
        );
    }
    return m;
}


void EngineImpl::synchronize()
{
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream_));
}


// * * * * * * * * * * * * * * * * * Profiling  * * * * * * * * * * * * * * //

void EngineImpl::stageMark(const char* what)
{
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    StageMark m;
    m.what = what ? what : "";
    if (eventPool_.empty())
    {
        GPUFV_CUDA_CHECK(cudaEventCreate(&m.event));
    }
    else
    {
        m.event = eventPool_.back();
        eventPool_.pop_back();
    }
    GPUFV_CUDA_CHECK(cudaEventRecord(m.event, stream_));
    m.hostMs =
        std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now().time_since_epoch()
        ).count();
    m.allocations = DeviceAllocationStats::count();
    nvtxMarkA(m.what.c_str());
    marks_.push_back(std::move(m));

    // Bound the pending events (one synchronisation per 4096 marks)
    if (marks_.size() >= 4096)
    {
        drainStageMarks();
    }
}


void EngineImpl::drainStageMarks()
{
    if (marks_.empty())
    {
        return;
    }
    GPUFV_CUDA_CHECK(cudaEventSynchronize(marks_.back().event));
    for (std::size_t i = 1; i < marks_.size(); i++)
    {
        const StageMark& a = marks_[i - 1];
        const StageMark& b = marks_[i];
        float ms = 0;
        GPUFV_CUDA_CHECK(cudaEventElapsedTime(&ms, a.event, b.event));
        auto iter = std::find_if
        (
            stageTotals_.begin(), stageTotals_.end(),
            [&](const StageTotals& t) { return t.what == b.what; }
        );
        if (iter == stageTotals_.end())
        {
            stageTotals_.push_back(StageTotals());
            stageTotals_.back().what = b.what;
            iter = std::prev(stageTotals_.end());
        }
        iter->gpuMs += ms;
        iter->hostMs += b.hostMs - a.hostMs;
        iter->allocations += b.allocations - a.allocations;
        iter->count++;
    }
    for (std::size_t i = 0; i + 1 < marks_.size(); i++)
    {
        eventPool_.push_back(marks_[i].event);
    }
    StageMark last = std::move(marks_.back());
    marks_.clear();
    marks_.push_back(std::move(last));
}


std::string EngineImpl::stageReport(const int nSteps)
{
    drainStageMarks();
    const double n = nSteps > 0 ? nSteps : 1;
    std::string out;
    char line[256];
    std::snprintf
    (
        line, sizeof(line), "%-36s %9s %9s %8s %7s\n",
        "stage (per step)", "GPU ms", "host ms", "allocs", "calls"
    );
    out += line;
    double gpu = 0, host = 0, allocs = 0;
    for (const StageTotals& t : stageTotals_)
    {
        std::snprintf
        (
            line, sizeof(line), "%-36s %9.2f %9.2f %8.1f %7.1f\n",
            t.what.c_str(), t.gpuMs/n, t.hostMs/n, t.allocations/n,
            t.count/n
        );
        out += line;
        gpu += t.gpuMs;
        host += t.hostMs;
        allocs += t.allocations;
    }
    std::snprintf
    (
        line, sizeof(line), "%-36s %9.2f %9.2f %8.1f  (%d steps)\n",
        "total", gpu/n, host/n, allocs/n, nSteps
    );
    out += line;
    stageTotals_.clear();

    // GPUFV_KERNEL_TIMING: the parallelFor kernels of the same steps
    out += kernelTiming::report(n);
    return out;
}


// * * * * * * * * * * * * * * * * * * Mesh  * * * * * * * * * * * * * * * //

void EngineImpl::setMesh(const MeshView& view)
{
    if (mesh_)
    {
        throw Error(ErrorCode::invalidState, "setMesh: mesh already set");
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    auto mesh = std::make_unique<UnstructuredMesh>(view);
    label n[3];
    if
    (
        meshBackend_ == MeshBackend::structured
     || (meshBackend_ == MeshBackend::automatic && mesh->structuredBlock(n))
    )
    {
        mesh->enableStructured();
    }
    const char* report = std::getenv("GPUFV_MESH_REPORT");
    if (report && *report && std::string(report) != "0")
    {
        if (mesh->structuredBlock(n))
        {
            meshReport(view, n);
        }
        else
        {
            std::puts("gpuFV mesh report: not a single structured block");
            std::fflush(stdout);
        }
    }
    mesh->setFp32Kernels(fp32Kernels_);
    mesh_ = std::move(mesh);
}


MeshSummary EngineImpl::meshSummary() const
{
    requireMesh("meshSummary");
    MeshSummary s = mesh_->summary();
    s.structured = mesh_->structured();
    if (s.structured)
    {
        mesh_->structuredSize(s.blockSize[0], s.blockSize[1], s.blockSize[2]);
    }
    return s;
}


double EngineImpl::maxCellClosure()
{
    requireMesh("maxCellClosure");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    return gpufv::maxCellClosure(*mesh_, stream_);
}


ColumnsSummary EngineImpl::buildColumns(const Axis axis, const scalar tolerance)
{
    requireMesh("buildColumns");
    return mesh_->buildColumns(axis, tolerance).summary;
}


void EngineImpl::columns
(
    std::vector<label>& offsets,
    std::vector<label>& cells
) const
{
    requireMesh("columns");
    const Columns* c = mesh_->columns();
    if (!c)
    {
        throw Error(ErrorCode::invalidState, "columns: not built");
    }
    offsets = c->offsets;
    cells = c->cells;
}


// * * * * * * * * * * * * * * * * * Fields  * * * * * * * * * * * * * * * //

int EngineImpl::addField(const FieldView& view)
{
    const DeviceBucketScope bucketScope(DeviceBucket::fields);
    requireMesh("addField");

    const std::string name = view.name ? view.name : "";
    if (name.empty())
    {
        throw Error(ErrorCode::invalidArgument, "addField: unnamed field");
    }
    if (fieldIndex_.count(name))
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "addField: field " + name + " already exists"
        );
    }

    const MeshSummary& ms = mesh_->summary();
    const std::vector<PatchInfo>& patches = mesh_->patches();

    auto f = std::make_unique<Field>();
    f->name = name;
    f->kind = view.kind;
    f->dimensions = view.dimensions;
    f->nCmpt = nComponents(view.kind);
    f->nInternal = isSurface(view.kind) ? ms.nInternalFaces : ms.nCells;
    f->nBoundary = ms.nBoundaryFaces;

    const int nc = f->nCmpt;
    const label ni = f->nInternal;
    const label nb = f->nBoundary;

    if (!view.internal && ni > 0)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "addField " + name + ": no internal values"
        );
    }
    if (!view.patches && ms.nPatches > 0)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "addField " + name + ": no patch values"
        );
    }

    // Internal values: interleaved -> component-major
    std::vector<scalar> internal(std::size_t(nc)*ni);
    for (label i = 0; i < ni; i++)
    {
        for (int d = 0; d < nc; d++)
        {
            internal[std::size_t(d)*ni + i] = view.internal[nc*i + d];
        }
    }

    // Boundary values, patch by patch (empty patches stay zero)
    std::vector<scalar> boundary(std::size_t(nc)*nb, 0);
    for (label p = 0; p < ms.nPatches; p++)
    {
        const PatchFieldView& pv = view.patches[p];
        const PatchInfo& mp = patches[p];

        if (mp.empty)
        {
            continue;
        }
        if (pv.size != mp.size)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "addField " + name + ": patch " + mp.name
              + " has " + std::to_string(pv.size) + " values, expected "
              + std::to_string(mp.size)
            );
        }
        if (!pv.value && pv.size > 0)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "addField " + name + ": patch " + mp.name
              + " has no values"
            );
        }
        for (label i = 0; i < pv.size; i++)
        {
            for (int d = 0; d < nc; d++)
            {
                boundary[std::size_t(d)*nb + mp.boundaryStart + i] =
                    pv.value[nc*i + d];
            }
        }
    }

    GPUFV_CUDA_CHECK(cudaSetDevice(device_));

    if (f->isVol())
    {
        f->bcs = std::make_unique<BoundarySet>(*mesh_, view, nc);
    }

    f->internal.upload(internal.data(), internal.size());
    f->boundary.upload(boundary.data(), boundary.size());

    const int id = int(fields_.size());
    fieldIndex_[name] = id;
    fields_.push_back(std::move(f));
    return id;
}


int EngineImpl::findField(const char* name) const
{
    const auto iter = fieldIndex_.find(name ? name : "");
    return iter == fieldIndex_.end() ? -1 : iter->second;
}


int EngineImpl::nFields() const
{
    return int(fields_.size());
}


const char* EngineImpl::fieldName(const int id) const
{
    return const_cast<EngineImpl*>(this)->anyField(id).name.c_str();
}


FieldKind EngineImpl::fieldKind(const int id) const
{
    return const_cast<EngineImpl*>(this)->anyField(id).kind;
}


void EngineImpl::downloadField(const int id, const FieldOutView& out)
{
    const Field& f = field(id);
    const MeshSummary& ms = mesh_->summary();
    const std::vector<PatchInfo>& patches = mesh_->patches();

    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    synchronize();

    const int nc = f.nCmpt;
    const label ni = f.nInternal;
    const label nb = f.nBoundary;

    std::vector<scalar> internal(f.internal.size());
    std::vector<scalar> boundary(f.boundary.size());
    f.internal.download(internal.data());
    f.boundary.download(boundary.data());

    if (out.internal)
    {
        for (label i = 0; i < ni; i++)
        {
            for (int d = 0; d < nc; d++)
            {
                out.internal[nc*i + d] = internal[std::size_t(d)*ni + i];
            }
        }
    }

    if (out.patchValues)
    {
        for (label p = 0; p < ms.nPatches; p++)
        {
            scalar* dest = out.patchValues[p];
            const PatchInfo& mp = patches[p];
            if (!dest || mp.empty)
            {
                continue;
            }
            for (label i = 0; i < mp.size; i++)
            {
                for (int d = 0; d < nc; d++)
                {
                    dest[nc*i + d] =
                        boundary[std::size_t(d)*nb + mp.boundaryStart + i];
                }
            }
        }
    }
}


void EngineImpl::evaluateBoundaries(const int id)
{
    Field& f = field(id);
    if (!f.isVol())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "evaluateBoundaries: " + f.name + " is not a vol field"
        );
    }

    const BoundarySet& bcs = *f.bcs;
    BcDependencies deps;
    try
    {
        deps = bcDependencies(bcs);
    }
    catch (const Error& e)
    {
        throw Error(e.code(), "evaluateBoundaries " + f.name + ": " + e.what());
    }

    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    bcs.evaluate
    (
        mesh_->ptrs(),
        f.internal.data(),
        f.boundary.data(),
        deps,
        stream_
    );
}


void EngineImpl::setOldTime(const int fieldId, const int oldFieldId)
{
    Field& f = field(fieldId);
    const Field& f0 = field(oldFieldId);
    if (fieldId == oldFieldId)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "setOldTime: " + f.name + " cannot be its own old time"
        );
    }
    if (f0.kind != f.kind)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "setOldTime: " + f0.name + " is not of the same type as "
          + f.name
        );
    }
    f.oldTime = oldFieldId;
}


void EngineImpl::assignField(const int target, const int source)
{
    Field& t = field(target);
    const Field& s = field(source);
    if (s.kind != t.kind)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "assignField: " + s.name + " is not of the same type as "
          + t.name
        );
    }
    if (target == source)
    {
        return;
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    GPUFV_CUDA_CHECK
    (
        cudaMemcpyAsync
        (
            t.internal.data(), s.internal.data(), s.internal.bytes(),
            cudaMemcpyDeviceToDevice, stream_
        )
    );
    GPUFV_CUDA_CHECK
    (
        cudaMemcpyAsync
        (
            t.boundary.data(), s.boundary.data(), s.boundary.bytes(),
            cudaMemcpyDeviceToDevice, stream_
        )
    );
}


// * * * * * * * * * * * * * * * * Settings  * * * * * * * * * * * * * * * //

void EngineImpl::setSchemes(const SchemeEntry* entries, const int n)
{
    schemes_.set(entries, n);
}


void EngineImpl::setSolvers(const SolverEntry* entries, const int n)
{
    solvers_.set(entries, n);
}


void EngineImpl::setFluxRequired(const char* name)
{
    if (!name || !*name)
    {
        throw Error(ErrorCode::invalidArgument, "setFluxRequired: no name");
    }
    fluxRequired_.insert(name);
}


void EngineImpl::setDeltaT(const scalar deltaT, const scalar deltaT0)
{
    if (!(deltaT > 0))
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "setDeltaT: deltaT must be positive"
        );
    }
    deltaT_ = deltaT;
    deltaT0_ = deltaT0;
}

} // namespace detail


std::unique_ptr<Engine> Engine::create(const EngineOptions& options)
{
    return std::make_unique<detail::EngineImpl>(options);
}

} // namespace gpufv
