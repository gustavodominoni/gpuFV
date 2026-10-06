// Engine implementation: device, mesh, field registry and settings.
// Operators and matrices are in EngineOperators.cpp.

#include "EngineImpl.hpp"

#include <cstring>

#include "mesh/MeshChecks.hpp"

namespace gpufv
{
namespace detail
{

// * * * * * * * * * * * * * * * * * Helpers  * * * * * * * * * * * * * * * //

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
    return *fields_[id];
}


const Field& EngineImpl::field(const int id) const
{
    return const_cast<EngineImpl*>(this)->field(id);
}


const Field* EngineImpl::lookup(const std::string& name) const
{
    const auto iter = fieldIndex_.find(name);
    return iter == fieldIndex_.end() ? nullptr : fields_[iter->second].get();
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
    matrices_.clear();
    matrixPool_.clear();
    amgx_ = linsolve::AmgxCache();
    structuredMg_ = linsolve::StructuredMgCache();
    scratch_ = fv::ScratchPool();
    reconstructInv_.release();
    fields_.clear();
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
    return m;
}


void EngineImpl::synchronize()
{
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream_));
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
    if (meshBackend_ == MeshBackend::structured)
    {
        mesh->enableStructured();
    }
    mesh_ = std::move(mesh);
}


MeshSummary EngineImpl::meshSummary() const
{
    requireMesh("meshSummary");
    return mesh_->summary();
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
    return field(id).name.c_str();
}


FieldKind EngineImpl::fieldKind(const int id) const
{
    return field(id).kind;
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
