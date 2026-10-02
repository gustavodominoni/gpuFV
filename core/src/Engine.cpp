// Engine implementation: device, mesh and field registry.

#include "gpufv/Engine.hpp"

#include <cstring>
#include <string>
#include <unordered_map>

#include "device/Cuda.hpp"
#include "device/DeviceBuffer.hpp"
#include "fields/Field.hpp"
#include "mesh/MeshChecks.hpp"
#include "mesh/UnstructuredMesh.hpp"

namespace gpufv
{

namespace
{

class EngineImpl
:
    public Engine
{
    int device_ = 0;
    cudaStream_t stream_ = nullptr;
    DeviceInfo info_;

    std::unique_ptr<UnstructuredMesh> mesh_;
    std::vector<std::unique_ptr<Field>> fields_;
    std::unordered_map<std::string, int> fieldIndex_;

    void requireMesh(const char* what) const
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

    Field& field(const int id)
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

    const Field& field(const int id) const
    {
        return const_cast<EngineImpl*>(this)->field(id);
    }

    const Field* lookup(const std::string& name) const
    {
        const auto iter = fieldIndex_.find(name);
        return iter == fieldIndex_.end() ? nullptr : fields_[iter->second].get();
    }

public:

    explicit EngineImpl(const EngineOptions& options)
    :
        device_(options.device)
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
        std::strncpy(info_.name, prop.name, sizeof(info_.name) - 1);
        info_.computeMajor = prop.major;
        info_.computeMinor = prop.minor;
        info_.multiProcessorCount = prop.multiProcessorCount;
        info_.totalMemory = prop.totalGlobalMem;
        GPUFV_CUDA_CHECK(cudaDriverGetVersion(&info_.driverVersion));
        GPUFV_CUDA_CHECK(cudaRuntimeGetVersion(&info_.runtimeVersion));
    }

    ~EngineImpl() override
    {
        // Release device memory before the stream
        fields_.clear();
        mesh_.reset();
        if (stream_)
        {
            cudaStreamDestroy(stream_);
        }
    }

    DeviceInfo deviceInfo() const override
    {
        return info_;
    }

    MemoryInfo memoryInfo() const override
    {
        MemoryInfo m;
        GPUFV_CUDA_CHECK(cudaSetDevice(device_));
        GPUFV_CUDA_CHECK(cudaMemGetInfo(&m.deviceFree, &m.deviceTotal));
        m.allocatedBytes = DeviceAllocationStats::bytes();
        m.allocationCount = DeviceAllocationStats::count();
        return m;
    }

    void synchronize() override
    {
        GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    void setMesh(const MeshView& view) override
    {
        if (mesh_)
        {
            throw Error(ErrorCode::invalidState, "setMesh: mesh already set");
        }
        GPUFV_CUDA_CHECK(cudaSetDevice(device_));
        mesh_ = std::make_unique<UnstructuredMesh>(view);
    }

    MeshSummary meshSummary() const override
    {
        requireMesh("meshSummary");
        return mesh_->summary();
    }

    double maxCellClosure() override
    {
        requireMesh("maxCellClosure");
        GPUFV_CUDA_CHECK(cudaSetDevice(device_));
        return gpufv::maxCellClosure(*mesh_, stream_);
    }

    ColumnsSummary buildColumns(const Axis axis, const scalar tolerance) override
    {
        requireMesh("buildColumns");
        return mesh_->buildColumns(axis, tolerance).summary;
    }

    void columns
    (
        std::vector<label>& offsets,
        std::vector<label>& cells
    ) const override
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

    int addField(const FieldView& view) override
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
        f->nInternal =
            view.kind == FieldKind::surfaceScalar ? ms.nInternalFaces : ms.nCells;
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

    int findField(const char* name) const override
    {
        const auto iter = fieldIndex_.find(name ? name : "");
        return iter == fieldIndex_.end() ? -1 : iter->second;
    }

    int nFields() const override
    {
        return int(fields_.size());
    }

    const char* fieldName(const int id) const override
    {
        return field(id).name.c_str();
    }

    FieldKind fieldKind(const int id) const override
    {
        return field(id).kind;
    }

    void downloadField(const int id, const FieldOutView& out) override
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

    void evaluateBoundaries(const int id) override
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
                        "evaluateBoundaries " + f.name + ": "
                      + bcs.UName() + " is not a vol vector field"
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
};

} // namespace


std::unique_ptr<Engine> Engine::create(const EngineOptions& options)
{
    return std::make_unique<EngineImpl>(options);
}

} // namespace gpufv
