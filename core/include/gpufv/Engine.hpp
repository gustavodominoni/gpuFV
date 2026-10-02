// gpufv::Engine: the GPU side of a gpuFV session.
//
// An engine owns one device, the mesh uploaded to it and a registry of named
// fields. Solvers (added in later phases) operate on the engine's fields.
// This header is plain C++ so the OpenFOAM-side session can include it.

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "gpufv/FieldView.hpp"
#include "gpufv/MeshView.hpp"
#include "gpufv/Types.hpp"

namespace gpufv
{

struct EngineOptions
{
    int device = 0;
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

        //- Wait for all queued GPU work of this engine
        virtual void synchronize() = 0;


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

        virtual FieldKind fieldKind(int id) const = 0;

        //- Copy a field back into OpenFOAM's layout
        virtual void downloadField(int id, const FieldOutView& out) = 0;

        //- Update and evaluate the boundary conditions of a vol field, the
        //  equivalent of OpenFOAM's correctBoundaryConditions()
        virtual void evaluateBoundaries(int id) = 0;
};

//- Version string of the core library
const char* coreVersion() noexcept;

//- "release", or "oracle" for the bitwise-oracle build (no FMA contraction)
const char* coreBuildFlavour() noexcept;

} // namespace gpufv
