// AmgX algebraic multigrid as the preconditioner of gpuFV's solver for
// fvSolution's "GAMG" entries.
//
// OpenFOAM's GAMG is replaced by a flexible conjugate gradient whose
// preconditioner is one AmgX AMG cycle. The Krylov loop is gpuFV's, so
// OpenFOAM's normalised residual, tolerance, relTol, minIter and maxIter
// apply unchanged; AmgX only provides the multigrid cycle.
//
// One AmgX hierarchy per field: all solves of a field share it. Each solve
// compares the matrix coefficients with the previous solve's; unchanged
// coefficients (the PISO correctors of a time step) reuse the hierarchy,
// changed ones trigger AmgX's resetup (same sparsity, new values).
// Negative-definite matrices (OpenFOAM's pressure laplacians) are given to
// AmgX negated, with the residual negated accordingly.
//
// AmgX runs on the legacy default stream: the engine stream is synchronised
// before and the device after each AmgX call.

#pragma once

#include <map>
#include <memory>
#include <string>

#include "linsolve/LduOps.hpp"
#include "mesh/UnstructuredMesh.hpp"

namespace gpufv
{
namespace linsolve
{

class AmgxPreconditioner
{
    struct Handles;
    std::unique_ptr<Handles> h_;

    UnstructuredMesh::DeviceLduCsr csr_;
    label n_ = 0;

    DeviceBuffer<scalar> values_;      //!< CSR values
    DeviceBuffer<scalar> prevValues_;  //!< of the current hierarchy
    DeviceBuffer<scalar> rhs_;         //!< negated residual
    DeviceBuffer<int> changed_;

    bool setup_ = false;
    bool negate_ = false;
    int nSetups_ = 0;
    int nReuses_ = 0;

public:

    AmgxPreconditioner
    (
        UnstructuredMesh& mesh,
        const std::string& config,
        int device
    );

    ~AmgxPreconditioner();

    AmgxPreconditioner(const AmgxPreconditioner&) = delete;
    AmgxPreconditioner& operator=(const AmgxPreconditioner&) = delete;

    //- Give AmgX the solve's matrix; set the hierarchy up, or up again if
    //  the coefficients changed
    void update(const LduSystem& A, cudaStream_t stream);

    //- w = one AMG cycle applied to r, from a zero initial guess
    void apply(const scalar* r, scalar* w, cudaStream_t stream);

    //- Hierarchy (re)setups and reuses so far
    int nSetups() const
    {
        return nSetups_;
    }

    int nReuses() const
    {
        return nReuses_;
    }
};


//- The AmgX preconditioners of an engine, by field
class AmgxCache
{
    std::map<std::string, std::unique_ptr<AmgxPreconditioner>> map_;

public:

    AmgxPreconditioner& get
    (
        const std::string& field,
        UnstructuredMesh& mesh,
        int device
    );
};


//- AmgX configuration of the preconditioner: one V-cycle of aggregation
//  AMG with Jacobi smoothing, deterministic
const char* defaultAmgxConfig();

} // namespace linsolve
} // namespace gpufv
