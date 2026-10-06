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
// AmgX is given the matrix scaled by s = sign/mean|diag| (and the residual
// scaled by s), so its coefficients are O(1) with a positive diagonal:
// OpenFOAM's pressure matrices are negative definite with coefficients that
// scale with the time step (1e-20 and below at small steps), and AmgX's
// absolute thresholds fail on those. The cycle approximates
// (sA)^-1 (s r) = A^-1 r.
//
// AmgX runs on the legacy default stream: the engine stream is synchronised
// before and the device after each AmgX call.

#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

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

    DeviceBuffer<scalar> values_;      //!< CSR values, scaled
    DeviceBuffer<scalar> prevValues_;  //!< of the last matrix seen

    //- Matrix changes to tolerate before setting the hierarchy up again
    //  (GPUFV_AMGX_REUSE, default 0: every change), and those seen since
    //  the last setup
    int maxReuse_ = 0;
    int changesSinceSetup_ = 0;
    DeviceBuffer<scalar> rhs_;         //!< scaled residual
    DeviceBuffer<int> changed_;
    std::vector<scalar> hostDiag_;

    bool setup_ = false;

    //- The scale of the matrix the hierarchy was set up from
    //  (sign/mean|diag|), applied to the residuals given to the cycle
    scalar scale_ = 1;
    int nSetups_ = 0;
    int nReuses_ = 0;

    //- Wall time in update and apply since the last resetTimes()
    double updateMs_ = 0;
    double applyMs_ = 0;
    int nApplies_ = 0;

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

    //- Wall times (synchronised) of update and of the cycles, and the
    //  number of cycles, since the last resetTimes()
    double updateMs() const
    {
        return updateMs_;
    }

    double applyMs() const
    {
        return applyMs_;
    }

    int nApplies() const
    {
        return nApplies_;
    }

    void resetTimes()
    {
        updateMs_ = applyMs_ = 0;
        nApplies_ = 0;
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


//- AmgX configuration of the preconditioner: one V-cycle of classical AMG
//  with Jacobi smoothing, deterministic
const char* defaultAmgxConfig();

//- The configuration in use: the JSON file named by the environment
//  variable GPUFV_AMGX_CONFIG (for tuning), or the default
std::string amgxConfig();

} // namespace linsolve
} // namespace gpufv
