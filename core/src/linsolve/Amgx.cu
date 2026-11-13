// AmgX preconditioner (see Amgx.hpp).

#include "linsolve/Amgx.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>

#include <amgx_c.h>

#include "device/Cuda.hpp"

namespace gpufv
{
namespace linsolve
{

namespace
{

void amgxCheck(const AMGX_RC rc, const char* what)
{
    if (rc != AMGX_RC_OK)
    {
        char msg[4096] = {};
        AMGX_get_error_string(rc, msg, sizeof(msg));
        throw Error
        (
            ErrorCode::internal,
            std::string("AmgX ") + what + ": " + msg
        );
    }
}


//- AmgX's messages (version banner, statistics) are not printed
void silentPrint(const char*, int)
{}


//- Adds the wall time of its scope to acc (milliseconds)
struct ScopeTimer
{
    double& acc;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

    ~ScopeTimer()
    {
        acc += std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now() - t0
        ).count();
    }
};


//- The library state shared by all preconditioners of the process:
//  AMGX_initialize and one resources object (AmgX's device memory pool is
//  global, so all solvers share one set of resources), released with the
//  last user. One device per process.
struct Library
{
    std::mutex mutex;
    int users = 0;
    int device = -1;
    AMGX_config_handle cfg = nullptr;
    AMGX_resources_handle rsrc = nullptr;
};

Library& library()
{
    static Library lib;
    return lib;
}

AMGX_resources_handle acquireLibrary(const int device)
{
    Library& lib = library();
    std::lock_guard<std::mutex> lock(lib.mutex);
    if (lib.users == 0)
    {
        AMGX_register_print_callback(&silentPrint);
        amgxCheck(AMGX_initialize(), "initialize");
        int dev = device;
        try
        {
            amgxCheck
            (
                AMGX_config_create(&lib.cfg, "config_version=2"),
                "config"
            );
            amgxCheck
            (
                AMGX_resources_create(&lib.rsrc, lib.cfg, nullptr, 1, &dev),
                "resources"
            );
        }
        catch (...)
        {
            if (lib.cfg) AMGX_config_destroy(lib.cfg);
            lib.cfg = nullptr;
            AMGX_finalize();
            throw;
        }
        lib.device = device;
    }
    else if (device != lib.device)
    {
        throw Error
        (
            ErrorCode::unsupported,
            "AmgX: engines on different devices in one process"
        );
    }
    lib.users++;
    return lib.rsrc;
}

void releaseLibrary()
{
    Library& lib = library();
    std::lock_guard<std::mutex> lock(lib.mutex);
    if (--lib.users == 0)
    {
        AMGX_resources_destroy(lib.rsrc);
        AMGX_config_destroy(lib.cfg);
        lib.rsrc = nullptr;
        lib.cfg = nullptr;
        lib.device = -1;
        AMGX_finalize();
    }
}

} // namespace


struct AmgxPreconditioner::Handles
{
    AMGX_config_handle cfg = nullptr;
    AMGX_matrix_handle A = nullptr;
    AMGX_vector_handle x = nullptr;
    AMGX_vector_handle b = nullptr;
    AMGX_solver_handle solver = nullptr;

    void destroy() noexcept
    {
        if (solver) AMGX_solver_destroy(solver);
        if (x) AMGX_vector_destroy(x);
        if (b) AMGX_vector_destroy(b);
        if (A) AMGX_matrix_destroy(A);
        if (cfg) AMGX_config_destroy(cfg);
        solver = nullptr;
        x = b = nullptr;
        A = nullptr;
        cfg = nullptr;
    }
};


AmgxPreconditioner::AmgxPreconditioner
(
    UnstructuredMesh& mesh,
    const std::string& config,
    const int device
)
:
    h_(std::make_unique<Handles>())
{
    csr_ = mesh.lduCsr();
    n_ = mesh.summary().nCells;
    values_.resize(csr_.nnz);
    prevValues_.resize(csr_.nnz);
    if (const char* reuse = std::getenv("GPUFV_AMGX_REUSE"))
    {
        maxReuse_ = std::max(0, std::atoi(reuse));
    }

    // Double precision throughout. AmgX 2.5 does not support its mixed
    // modes (dDFI) with CUDA >= 10.1, and a single-precision cycle (dFFI)
    // was only ~10% faster per cycle but stalled the 1e-12 solves of
    // EB_3D_coarse's p_rgh (docs/status.md).
    AMGX_resources_handle rsrc = acquireLibrary(device);
    try
    {
        const AMGX_Mode mode = AMGX_mode_dDDI;
        amgxCheck(AMGX_config_create(&h_->cfg, config.c_str()), "config");
        amgxCheck(AMGX_matrix_create(&h_->A, rsrc, mode), "matrix");
        amgxCheck(AMGX_vector_create(&h_->x, rsrc, mode), "vector");
        amgxCheck(AMGX_vector_create(&h_->b, rsrc, mode), "vector");
        amgxCheck
        (
            AMGX_solver_create(&h_->solver, rsrc, mode, h_->cfg),
            "solver"
        );
    }
    catch (...)
    {
        h_->destroy();
        releaseLibrary();
        throw;
    }
}


AmgxPreconditioner::~AmgxPreconditioner()
{
    cudaDeviceSynchronize();
    h_->destroy();
    releaseLibrary();
}


void AmgxPreconditioner::update(const LduSystem& A, cudaStream_t stream)
{
    const DeviceBucketScope bucketScope(DeviceBucket::multigrid);
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));
    const ScopeTimer timer{updateMs_};

    const MeshPtrs m = A.mesh;
    const label nI = m.nInternalFaces;
    const label n = n_;
    const label nnz = csr_.nnz;

    // The scale: the sign of the diagonal over its mean magnitude
    hostDiag_.resize(n);
    GPUFV_CUDA_CHECK
    (
        cudaMemcpyAsync
        (
            hostDiag_.data(), A.diag, n*sizeof(scalar),
            cudaMemcpyDeviceToHost, stream
        )
    );
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));
    double sumMag = 0;
    for (const scalar d : hostDiag_)
    {
        sumMag += std::abs(d);
    }
    const double meanMag = n > 0 ? sumMag/n : 0;
    const scalar sign =
        (n > 0 && hostDiag_[0] < 0 ? -1.0 : 1.0)
       /(meanMag > 0 ? meanMag : 1.0);

    scalar* values = values_.data();
    const scalar* D = A.diag;
    const scalar* L = A.lower;
    const scalar* U = A.upper;
    const int* diagSlot = csr_.diagSlot;
    const int* upperSlot = csr_.upperSlot;
    const int* lowerSlot = csr_.lowerSlot;
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            values[diagSlot[c]] = sign*D[c];
        },
        stream
    );
    parallelFor
    (
        nI,
        [=] __device__ (const label f)
        {
            values[upperSlot[f]] = sign*U[f];
            values[lowerSlot[f]] = sign*L[f];
        },
        stream
    );

    if (setup_)
    {
        // Unchanged coefficients: keep the hierarchy
        changed_.resize(1);
        changed_.setZero(stream);
        int* changed = changed_.data();
        const scalar* prev = prevValues_.data();
        parallelFor
        (
            nnz,
            [=] __device__ (const label i)
            {
                if (values[i] != prev[i])
                {
                    changed[0] = 1;
                }
            },
            stream
        );
        int h = 0;
        GPUFV_CUDA_CHECK
        (
            cudaMemcpyAsync
            (
                &h, changed, sizeof(int), cudaMemcpyDeviceToHost, stream
            )
        );
        GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!h)
        {
            nReuses_++;
            return;
        }
    }

    GPUFV_CUDA_CHECK
    (
        cudaMemcpyAsync
        (
            prevValues_.data(), values, nnz*sizeof(scalar),
            cudaMemcpyDeviceToDevice, stream
        )
    );

    // A new matrix: keep the hierarchy of an earlier one while allowed
    // (the Krylov loop uses the new matrix; the cycle is that of the
    // earlier one)
    if (setup_ && changesSinceSetup_ < maxReuse_)
    {
        changesSinceSetup_++;
        nReuses_++;
        GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    changesSinceSetup_ = 0;

    const void* data = values;
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));

    if (!setup_)
    {
        amgxCheck
        (
            AMGX_matrix_upload_all
            (
                h_->A, n, nnz, 1, 1, csr_.rowPtr, csr_.colIdx, data, nullptr
            ),
            "matrix upload"
        );
        amgxCheck(AMGX_solver_setup(h_->solver, h_->A), "setup");
        setup_ = true;
    }
    else
    {
        amgxCheck
        (
            AMGX_matrix_replace_coefficients(h_->A, n, nnz, data, nullptr),
            "replace coefficients"
        );
        amgxCheck(AMGX_solver_resetup(h_->solver, h_->A), "resetup");
    }
    GPUFV_CUDA_CHECK(cudaDeviceSynchronize());
    scale_ = sign;
    nSetups_++;
}


void AmgxPreconditioner::apply
(
    const scalar* r,
    scalar* w,
    cudaStream_t stream
)
{
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));
    const ScopeTimer timer{applyMs_};
    nApplies_++;

    const label n = n_;
    const scalar s = scale_;
    rhs_.resize(n);
    scalar* rhs = rhs_.data();
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            rhs[c] = s*r[c];
        },
        stream
    );
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));

    amgxCheck(AMGX_vector_upload(h_->b, n, 1, rhs), "vector upload");
    amgxCheck(AMGX_vector_set_zero(h_->x, n, 1), "vector set zero");
    amgxCheck
    (
        AMGX_solver_solve_with_0_initial_guess(h_->solver, h_->b, h_->x),
        "solve"
    );
    amgxCheck(AMGX_vector_download(h_->x, w), "vector download");
    GPUFV_CUDA_CHECK(cudaDeviceSynchronize());
}


AmgxPreconditioner& AmgxCache::get
(
    const std::string& field,
    UnstructuredMesh& mesh,
    const int device
)
{
    std::unique_ptr<AmgxPreconditioner>& p = map_[field];
    if (!p)
    {
        p = std::make_unique<AmgxPreconditioner>(mesh, amgxConfig(), device);
    }
    return *p;
}


std::string amgxConfig()
{
    const char* file = std::getenv("GPUFV_AMGX_CONFIG");
    if (!file || !*file)
    {
        return defaultAmgxConfig();
    }
    std::ifstream is(file);
    if (!is)
    {
        throw Error
        (
            ErrorCode::notFound,
            std::string("GPUFV_AMGX_CONFIG: cannot read ") + file
        );
    }
    std::ostringstream os;
    os << is.rdbuf();
    return os.str();
}


const char* defaultAmgxConfig()
{
    // Classical AMG (D2 interpolation, one aggressive coarsening level)
    // with Jacobi smoothing: the fastest per time step (setup included) of
    // the configurations compared on EB_3D_coarse's p_rgh systems, with
    // about 1.1x GAMG's iterations; aggregation AMG and AmgX's multicolour
    // GS/DILU smoothers were slower (docs/status.md)
    return R"({
    "config_version": 2,
    "determinism_flag": 1,
    "solver": {
        "scope": "amg",
        "solver": "AMG",
        "algorithm": "CLASSICAL",
        "interpolator": "D2",
        "aggressive_levels": 1,
        "smoother": {
            "scope": "jacobi",
            "solver": "BLOCK_JACOBI",
            "monitor_residual": 0,
            "print_solve_stats": 0
        },
        "presweeps": 1,
        "postsweeps": 1,
        "max_levels": 50,
        "cycle": "V",
        "max_iters": 1,
        "monitor_residual": 0,
        "store_res_history": 0,
        "print_solve_stats": 0,
        "print_grid_stats": 0,
        "obtain_timings": 0
    }
})";
}

} // namespace linsolve
} // namespace gpufv
