// AmgX preconditioner (see Amgx.hpp).

#include "linsolve/Amgx.hpp"

#include <mutex>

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
    const MeshPtrs m = A.mesh;
    const label nI = m.nInternalFaces;
    const label n = n_;
    const label nnz = csr_.nnz;

    // The sign of the matrix, from its first diagonal coefficient
    if (!setup_)
    {
        scalar d0 = 0;
        GPUFV_CUDA_CHECK
        (
            cudaMemcpyAsync
            (
                &d0, A.diag, sizeof(scalar), cudaMemcpyDeviceToHost, stream
            )
        );
        GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));
        negate_ = d0 < 0;
    }
    const scalar sign = negate_ ? -1 : 1;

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
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));

    if (!setup_)
    {
        amgxCheck
        (
            AMGX_matrix_upload_all
            (
                h_->A, n, nnz, 1, 1, csr_.rowPtr, csr_.colIdx, values,
                nullptr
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
            AMGX_matrix_replace_coefficients(h_->A, n, nnz, values, nullptr),
            "replace coefficients"
        );
        amgxCheck(AMGX_solver_resetup(h_->solver, h_->A), "resetup");
    }
    GPUFV_CUDA_CHECK(cudaDeviceSynchronize());
    nSetups_++;
}


void AmgxPreconditioner::apply
(
    const scalar* r,
    scalar* w,
    cudaStream_t stream
)
{
    const label n = n_;
    const scalar* rhs = r;
    if (negate_)
    {
        rhs_.resize(n);
        scalar* neg = rhs_.data();
        parallelFor
        (
            n,
            [=] __device__ (const label c)
            {
                neg[c] = -r[c];
            },
            stream
        );
        rhs = neg;
    }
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
        p = std::make_unique<AmgxPreconditioner>
        (
            mesh, defaultAmgxConfig(), device
        );
    }
    return *p;
}


const char* defaultAmgxConfig()
{
    return R"({
    "config_version": 2,
    "determinism_flag": 1,
    "solver": {
        "scope": "amg",
        "solver": "AMG",
        "algorithm": "AGGREGATION",
        "selector": "SIZE_2",
        "smoother": {
            "scope": "jacobi",
            "solver": "BLOCK_JACOBI",
            "relaxation_factor": 0.8,
            "monitor_residual": 0,
            "print_solve_stats": 0
        },
        "presweeps": 1,
        "postsweeps": 2,
        "coarse_solver": "NOSOLVER",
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
