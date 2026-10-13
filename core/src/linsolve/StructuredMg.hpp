// Geometric multigrid for meshes that are a single structured block
// (UnstructuredMesh::structuredBlock), used as the preconditioner of the
// flexible conjugate gradient that solves GAMG entries.
//
// Levels: 2x2x2 aggregation of the block (a direction with one cell is not
// coarsened), with the Galerkin coarse operators of piecewise-constant
// prolongation. A 7-point operator stays 7-point under this coarsening, so
// every level is stored by direction (the coefficients to the +x, +y, +z
// neighbours and those of the neighbours' rows back) and built from the
// finer one by one gather kernel per level, every solve: no setup worth
// reusing. Smoothing is red-black Gauss-Seidel (red then black before the
// coarse correction, black then red after it, so the cycle is symmetric for
// symmetric matrices); the coarsest level (at most 64 cells) is solved
// with its inverse.
//
// Tuning: the solver entry's gpuSweeps (sweeps before and after the coarse
// correction). Environment, for experiments: GPUFV_GMG_PRE, GPUFV_GMG_POST
// (sweeps, default 3 and 3), GPUFV_GMG_SCALE (coarse correction factor,
// default 1.5), GPUFV_GMG_KCYCLE (coarse levels solved by the K-cycle,
// default 0: it saved few iterations and cost more than it saved),
// GPUFV_GMG_GRAPH (0: launch the V-cycle's kernels one by one instead of
// replaying it as a CUDA graph; same results), GPUFV_GMG_FP32 (default 1:
// the V-cycle in single precision inside the FP64 flexible CG, which
// changes the iteration path but not the FP64 convergence test; 0: FP64
// V-cycle), GPUFV_GMG_FUSED (1: the FP32 cycle's full sweeps as one kernel
// each, same results; default 0: two half-sweep kernels, faster while a
// level fits in L2, e.g. EB_3D_coarse: docs/phase8-plan.md).

#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "device/DeviceBuffer.hpp"
#include "linsolve/LduOps.hpp"

namespace gpufv
{
namespace linsolve
{

class StructuredMg
{
public:

    //- One level: its block size and its matrix by direction
    struct Level
    {
        label nx = 0;
        label ny = 0;
        label nz = 0;
        label n = 0;

        //- Diagonal: the system's on the finest level, Dbuf's on the others
        const scalar* D = nullptr;
        DeviceBuffer<scalar> Dbuf;

        //- [3n]: A[c][c + e_d] for d = x, y, z (0 without that neighbour)
        DeviceBuffer<scalar> u;

        //- [3n]: A[c + e_d][c]; empty for symmetric matrices (then u)
        DeviceBuffer<scalar> l;

        //- Solution and right-hand side (the coarse levels': the finest
        //  level's are those of apply)
        DeviceBuffer<scalar> x;
        DeviceBuffer<scalar> b;

        //- K-cycle work arrays [5n] (c1, c2, v1, v2, r2) and scalars
        DeviceBuffer<scalar> kWork;
        DeviceBuffer<scalar> kScalars;

        //- The FP32 cycle (GPUFV_GMG_FP32): the matrix rounded to float
        //  after each update, and the level's solution and right-hand side
        //  (the finest level's too)
        DeviceBuffer<float> D32;
        DeviceBuffer<float> u32;
        DeviceBuffer<float> l32;
        DeviceBuffer<float> x32;
        DeviceBuffer<float> b32;

        //- The fused sweeps' second solution buffer (they write the other
        //  one)
        DeviceBuffer<float> x32b;
    };

private:

    std::vector<Level> levels_;
    bool symmetric_ = true;

    //- Inverse of the coarsest level's matrix, dense, row-major (and its
    //  float copy for the FP32 cycle)
    DeviceBuffer<scalar> coarsestInverse_;
    DeviceBuffer<float> coarsestInverse32_;

    //- The V-cycle in FP32 (GPUFV_GMG_FP32, default 1): the levels'
    //  matrices are built in FP64 and rounded to float; apply rounds r to
    //  float and returns w in double. The flexible CG around it stays FP64,
    //  so the solve's tolerance applies to the FP64 residual.
    bool fp32_ = false;

    //- The FP32 cycle's full red-black sweeps as one kernel each
    //  (GPUFV_GMG_FUSED, default 0), from one solution buffer into the
    //  other; the same per-cell arithmetic as the two half-sweeps
    bool fused_ = false;

    //- Experiments: fused sweeps only on levels < fusedLevels_
    //  (GPUFV_GMG_FUSED_LEVELS, default all), z-chunk per block
    //  (GPUFV_GMG_FUSED_TZ, default 8)
    int fusedLevels_ = 99;
    int fusedTz_ = 8;

    //- The K-cycle's inner products
    Reductions reductions_;

    int nPre_ = 1;
    int nPost_ = 1;
    scalar scale_ = 1;

    //- The defaults of nPre_ and nPost_ (environment or 3)
    int defaultPre_ = 1;
    int defaultPost_ = 1;

    //- Coarse levels 1..nK solved by the K-cycle (two flexible CG
    //  iterations preconditioned by the level's cycle) instead of one cycle
    int nK_ = 0;

    //- The V-cycle as a CUDA graph (GPUFV_GMG_GRAPH, default 1; not with
    //  the K-cycle): captured on the first apply with a new key, then one
    //  graph launch per apply instead of ~14 kernel launches per level.
    //  The replay runs the same kernels with the same arguments.
    struct GraphKey
    {
        const scalar* r = nullptr;
        scalar* w = nullptr;
        const scalar* D = nullptr;
        const scalar* l = nullptr;
        bool symmetric = true;
        bool fp32 = false;
        int nPre = 0;
        int nPost = 0;
        scalar scale = 0;
        cudaStream_t stream = nullptr;

        bool operator==(const GraphKey& k) const
        {
            return r == k.r && w == k.w && D == k.D && l == k.l
                && symmetric == k.symmetric && fp32 == k.fp32 && nPre == k.nPre
                && nPost == k.nPost && scale == k.scale && stream == k.stream;
        }
    };

    bool useGraph_ = true;
    GraphKey graphKey_;
    cudaGraphExec_t graphExec_ = nullptr;

    void cycle(std::size_t level, scalar* x, const scalar* b, cudaStream_t);

    //- The FP32 V-cycle on the levels' float copies (no K-cycle), from x
    //  (the level's x32 or x32b); returns the buffer holding the result
    float* cycle32(std::size_t level, float* x, const float* b, cudaStream_t);

    //- One V-cycle as apply does it (FP64 or FP32), without the graph
    void applyDirect(const scalar* r, scalar* w, cudaStream_t);

    void kcycle(std::size_t level, scalar* x, const scalar* b, cudaStream_t);

public:

    //- The levels of a block of n[0] x n[1] x n[2] cells
    explicit StructuredMg(const label n[3]);

    ~StructuredMg();

    StructuredMg(const StructuredMg&) = delete;
    StructuredMg& operator=(const StructuredMg&) = delete;

    //- Build the levels' matrices from the system's
    void update(const LduSystem& A, cudaStream_t stream);

    //- w = M^-1 r: one V-cycle from w = 0
    void apply(const scalar* r, scalar* w, cudaStream_t stream);

    //- v = A x with the finest level's matrix (as of the last update)
    void Amul(const scalar* x, scalar* v, cudaStream_t stream) const;

    //- Gauss-Seidel sweeps before and after the coarse correction; a
    //  negative value restores the default
    void setSweeps(int nPre, int nPost)
    {
        nPre_ = nPre < 0 ? defaultPre_ : nPre;
        nPost_ = nPost < 0 ? defaultPost_ : nPost;
    }

    std::size_t nLevels() const
    {
        return levels_.size();
    }

    const Level& level(const std::size_t i) const
    {
        return levels_[i];
    }
};


//- A's off-diagonal coefficients by direction on a structured block of
//  n[0] x n[1] x n[2] cells (blockMesh numbering): u[d*N + c] = A[c][c + e_d]
//  and l[d*N + c] = A[c + e_d][c] for d = x, y, z, 0 without that neighbour.
//  l may be null (symmetric matrices: l = u).
void structuredCoefficients
(
    const LduSystem& A,
    const label n[3],
    scalar* u,
    scalar* l,
    cudaStream_t stream
);


//- The structured multigrids of an engine, by field
class StructuredMgCache
{
    std::map<std::string, std::unique_ptr<StructuredMg>> map_;

public:

    StructuredMg& get(const std::string& field, const label n[3]);
};

} // namespace linsolve
} // namespace gpufv
