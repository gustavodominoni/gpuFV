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
// Tuning (environment, for experiments): GPUFV_GMG_PRE, GPUFV_GMG_POST
// (sweeps, default 3 and 3), GPUFV_GMG_SCALE (coarse correction factor,
// default 1.5), GPUFV_GMG_KCYCLE (coarse levels solved by the K-cycle,
// default 0: it saved few iterations and cost more than it saved).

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
    };

private:

    std::vector<Level> levels_;
    bool symmetric_ = true;

    //- Inverse of the coarsest level's matrix, dense, row-major
    DeviceBuffer<scalar> coarsestInverse_;

    //- The K-cycle's inner products
    Reductions reductions_;

    int nPre_ = 1;
    int nPost_ = 1;
    scalar scale_ = 1;

    //- Coarse levels 1..nK solved by the K-cycle (two flexible CG
    //  iterations preconditioned by the level's cycle) instead of one cycle
    int nK_ = 0;

    void cycle(std::size_t level, scalar* x, const scalar* b, cudaStream_t);

    void kcycle(std::size_t level, scalar* x, const scalar* b, cudaStream_t);

public:

    //- The levels of a block of n[0] x n[1] x n[2] cells
    explicit StructuredMg(const label n[3]);

    //- Build the levels' matrices from the system's
    void update(const LduSystem& A, cudaStream_t stream);

    //- w = M^-1 r: one V-cycle from w = 0
    void apply(const scalar* r, scalar* w, cudaStream_t stream);

    //- v = A x with the finest level's matrix (as of the last update)
    void Amul(const scalar* x, scalar* v, cudaStream_t stream) const;

    std::size_t nLevels() const
    {
        return levels_.size();
    }

    const Level& level(const std::size_t i) const
    {
        return levels_[i];
    }
};


//- The structured multigrids of an engine, by field
class StructuredMgCache
{
    std::map<std::string, std::unique_ptr<StructuredMg>> map_;

public:

    StructuredMg& get(const std::string& field, const label n[3]);
};

} // namespace linsolve
} // namespace gpufv
