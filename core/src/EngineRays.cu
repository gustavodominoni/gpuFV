// gpuFV's laser heat source by ray tracing (BeamRayTraceCall), a gpuFV
// addition, not part of beamWeldFoam. Rays sample the Gaussian beam, march
// cell by cell through the rectilinear lattice of the mesh, deposit the
// absorbed share of their power (Fresnel or constant absorptivity) in the
// first cell with alpha > cutoff and reflect specularly with the rest. The
// deposits are sorted by cell (a stable radix sort keeps each cell's
// deposits in ray order) and summed in that order: the source is the same
// on every run.

#include "EngineImpl.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>

#include "device/Cuda.hpp"

namespace gpufv
{
namespace detail
{

namespace
{

__device__ inline scalar rmx(const scalar a, const scalar b)
{
    return (a > b) ? a : b;
}

__device__ inline scalar rmn(const scalar a, const scalar b)
{
    return (a < b) ? a : b;
}

//- The lattice as the kernels read it
struct RayLattice
{
    label nx, ny, nz;
    const scalar* xe;
    const scalar* ye;
    const scalar* ze;
    const label* cells;
};

//- The index i with e[i] <= v < e[i + 1], or -1 outside [e[0], e[n])
__device__ inline label bracket(const scalar* e, const label n, const scalar v)
{
    if (!(v >= e[0] && v < e[n]))
    {
        return -1;
    }
    label lo = 0;
    label hi = n;
    while (hi - lo > 1)
    {
        const label mid = (lo + hi)/2;
        if (e[mid] <= v)
        {
            lo = mid;
        }
        else
        {
            hi = mid;
        }
    }
    return lo;
}

//- Fresnel absorptivity in the epsilon form of laser keyhole models,
//  c = cos(angle of incidence):
//  1 - (1/2)[(1 + (1 - e c)^2)/(1 + (1 + e c)^2)
//          + (e^2 - 2 e c + 2 c^2)/(e^2 + 2 e c + 2 c^2)]
__device__ inline scalar fresnelAbsorptivity(const scalar c, const scalar e)
{
    const scalar ec = e*c;
    const scalar t1 = (1 + (1 - ec)*(1 - ec))/(1 + (1 + ec)*(1 + ec));
    const scalar t2 = (e*e - 2*ec + 2*c*c)/(e*e + 2*ec + 2*c*c);
    return 1 - 0.5*(t1 + t2);
}

//- What a ray's trace reads: the lattice, the fields, the launch table, the
//  beam at the launch plane and the absorption
struct RayTrace
{
    RayLattice L;
    const scalar* tab;
    const scalar* a;
    const scalar* gx;
    const scalar* gy;
    const scalar* gz;
    scalar cutoff, Q, xc, zc, y0, w0, dw0;
    bool fresnel;
    scalar eps, absorb, minFrac;
    int nRec;
    label maxSteps;
    //- Metal B's share of the metal per cell (null: one metal), its Fresnel
    //  epsilon, and whether the epsilon of a hit is blended by that share
    const scalar* fB;
    scalar epsB;
    bool blend;
    //- The report band: a far-side direct exit within bandHalf of bandX is
    //  exit 5 (bandHalf 0: none)
    scalar bandX, bandHalf;
};

//- What a ray's trace gives: its deposit count, the power that left the
//  lattice or was lost, and (paths) its vertex count and how it ended (0
//  left the lattice, 1 maxReflections, minPower or the step limit). For the
//  report: where it left the lattice (0 it did not, 1 the launch side, 2 the
//  far side without a hit, 3 the far side after hits, 4 an x or z side, 5
//  as 2 and within the report band) and the part of its deposits in metal B
struct RayOut
{
    int nb = 0;
    scalar escaped = 0;
    scalar lost = 0;
    int nv = 0;
    int end = 1;
    int exit = 0;
    scalar absB = 0;
};

__device__ inline void putVertex
(
    scalar* v,
    int& nv,
    const scalar x,
    const scalar y,
    const scalar z,
    const scalar P
)
{
    v[4*nv] = x;
    v[4*nv + 1] = y;
    v[4*nv + 2] = z;
    v[4*nv + 3] = P;
    nv++;
}

//- Ray ray of the launch table, traced. Without Record its deposits (cell
//  and power) go to key and pw [nRec]. With Record (the same trace, for the
//  ray paths at write times) nothing is deposited; the vertices (x, y, z and
//  the power the ray carries on from there) go to v [4*(nRec + 2)]: the
//  launch point, each hit and, for a ray that leaves the lattice, its exit
//  point
template<bool Record>
__device__ inline RayOut traceRay
(
    const RayTrace& T,
    const label ray,
    label* key,
    scalar* pw,
    scalar* v
)
{
    const RayLattice& L = T.L;
    RayOut o;
    const scalar P0 = T.Q*T.tab[3*ray + 2];
    scalar P = P0;

    const scalar sx = T.tab[3*ray];
    const scalar sz = T.tab[3*ray + 1];
    scalar px = T.xc + sx*T.w0;
    scalar py = T.y0;
    scalar pz = T.zc + sz*T.w0;
    scalar dx = sx*T.dw0;
    scalar dy = 1;
    scalar dz = sz*T.dw0;
    {
        const scalar l = sqrt(dx*dx + dy*dy + dz*dz);
        dx /= l;
        dy /= l;
        dz /= l;
    }
    if constexpr (Record)
    {
        putVertex(v, o.nv, px, py, pz, P0);
    }

    label i = bracket(L.xe, L.nx, px);
    label j = 0;
    label k = bracket(L.ze, L.nz, pz);
    // The cell before (the gas side of the last face crossed), the axis of
    // that face and the direction it was crossed in
    label pi = -1, pj = -1, pk = -1;
    int axis = 1;
    int dirn = 1;
    bool done = false;

    if (!(P0 > 0))
    {
        done = true;
    }
    else if (i < 0 || k < 0)
    {
        o.escaped = P;
        o.end = 0;
        o.exit = 4;
        done = true;
    }

    for (label step = 0; !done && step < T.maxSteps; step++)
    {
        const label c = L.cells[i + L.nx*(j + L.ny*k)];
        if (T.a[c] > T.cutoff)
        {
            // The interface normal out of the metal, -grad(alpha); the entry
            // face's if it does not face the ray
            scalar nx = -T.gx[c];
            scalar ny = -T.gy[c];
            scalar nz = -T.gz[c];
            const scalar mg = sqrt(nx*nx + ny*ny + nz*nz);
            scalar cosi = 0;
            if (mg > 0)
            {
                nx /= mg;
                ny /= mg;
                nz /= mg;
                cosi = -(dx*nx + dy*ny + dz*nz);
            }
            if (!(cosi > 1e-6))
            {
                nx = (axis == 0) ? scalar(-dirn) : 0;
                ny = (axis == 1) ? scalar(-dirn) : 0;
                nz = (axis == 2) ? scalar(-dirn) : 0;
                cosi = -(dx*nx + dy*ny + dz*nz);
            }
            cosi = rmn(cosi, 1.0);

            const scalar A =
                T.fresnel
              ? fresnelAbsorptivity
                (
                    cosi,
                    T.blend ? T.eps + T.fB[c]*(T.epsB - T.eps) : T.eps
                )
              : T.absorb;
            const scalar dep = A*P;
            if (T.fB)
            {
                o.absB += dep*T.fB[c];
            }
            if constexpr (!Record)
            {
                key[o.nb] = c;
                pw[o.nb] = dep;
            }
            o.nb++;
            P -= dep;
            if constexpr (Record)
            {
                putVertex(v, o.nv, px, py, pz, P);
            }

            // Specular reflection d - 2(d.n)n = d + 2 cosi n, made to leave
            // through the entry face (to the cell before)
            dx += 2*cosi*nx;
            dy += 2*cosi*ny;
            dz += 2*cosi*nz;
            if (axis == 0 && !(dx*dirn < 0))
            {
                dx = -dirn*rmx(fabs(dx), 1e-3);
            }
            else if (axis == 1 && !(dy*dirn < 0))
            {
                dy = -dirn*rmx(fabs(dy), 1e-3);
            }
            else if (axis == 2 && !(dz*dirn < 0))
            {
                dz = -dirn*rmx(fabs(dz), 1e-3);
            }
            const scalar l = sqrt(dx*dx + dy*dy + dz*dz);
            dx /= l;
            dy /= l;
            dz /= l;

            if (o.nb >= T.nRec || P < T.minFrac*P0)
            {
                o.lost = P;
                done = true;
                break;
            }
            if (pi < 0)
            {
                // Metal in the first cell: reflected off the lattice
                o.escaped = P;
                o.end = 0;
                o.exit = 1;
                done = true;
                break;
            }
            i = pi;
            j = pj;
            k = pk;
            pi = -1;
            continue;
        }

        // To the next face
        const scalar inf = 1e300;
        const scalar tx =
            dx > 0 ? (L.xe[i + 1] - px)/dx
          : (dx < 0 ? (L.xe[i] - px)/dx : inf);
        const scalar ty =
            dy > 0 ? (L.ye[j + 1] - py)/dy
          : (dy < 0 ? (L.ye[j] - py)/dy : inf);
        const scalar tz =
            dz > 0 ? (L.ze[k + 1] - pz)/dz
          : (dz < 0 ? (L.ze[k] - pz)/dz : inf);
        int ax = 0;
        scalar t = tx;
        if (ty < t)
        {
            ax = 1;
            t = ty;
        }
        if (tz < t)
        {
            ax = 2;
            t = tz;
        }
        t = rmx(t, 0.0);
        px += t*dx;
        py += t*dy;
        pz += t*dz;
        pi = i;
        pj = j;
        pk = k;
        axis = ax;
        // Step, and put the crossed coordinate exactly on the face
        if (ax == 0)
        {
            dirn = dx > 0 ? 1 : -1;
            i += dirn;
            px = L.xe[dirn > 0 ? i : i + 1];
        }
        else if (ax == 1)
        {
            dirn = dy > 0 ? 1 : -1;
            j += dirn;
            py = L.ye[dirn > 0 ? j : j + 1];
        }
        else
        {
            dirn = dz > 0 ? 1 : -1;
            k += dirn;
            pz = L.ze[dirn > 0 ? k : k + 1];
        }
        if
        (
            i < 0 || i >= L.nx || j < 0 || j >= L.ny
         || k < 0 || k >= L.nz
        )
        {
            o.escaped = P;
            o.end = 0;
            o.exit = j < 0 ? 1 : (j >= L.ny ? (o.nb == 0 ? 2 : 3) : 4);
            if (o.exit == 2 && T.bandHalf > 0 && fabs(px - T.bandX) <= T.bandHalf)
            {
                o.exit = 5;
            }
            done = true;
            if constexpr (Record)
            {
                putVertex(v, o.nv, px, py, pz, P);
            }
        }
    }
    if (!done)
    {
        o.lost = P;
        if constexpr (Record)
        {
            putVertex(v, o.nv, px, py, pz, P);
        }
    }
    return o;
}

} // End anonymous namespace


void EngineImpl::setRayGrid(const RayGridView& g)
{
    const DeviceBucketScope bucketScope(DeviceBucket::rays);
    requireMesh("setRayGrid");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));

    const label nCells = mesh_->ptrs().nCells;
    const label n = g.nx*g.ny*g.nz;
    if
    (
        g.nx < 1 || g.ny < 1 || g.nz < 1 || n != nCells
     || !g.xEdges || !g.yEdges || !g.zEdges || !g.cells
    )
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "setRayGrid: the lattice must have nx*ny*nz = nCells positions"
        );
    }
    std::vector<char> seen(nCells, 0);
    for (label q = 0; q < n; q++)
    {
        const label c = g.cells[q];
        if (c < 0 || c >= nCells || seen[c])
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "setRayGrid: every cell must be at exactly one lattice position"
            );
        }
        seen[c] = 1;
    }

    rayNx_ = g.nx;
    rayNy_ = g.ny;
    rayNz_ = g.nz;
    rayY0_ = g.yEdges[0];
    rayXe_.upload(g.xEdges, g.nx + 1);
    rayYe_.upload(g.yEdges, g.ny + 1);
    rayZe_.upload(g.zEdges, g.nz + 1);
    rayCells_.upload(g.cells, n);
}


BeamRayTraceResult EngineImpl::beamRayTrace(const BeamRayTraceCall& call)
{
    const DeviceBucketScope bucketScope(DeviceBucket::rays);
    requireMesh("beamRayTrace");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const char* what = "beamRayTrace";

    if (rayCells_.empty())
    {
        throw Error
        (
            ErrorCode::invalidState,
            "beamRayTrace: set the lattice first (setRayGrid)"
        );
    }
    const Field& alpha = namedField(call.alpha, what);
    const Field& gradAlpha = namedField(call.gradAlpha, what);
    if
    (
        alpha.kind != FieldKind::volScalar
     || gradAlpha.kind != FieldKind::volVector
    )
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "beamRayTrace: alpha must be a vol scalar, gradAlpha a vol vector"
        );
    }
    if
    (
        !(call.spacing > 0) || !(call.extent > 0) || call.maxReflections < 0
     || !(call.minPower >= 0) || !(call.a > 0) || !(call.YR > 0)
    )
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "beamRayTrace: spacing, extent, a and YR must be > 0,"
            " maxReflections and minPower >= 0"
        );
    }

    // Metal B's share of the metal: for the report, and for the blended
    // epsilon if fresnelEpsilonB differs
    const Field* fracB =
        call.metalBFraction ? &namedField(call.metalBFraction, what) : nullptr;
    if (fracB && fracB->kind != FieldKind::volScalar)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "beamRayTrace: metalBFraction must be a vol scalar"
        );
    }
    const bool blend =
        fracB && call.fresnel && call.fresnelEpsilonB >= 0
     && call.fresnelEpsilonB != call.fresnelEpsilon;

    const int r = resultField(call.result, FieldKind::volScalar, {&alpha, &gradAlpha});
    Field& R = field(r);
    // (after resultField: it may move the fields' storage)
    const scalar* fB = nullptr;
    if (fracB && (blend || call.diagnostics))
    {
        fB = namedField(call.metalBFraction, what).internal.data();
    }
    const MeshPtrs m = mesh_->ptrs();
    const label n = m.nCells;
    scalar* s = R.internal.data();

    // The launch table: s = (s_x, s_z) on a square grid of the given spacing
    // within extent of the axis, shares exp(-2 s^2) normalised to 1
    if (call.spacing != rayTableSpacing_ || call.extent != rayTableExtent_)
    {
        std::vector<scalar> t;
        const label h = label(std::floor(call.extent/call.spacing));
        double sum = 0;
        for (label iz = -h; iz <= h; iz++)
        {
            for (label ix = -h; ix <= h; ix++)
            {
                const scalar sx = ix*call.spacing;
                const scalar sz = iz*call.spacing;
                const scalar s2 = sx*sx + sz*sz;
                if (s2 > call.extent*call.extent)
                {
                    continue;
                }
                const scalar w = std::exp(-2*s2);
                t.push_back(sx);
                t.push_back(sz);
                t.push_back(w);
                sum += w;
            }
        }
        for (std::size_t q = 2; q < t.size(); q += 3)
        {
            t[q] /= sum;
        }
        nRays_ = label(t.size()/3);
        rayTable_.upload(t.data(), t.size());
        rayTableSpacing_ = call.spacing;
        rayTableExtent_ = call.extent;
        rayTableHost_ = t;
        rayPathEvery_ = -1;
    }

    const label nR = nRays_;
    const int nRec = call.maxReflections + 1;
    const label N = nR*nRec;
    rayKeys_.resize(N);
    rayKeysSorted_.resize(N);
    rayPower_.resize(N);
    rayPowerSorted_.resize(N);
    rayEscaped_.resize(nR);
    rayLost_.resize(nR);
    raySums_.resize(9);
    const bool diag = call.diagnostics;
    if (diag)
    {
        rayExit_.resize(nR);
        rayAbsB_.resize(nR);
    }

    // The beam at the launch plane y0: radius and its slope (the caustic
    // w(y) = a*sqrt(1 + q^2), q = (y - focY)/YR)
    const scalar q0 = (rayY0_ - call.focY)/call.YR;
    const scalar w0 = call.a*std::sqrt(1 + q0*q0);
    const scalar dw0 = call.a*q0/(call.YR*std::sqrt(1 + q0*q0));

    const RayLattice L
    {
        rayNx_, rayNy_, rayNz_,
        rayXe_.data(), rayYe_.data(), rayZe_.data(), rayCells_.data()
    };
    const RayTrace T
    {
        L,
        rayTable_.data(),
        alpha.internal.data(),
        gradAlpha.internal.data(),
        gradAlpha.internal.data() + n,
        gradAlpha.internal.data() + 2*n,
        call.cutoff, call.Q, call.xc, call.zc, rayY0_, w0, dw0,
        call.fresnel,
        call.fresnelEpsilon, call.absorptivity, call.minPower,
        nRec,
        4*(L.nx + L.ny + L.nz)*(nRec + 1),
        fB, call.fresnelEpsilonB, blend,
        call.reportBandX, call.reportBandHalfWidth
    };
    label* key = rayKeys_.data();
    scalar* pw = rayPower_.data();
    scalar* esc = rayEscaped_.data();
    scalar* lst = rayLost_.data();
    int* ext = diag ? rayExit_.data() : nullptr;
    scalar* abB = diag ? rayAbsB_.data() : nullptr;
    const label sentinel = n;

    parallelFor
    (
        nR,
        [=] __device__ (const label ray)
        {
            const label base = ray*nRec;
            const RayOut o =
                traceRay<false>(T, ray, key + base, pw + base, nullptr);
            for (int q = o.nb; q < nRec; q++)
            {
                key[base + q] = sentinel;
                pw[base + q] = 0;
            }
            esc[ray] = o.escaped;
            lst[ray] = o.lost;
            if (diag)
            {
                ext[ray] = o.exit;
                abB[ray] = o.absB;
            }
        },
        stream_
    );

    // Each cell's deposits in ray order (stable), summed in that order
    int endBit = 1;
    while ((label(1) << endBit) <= n && endBit < 31)
    {
        endBit++;
    }
    std::size_t sortBytes = 0;
    std::size_t sumBytes = 0;
    GPUFV_CUDA_CHECK
    (
        cub::DeviceRadixSort::SortPairs
        (
            nullptr, sortBytes, rayKeys_.data(), rayKeysSorted_.data(),
            rayPower_.data(), rayPowerSorted_.data(), N, 0, endBit, stream_
        )
    );
    GPUFV_CUDA_CHECK
    (
        cub::DeviceReduce::Sum
        (
            nullptr, sumBytes, rayPowerSorted_.data(), raySums_.data(), N,
            stream_
        )
    );
    const std::size_t need = std::max(sortBytes, sumBytes);
    if (rayCubTemp_.size() < need)
    {
        rayCubTemp_.resize(need);
    }
    std::size_t tempBytes = rayCubTemp_.size();
    GPUFV_CUDA_CHECK
    (
        cub::DeviceRadixSort::SortPairs
        (
            rayCubTemp_.data(), tempBytes, rayKeys_.data(),
            rayKeysSorted_.data(), rayPower_.data(), rayPowerSorted_.data(),
            N, 0, endBit, stream_
        )
    );

    parallelFor(n, [=] __device__ (const label c) { s[c] = 0; }, stream_);

    const label* ks = rayKeysSorted_.data();
    const scalar* ps = rayPowerSorted_.data();
    const scalar* V = m.V;
    parallelFor
    (
        N,
        [=] __device__ (const label q)
        {
            const label c = ks[q];
            if (c >= sentinel || (q > 0 && ks[q - 1] == c))
            {
                return;
            }
            scalar sum = 0;
            for (label e = q; e < N && ks[e] == c; e++)
            {
                sum += ps[e];
            }
            s[c] = sum/V[c];
        },
        stream_
    );

    // BeamProfile: the beam intensity at every cell centre
    if (call.profile)
    {
        Field& P =
            field(resultField(call.profile, FieldKind::volScalar, {&alpha, &gradAlpha}));
        scalar* p = P.internal.data();
        const scalar ha = call.a;
        const scalar YR = call.YR;
        const scalar focY = call.focY;
        const scalar Q = call.Q;
        const scalar xc = call.xc;
        const scalar zc = call.zc;
        const scalar pi = 3.14159265358979323846;
        const scalar* Cx = m.Cx;
        const scalar* Cy = m.Cy;
        const scalar* Cz = m.Cz;
        parallelFor
        (
            n,
            [=] __device__ (const label c)
            {
                const scalar q = (Cy[c] - focY)/YR;
                const scalar w = ha*sqrt(1 + q*q);
                const scalar u = (Cx[c] - xc)/w;
                const scalar v = (Cz[c] - zc)/w;
                p[c] = (2*Q/(w*w*pi))*exp(-2*(u*u + v*v));
            },
            stream_
        );
    }

    BeamRayTraceResult res;
    res.nRays = nR;
    if (call.diagnostics)
    {
        tempBytes = rayCubTemp_.size();
        GPUFV_CUDA_CHECK
        (
            cub::DeviceReduce::Sum
            (
                rayCubTemp_.data(), tempBytes, rayPowerSorted_.data(),
                raySums_.data(), N, stream_
            )
        );
        tempBytes = rayCubTemp_.size();
        GPUFV_CUDA_CHECK
        (
            cub::DeviceReduce::Sum
            (
                rayCubTemp_.data(), tempBytes, rayEscaped_.data(),
                raySums_.data() + 1, nR, stream_
            )
        );
        tempBytes = rayCubTemp_.size();
        GPUFV_CUDA_CHECK
        (
            cub::DeviceReduce::Sum
            (
                rayCubTemp_.data(), tempBytes, rayLost_.data(),
                raySums_.data() + 2, nR, stream_
            )
        );
        // The escaped power by exit (1..5, in rayLost_'s place: its sum is
        // taken), and the power absorbed in metal B
        scalar* scr = rayLost_.data();
        for (int kind = 1; kind <= 5; kind++)
        {
            const int slot = kind == 5 ? 8 : 2 + kind;
            parallelFor
            (
                nR,
                [=] __device__ (const label ray)
                {
                    scr[ray] = ext[ray] == kind ? esc[ray] : scalar(0);
                },
                stream_
            );
            tempBytes = rayCubTemp_.size();
            GPUFV_CUDA_CHECK
            (
                cub::DeviceReduce::Sum
                (
                    rayCubTemp_.data(), tempBytes, rayLost_.data(),
                    raySums_.data() + slot, nR, stream_
                )
            );
        }
        tempBytes = rayCubTemp_.size();
        GPUFV_CUDA_CHECK
        (
            cub::DeviceReduce::Sum
            (
                rayCubTemp_.data(), tempBytes, rayAbsB_.data(),
                raySums_.data() + 7, nR, stream_
            )
        );
        scalar h[9];
        GPUFV_CUDA_CHECK
        (
            cudaMemcpyAsync
            (
                h, raySums_.data(), 9*sizeof(scalar), cudaMemcpyDeviceToHost,
                stream_
            )
        );
        GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream_));
        res.absorbed = h[0];
        res.escaped = h[1];
        res.lost = h[2];
        res.escapedLaunchSide = h[3];
        res.escapedFarDirect = h[4] + h[8];
        res.escapedFarDirectBand = call.reportBandHalfWidth > 0 ? h[8] : scalar(-1);
        res.escapedFarReflected = h[5];
        res.escapedSides = h[6];
        res.absorbedB = fB ? h[7] : scalar(-1);
    }

    // Ray paths: the rays at launch-grid positions (ix, iz) that are both
    // multiples of pathEvery, traced again with their vertices recorded
    if (call.pathEvery > 0)
    {
        if (call.pathEvery != rayPathEvery_)
        {
            std::vector<label> sel;
            for (label q = 0; q < nR; q++)
            {
                const long ix = std::lround(rayTableHost_[3*q]/rayTableSpacing_);
                const long iz =
                    std::lround(rayTableHost_[3*q + 1]/rayTableSpacing_);
                if (ix % call.pathEvery == 0 && iz % call.pathEvery == 0)
                {
                    sel.push_back(q);
                }
            }
            rayPathRays_.upload(sel.data(), sel.size());
            rayPathEvery_ = call.pathEvery;
        }
        const label nP = label(rayPathRays_.size());
        const int nV = nRec + 2;
        rayPathV_.resize(std::size_t(nP)*4*nV);
        rayPathN_.resize(nP);
        rayPathEnd_.resize(nP);
        res.pathStart.push_back(0);
        if (nP > 0)
        {
            const label* sel = rayPathRays_.data();
            scalar* pv = rayPathV_.data();
            int* pn = rayPathN_.data();
            int* pe = rayPathEnd_.data();
            parallelFor
            (
                nP,
                [=] __device__ (const label p)
                {
                    const RayOut o = traceRay<true>
                    (
                        T, sel[p], nullptr, nullptr, pv + std::size_t(p)*4*nV
                    );
                    pn[p] = o.nv;
                    pe[p] = o.end;
                },
                stream_
            );
            std::vector<scalar> hv(rayPathV_.size());
            std::vector<int> hn(nP), he(nP);
            GPUFV_CUDA_CHECK
            (
                cudaMemcpyAsync
                (
                    hv.data(), pv, hv.size()*sizeof(scalar),
                    cudaMemcpyDeviceToHost, stream_
                )
            );
            GPUFV_CUDA_CHECK
            (
                cudaMemcpyAsync
                (
                    hn.data(), pn, nP*sizeof(int), cudaMemcpyDeviceToHost,
                    stream_
                )
            );
            GPUFV_CUDA_CHECK
            (
                cudaMemcpyAsync
                (
                    he.data(), pe, nP*sizeof(int), cudaMemcpyDeviceToHost,
                    stream_
                )
            );
            GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream_));
            for (label p = 0; p < nP; p++)
            {
                if (hn[p] < 2)
                {
                    continue;
                }
                const auto from = hv.begin() + std::size_t(p)*4*nV;
                res.pathPoints.insert(res.pathPoints.end(), from, from + 4*hn[p]);
                res.pathStart.push_back(res.pathStart.back() + hn[p]);
                res.pathEnd.push_back(he[p]);
            }
        }
    }
    return res;
}

} // namespace detail
} // namespace gpufv
