// Engine field algebra and flux helpers: OpenFOAM's GeometricField algebra
// (internal and boundary values), field assignment with OpenFOAM's
// assignable patches, adjustPhi, and fluidSolver's Courant number and
// continuity errors.
//
// The algebra is evaluated in double precision without regard to
// OpenFOAM's fused multiply-add forms: these operations are not part of
// the bitwise operator oracle.

#include "EngineImpl.hpp"

#include <cmath>
#include <limits>
#include <string>

#include <cub/cub.cuh>

#include "mesh/CellFaces.cuh"

namespace gpufv
{
namespace detail
{

namespace
{

// OpenFOAM's small and vSmall
constexpr scalar small_ = 1e-15;
constexpr scalar vSmall_ = 1e-300;


//- r = op(a, b, c) over n values of each of nc components; scalar
//  operands (aScalar, bScalar) have one component
enum class Elementwise
{
    negate, scale, reciprocal, add, subtract, multiply, subtractMultiply
};


void elementwise
(
    const Elementwise op,
    const label n,
    const int nc,
    const scalar* a,
    const scalar* b,
    const scalar* c,
    const scalar s,
    scalar* r,
    cudaStream_t stream
)
{
    if (n == 0)
    {
        return;
    }
    switch (op)
    {
        case Elementwise::negate:
            parallelFor(n*nc, [=] __device__ (const label t) { r[t] = -a[t]; }, stream);
            break;

        case Elementwise::scale:
            parallelFor(n*nc, [=] __device__ (const label t) { r[t] = s*a[t]; }, stream);
            break;

        case Elementwise::reciprocal:
            parallelFor(n*nc, [=] __device__ (const label t) { r[t] = 1.0/a[t]; }, stream);
            break;

        case Elementwise::add:
            parallelFor(n*nc, [=] __device__ (const label t) { r[t] = a[t] + b[t]; }, stream);
            break;

        case Elementwise::subtract:
            parallelFor(n*nc, [=] __device__ (const label t) { r[t] = a[t] - b[t]; }, stream);
            break;

        case Elementwise::multiply:
            // a scalar, b with nc components
            parallelFor
            (
                n*nc,
                [=] __device__ (const label t)
                {
                    r[t] = __dmul_rn(a[t % n], b[t]);
                },
                stream
            );
            break;

        case Elementwise::subtractMultiply:
            // a - b*c, b scalar: the product is a separate temporary in
            // OpenFOAM, so it is rounded before the subtraction
            parallelFor
            (
                n*nc,
                [=] __device__ (const label t)
                {
                    r[t] = a[t] - __dmul_rn(b[t % n], c[t]);
                },
                stream
            );
            break;
    }
}


//- r = dev2(T(a)) for n tensors (component-major, xx xy xz yx yy yz zx zy
//  zz): T swaps (i, j); dev2(t) = t - 2/3 tr(t) I. With compat, the first
//  tensor of each pair (2k, 2k+1) keeps yx = a.yx (FieldOp::
//  dev2TransposeCompat)
void dev2Transpose
(
    const label n,
    const scalar* a,
    scalar* r,
    const bool compat,
    cudaStream_t stream
)
{
    if (n == 0)
    {
        return;
    }
    parallelFor
    (
        n,
        [=] __device__ (const label i)
        {
            scalar t[9];
            for (int row = 0; row < 3; row++)
            {
                for (int col = 0; col < 3; col++)
                {
                    t[3*row + col] = a[std::size_t(3*col + row)*n + i];
                }
            }
            if (compat && (i & 1) == 0 && i + 1 < n)
            {
                t[3] = a[std::size_t(3)*n + i];
            }
            const scalar tr = t[0] + t[4] + t[8];
            const scalar d = (2.0/3.0)*tr;
            t[0] -= d;
            t[4] -= d;
            t[8] -= d;
            for (int k = 0; k < 9; k++)
            {
                r[std::size_t(k)*n + i] = t[k];
            }
        },
        stream
    );
}

} // namespace


// * * * * * * * * * * * * * * * * Field algebra * * * * * * * * * * * * * //

int EngineImpl::fieldOp(const FieldOpCall& call)
{
    requireMesh("fieldOp");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const char* what = "fieldOp";

    const Field& a = namedField(call.a, what);
    const Field* b = call.b ? &namedField(call.b, what) : nullptr;
    const Field* c = call.c ? &namedField(call.c, what) : nullptr;

    auto need = [&](const Field* f, const char* name)
    {
        if (!f)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                std::string("fieldOp: operand ") + name + " missing"
            );
        }
        return f;
    };
    auto sameLocation = [&](const Field& x, const Field& y)
    {
        if (x.isVol() != y.isVol())
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "fieldOp: " + x.name + " and " + y.name
              + " are not of the same location (vol/surface)"
            );
        }
    };
    auto sameType = [&](const Field& x, const Field& y)
    {
        if (x.kind != y.kind)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "fieldOp: " + x.name + " and " + y.name
              + " are not of the same type"
            );
        }
    };
    auto scalarOperand = [&](const Field& x)
    {
        if (x.nCmpt != 1)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "fieldOp: " + x.name + " is not a scalar field"
            );
        }
    };

    Elementwise ew = Elementwise::negate;
    FieldKind kind = a.kind;

    switch (call.op)
    {
        case FieldOp::negate:
            ew = Elementwise::negate;
            break;

        case FieldOp::scale:
            ew = Elementwise::scale;
            break;

        case FieldOp::reciprocal:
            scalarOperand(a);
            ew = Elementwise::reciprocal;
            break;

        case FieldOp::add:
        case FieldOp::subtract:
            need(b, "b");
            sameType(a, *b);
            ew = call.op == FieldOp::add ? Elementwise::add : Elementwise::subtract;
            break;

        case FieldOp::multiply:
            need(b, "b");
            scalarOperand(a);
            sameLocation(a, *b);
            kind = b->kind;
            ew = Elementwise::multiply;
            break;

        case FieldOp::subtractMultiply:
            need(b, "b");
            need(c, "c");
            scalarOperand(*b);
            sameLocation(a, *b);
            sameType(a, *c);
            ew = Elementwise::subtractMultiply;
            break;

        case FieldOp::dev2Transpose:
        case FieldOp::dev2TransposeCompat:
        {
            if (a.kind != FieldKind::volTensor)
            {
                throw Error
                (
                    ErrorCode::invalidArgument,
                    "fieldOp dev2Transpose: " + a.name + " is not a vol tensor"
                );
            }
            const int r = resultField(call.result, a.kind, {&a});
            Field& R = field(r);
            dev2Transpose
            (
                a.nInternal, a.internal.data(), R.internal.data(),
                call.op == FieldOp::dev2TransposeCompat, stream_
            );
            dev2Transpose
            (
                a.nBoundary, a.boundary.data(), R.boundary.data(), false,
                stream_
            );
            return r;
        }

        case FieldOp::dotInterpolate:
        {
            if (a.kind != FieldKind::volVector && a.kind != FieldKind::volTensor)
            {
                throw Error
                (
                    ErrorCode::invalidArgument,
                    "fieldOp dotInterpolate: " + a.name
                  + " is not a vol vector or tensor"
                );
            }
            const int r = resultField
            (
                call.result,
                a.kind == FieldKind::volVector
              ? FieldKind::surfaceScalar
              : FieldKind::surfaceVector,
                {&a}
            );
            const MeshPtrs m = mesh_->ptrs();
            fv::dotInterpolateLinear
            (
                m, m.Sfx, m.Sfy, m.Sfz, volIn(a, false), surfOut(field(r)),
                stream_
            );
            return r;
        }
    }

    const int r = resultField(call.result, kind, {&a, b, c});
    Field& R = field(r);
    const int nc = R.nCmpt;

    const scalar* bi = b ? b->internal.data() : nullptr;
    const scalar* bb = b ? b->boundary.data() : nullptr;
    const scalar* ci = c ? c->internal.data() : nullptr;
    const scalar* cb = c ? c->boundary.data() : nullptr;

    elementwise
    (
        ew, R.nInternal, nc, a.internal.data(), bi, ci, call.s,
        R.internal.data(), stream_
    );
    elementwise
    (
        ew, R.nBoundary, nc, a.boundary.data(), bb, cb, call.s,
        R.boundary.data(), stream_
    );
    return r;
}


void EngineImpl::assignValues
(
    const int target,
    const int source,
    const bool internal,
    const std::int8_t* patchMask
)
{
    Field& t = field(target);
    const Field& s = field(source);
    if (t.kind != s.kind)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "assignValues: " + t.name + " and " + s.name
          + " are not of the same type"
        );
    }
    if (&t == &s)
    {
        return;
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));

    if (internal)
    {
        GPUFV_CUDA_CHECK
        (
            cudaMemcpyAsync
            (
                t.internal.data(), s.internal.data(),
                t.internal.size()*sizeof(scalar), cudaMemcpyDeviceToDevice,
                stream_
            )
        );
    }

    const auto& patches = mesh_->patches();
    for (std::size_t p = 0; p < patches.size(); p++)
    {
        if (patchMask && !patchMask[p])
        {
            continue;
        }
        const PatchInfo& pi = patches[p];
        if (pi.size == 0)
        {
            continue;
        }
        for (int k = 0; k < t.nCmpt; k++)
        {
            const std::size_t off =
                std::size_t(k)*t.nBoundary + pi.boundaryStart;
            GPUFV_CUDA_CHECK
            (
                cudaMemcpyAsync
                (
                    t.boundary.data() + off, s.boundary.data() + off,
                    pi.size*sizeof(scalar), cudaMemcpyDeviceToDevice, stream_
                )
            );
        }
    }
}


// * * * * * * * * * * * * * * * * Flux helpers  * * * * * * * * * * * * * //

AdjustPhiResult EngineImpl::adjustPhi(const int phiId, const std::int8_t* fixed)
{
    Field& phi = field(phiId);
    if (phi.kind != FieldKind::surfaceScalar)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "adjustPhi: " + phi.name + " is not a surface scalar field"
        );
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));

    const auto& patches = mesh_->patches();
    const int nP = int(patches.size());
    patchFlags_.upload(fixed, nP);
    const std::int8_t* fx = patchFlags_.data();

    const MeshPtrs m = mesh_->ptrs();
    const label nB = m.nBoundaryFaces;
    const label nI = m.nInternalFaces;
    const scalar* pb = phi.boundary.data();
    scalar* pbw = phi.boundary.data();
    const scalar* pin = phi.internal.data();

    fv::ScratchPool::Handle h = scratch_.acquire(std::size_t(3)*nB + nI);
    scalar* in = h.data();
    scalar* fixedOut = in + nB;
    scalar* adjOut = fixedOut + nB;
    scalar* magPhi = adjOut + nB;

    parallelFor
    (
        nB,
        [=] __device__ (const label b)
        {
            scalar i = 0, f = 0, a = 0;
            if (!m.boundaryFaceEmpty[b])
            {
                const scalar v = pb[b];
                if (v < 0.0)
                {
                    i = -v;
                }
                else if (fx[m.boundaryFacePatch[b]])
                {
                    f = v;
                }
                else
                {
                    a = v;
                }
            }
            in[b] = i;
            fixedOut[b] = f;
            adjOut[b] = a;
        },
        stream_
    );
    parallelFor
    (
        nI,
        [=] __device__ (const label f)
        {
            magPhi[f] = ::fabs(pin[f]);
        },
        stream_
    );

    AdjustPhiResult r;
    r.massIn = reductions_.sum(in, nB, stream_);
    r.fixedMassOut = reductions_.sum(fixedOut, nB, stream_);
    r.adjustableMassOut = reductions_.sum(adjOut, nB, stream_);
    r.totalFlux = vSmall_ + reductions_.sum(magPhi, nI, stream_);

    const scalar magAdjustableMassOut = std::abs(r.adjustableMassOut);
    if
    (
        magAdjustableMassOut > vSmall_
     && magAdjustableMassOut/r.totalFlux > small_
    )
    {
        r.massCorr = (r.massIn - r.fixedMassOut)/r.adjustableMassOut;
    }
    else if (std::abs(r.fixedMassOut - r.massIn)/r.totalFlux > 1e-8)
    {
        throw Error
        (
            ErrorCode::invalidState,
            "adjustPhi: continuity error cannot be removed by adjusting the"
            " outflow (total flux " + std::to_string(r.totalFlux)
          + ", specified inflow " + std::to_string(r.massIn)
          + ", specified outflow " + std::to_string(r.fixedMassOut)
          + ", adjustable outflow " + std::to_string(r.adjustableMassOut) + ")"
        );
    }

    if (r.massCorr != 1)
    {
        const scalar corr = r.massCorr;
        parallelFor
        (
            nB,
            [=] __device__ (const label b)
            {
                if
                (
                    !m.boundaryFaceEmpty[b]
                 && !fx[m.boundaryFacePatch[b]]
                 && pbw[b] > 0.0
                )
                {
                    pbw[b] *= corr;
                }
            },
            stream_
        );
    }

    r.zeroFlux =
        std::abs(r.massIn)/r.totalFlux < small_
     && std::abs(r.fixedMassOut)/r.totalFlux < small_
     && std::abs(r.adjustableMassOut)/r.totalFlux < small_;
    return r;
}


CourantNumber EngineImpl::courantNumber(const int phiId, const scalar deltaT)
{
    const Field& phi = field(phiId);
    if (phi.kind != FieldKind::surfaceScalar)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "courantNumber: " + phi.name + " is not a surface scalar field"
        );
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));

    const MeshPtrs m = mesh_->ptrs();
    const label nC = m.nCells;
    const label nI = m.nInternalFaces;
    const scalar* pin = phi.internal.data();
    const scalar* pb = phi.boundary.data();

    fv::ScratchPool::Handle h = scratch_.acquire(std::size_t(2)*nC);
    scalar* sumPhi = h.data();
    scalar* perV = sumPhi + nC;

    // fvc::surfaceSum(mag(phi)) (the faces of empty patches excluded), and
    // sumPhi/V
    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            scalar s = 0;
            forEachCellFace(m, c, [&](const label f)
            {
                s += ::fabs(f < nI ? pin[f] : pb[f - nI]);
            });
            sumPhi[c] = s;
            perV[c] = s/m.V[c];
        },
        stream_
    );

    maxResult_.resize(1);
    std::size_t tmpBytes = 0;
    GPUFV_CUDA_CHECK
    (
        cub::DeviceReduce::Max
        (
            nullptr, tmpBytes, perV, maxResult_.data(), nC, stream_
        )
    );
    if (maxTemp_.size() < tmpBytes)
    {
        maxTemp_.resize(tmpBytes);
    }
    GPUFV_CUDA_CHECK
    (
        cub::DeviceReduce::Max
        (
            maxTemp_.data(), tmpBytes, perV, maxResult_.data(), nC, stream_
        )
    );
    scalar maxPerV = 0;
    GPUFV_CUDA_CHECK
    (
        cudaMemcpyAsync
        (
            &maxPerV, maxResult_.data(), sizeof(scalar),
            cudaMemcpyDeviceToHost, stream_
        )
    );

    CourantNumber co;
    const scalar sumAll = reductions_.sum(sumPhi, nC, stream_);
    const scalar sumV = reductions_.sum(m.V, nC, stream_);
    co.max = 0.5*maxPerV*deltaT;
    co.mean = 0.5*(sumAll/sumV)*deltaT;
    return co;
}


ContinuityErrors EngineImpl::continuityErrors
(
    const int phiId,
    const scalar deltaT
)
{
    const Field& phi = field(phiId);
    if (phi.kind != FieldKind::surfaceScalar)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "continuityErrors: " + phi.name + " is not a surface scalar field"
        );
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));

    const MeshPtrs m = mesh_->ptrs();
    const label nC = m.nCells;
    const label nI = m.nInternalFaces;
    const scalar* pin = phi.internal.data();
    const scalar* pb = phi.boundary.data();

    fv::ScratchPool::Handle h = scratch_.acquire(std::size_t(2)*nC);
    scalar* magErrV = h.data();
    scalar* errV = magErrV + nC;

    // contErr = fvc::div(phi) = (sum of the cell's outward fluxes)/V;
    // weightedAverage(V) = sum(contErr*V)/sum(V)
    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            scalar s = 0;
            forEachCellFace(m, c, [&](const label f)
            {
                if (f < nI)
                {
                    s += m.owner[f] == c ? pin[f] : -pin[f];
                }
                else
                {
                    s += pb[f - nI];
                }
            });
            const scalar e = s/m.V[c];
            errV[c] = e*m.V[c];
            magErrV[c] = ::fabs(e)*m.V[c];
        },
        stream_
    );

    const scalar sumV = reductions_.sum(m.V, nC, stream_);
    ContinuityErrors ce;
    ce.sumLocal = deltaT*reductions_.sum(magErrV, nC, stream_)/sumV;
    ce.global = deltaT*reductions_.sum(errV, nC, stream_)/sumV;
    return ce;
}

} // namespace detail
} // namespace gpufv
