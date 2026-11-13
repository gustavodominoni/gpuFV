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
#include <vector>

#include <cub/cub.cuh>

#include "fv/FvMath.cuh"
#include "gpufv/Speedup.hpp"
#include "mesh/CellFaces.cuh"
#include "mesh/FaceLoops.cuh"

namespace gpufv
{
namespace detail
{

namespace
{

// OpenFOAM 13's small and vSmall (doubleScalar.H: epsilon and min of double)
constexpr scalar small_ = std::numeric_limits<scalar>::epsilon();
constexpr scalar vSmall_ = std::numeric_limits<scalar>::min();


//- Foam::max and Foam::min of scalars (ternaries: the signed zeros and
//  NaNs come out as in OpenFOAM, unlike fmax/fmin)
__device__ inline scalar ofMaxS(const scalar a, const scalar b)
{
    return (a > b) ? a : b;
}

__device__ inline scalar ofMinS(const scalar a, const scalar b)
{
    return (a < b) ? a : b;
}


//- max(min(num/den, 1), 0) with Foam's min and max. With den > 0 the
//  correctly rounded quotient is >= 1 when num >= den and <= 0 when num <=
//  0, so those cases (most cells, away from the interface) skip the
//  division: the same bits
__device__ inline scalar clampedRatio(const scalar num, const scalar den)
{
    if (den > 0 && ::isfinite(den))
    {
        if (num >= den)
        {
            return 1.0;
        }
        if (num <= 0)
        {
            return 0.0;
        }
    }
    return ofMaxS(ofMinS(num/den, 1.0), 0.0);
}


//- ofMinS in FP32 (Fp32Kernel::mulesLimiter)
__device__ inline float ofMinF(const float a, const float b)
{
    return (a < b) ? a : b;
}


//- clampedRatio in FP32 for the MULES limiter, rounded towards the bounds:
//  num and den are float sums of non-negative terms (the cell's faces and
//  its bound), each within (faces + 2)*2^-24 of the exact sum, so a lambda
//  from them can let the limited fluxes (applied in FP64) pass the bound by
//  that much (about (2*faces + 6)*2^-24 for the ratio). The ratio is reduced
//  by 2^-18 (enough for cells of up to ~30 faces) unless num exceeds den by
//  more than that margin, when 1 is safe.
__device__ inline float clampedRatioF(const float num, const float den)
{
    constexpr float margin = 3.814697265625e-6f;  // 2^-18
    if (den > 0 && ::isfinite(den))
    {
        if (num >= den*(1 + margin))
        {
            return 1.0f;
        }
        if (num <= 0)
        {
            return 0.0f;
        }
    }
    const float r = (num/den)*(1 - margin);
    const float rMin = (r < 1.0f) ? r : 1.0f;
    return (rMin > 0.0f) ? rMin : 0.0f;
}


//- calculateK's (gradAlphaf/(mag(gradAlphaf) + deltaN)) & Sf of one face:
//  tail is the scalar epilogue's form of the contiguous loops (see
//  EngineImpl::interfaceNormal)
__device__ inline scalar normalFlux
(
    const scalar* v,
    const scalar* s,
    const bool tail,
    const scalar deltaN
)
{
    // A zero gradient (away from the interface): mag is +0, den = deltaN
    // and each v_i/deltaN is v_i's own signed zero, so the sqrt and the
    // divisions are skipped (the same bits)
    if (v[0] == 0 && v[1] == 0 && v[2] == 0 && deltaN > 0 && ::isfinite(deltaN))
    {
        return tail ? fv::dot(v, s) : fv::dotSeq(v, s);
    }
    const scalar ms = tail ? fv::dot(v, v) : fv::dotSeq(v, v);
    const scalar den = __dadd_rn(::sqrt(ms), deltaN);
    const scalar n[3] = {v[0]/den, v[1]/den, v[2]/den};
    return tail ? fv::dot(n, s) : fv::dotSeq(n, s);
}


//- normalFlux with 1/(mag(v) + deltaN) in FP32 (Fp32Kernel::
//  interfaceNormal): (v & s) times the float reciprocal, about 1e-7
//  relative from the FP64 value (no sqrt or division in FP64)
__device__ inline scalar normalFluxFp32
(
    const scalar* v,
    const scalar* s,
    const float deltaN
)
{
    const float mag = sqrtf(float(fv::dotSeq(v, v)));
    return fv::dotSeq(v, s)*scalar(1.0f/(mag + deltaN));
}


//- r = op(a, b, c) over n values of each of nc components; scalar
//  operands (aScalar, bScalar) have one component
enum class Elementwise
{
    negate, scale, reciprocal, add, subtract, multiply, subtractMultiply,
    oneMinus, divide, clamp01, maxZero, maximum, minimum, maxUniform
};


//- Value t of op(a, b, c), whose scalar operands have n values
template<Elementwise Op>
__device__ inline scalar elementwiseValue
(
    const label t,
    const label n,
    const scalar* a,
    const scalar* b,
    const scalar* c,
    const scalar s
)
{
    if constexpr (Op == Elementwise::negate)
    {
        return -a[t];
    }
    else if constexpr (Op == Elementwise::scale)
    {
        return s*a[t];
    }
    else if constexpr (Op == Elementwise::reciprocal)
    {
        return 1.0/a[t];
    }
    else if constexpr (Op == Elementwise::add)
    {
        return a[t] + b[t];
    }
    else if constexpr (Op == Elementwise::subtract)
    {
        return a[t] - b[t];
    }
    else if constexpr (Op == Elementwise::multiply)
    {
        // a scalar, b with nc components
        return __dmul_rn(a[t % n], b[t]);
    }
    else if constexpr (Op == Elementwise::subtractMultiply)
    {
        // a - b*c, b scalar: the product is a separate temporary in
        // OpenFOAM, so it is rounded before the subtraction
        return a[t] - __dmul_rn(b[t % n], c[t]);
    }
    else if constexpr (Op == Elementwise::oneMinus)
    {
        return 1.0 - a[t];
    }
    else if constexpr (Op == Elementwise::divide)
    {
        // a with nc components, b scalar
        return a[t]/b[t % n];
    }
    else if constexpr (Op == Elementwise::clamp01)
    {
        // min(max(a, 0), 1) with Foam's ternaries
        return ofMinS(ofMaxS(a[t], 0.0), 1.0);
    }
    else if constexpr (Op == Elementwise::maxZero)
    {
        return ofMaxS(a[t], 0.0);
    }
    else if constexpr (Op == Elementwise::maximum)
    {
        return ofMaxS(a[t], b[t]);
    }
    else if constexpr (Op == Elementwise::minimum)
    {
        return ofMinS(a[t], b[t]);
    }
    else
    {
        return ofMaxS(a[t], s);
    }
}


//- The operands of an elementwise operation on one part of the fields
//  (their internal or their boundary values)
struct ElementwisePart
{
    label n = 0;
    const scalar* a = nullptr;
    const scalar* b = nullptr;
    const scalar* c = nullptr;
    scalar* r = nullptr;
};


//- r = op(a, b, c) on both parts (internal and boundary values) in one
//  launch: per value the same arithmetic as one launch per part
template<Elementwise Op>
void elementwise
(
    const ElementwisePart p1,
    const ElementwisePart p2,
    const int nc,
    const scalar s,
    cudaStream_t stream
)
{
    const label m1 = p1.n*nc;
    const label m = m1 + p2.n*nc;
    if (m == 0)
    {
        return;
    }
    parallelFor
    (
        m,
        [=] __device__ (const label t)
        {
            if (t < m1)
            {
                p1.r[t] = elementwiseValue<Op>(t, p1.n, p1.a, p1.b, p1.c, s);
            }
            else
            {
                const label u = t - m1;
                p2.r[u] = elementwiseValue<Op>(u, p2.n, p2.a, p2.b, p2.c, s);
            }
        },
        stream
    );
}


void elementwise
(
    const Elementwise op,
    const ElementwisePart p1,
    const ElementwisePart p2,
    const int nc,
    const scalar s,
    cudaStream_t stream
)
{
    switch (op)
    {
        case Elementwise::negate:
            elementwise<Elementwise::negate>(p1, p2, nc, s, stream);
            break;
        case Elementwise::scale:
            elementwise<Elementwise::scale>(p1, p2, nc, s, stream);
            break;
        case Elementwise::reciprocal:
            elementwise<Elementwise::reciprocal>(p1, p2, nc, s, stream);
            break;
        case Elementwise::add:
            elementwise<Elementwise::add>(p1, p2, nc, s, stream);
            break;
        case Elementwise::subtract:
            elementwise<Elementwise::subtract>(p1, p2, nc, s, stream);
            break;
        case Elementwise::multiply:
            elementwise<Elementwise::multiply>(p1, p2, nc, s, stream);
            break;
        case Elementwise::subtractMultiply:
            elementwise<Elementwise::subtractMultiply>(p1, p2, nc, s, stream);
            break;
        case Elementwise::oneMinus:
            elementwise<Elementwise::oneMinus>(p1, p2, nc, s, stream);
            break;
        case Elementwise::divide:
            elementwise<Elementwise::divide>(p1, p2, nc, s, stream);
            break;
        case Elementwise::clamp01:
            elementwise<Elementwise::clamp01>(p1, p2, nc, s, stream);
            break;
        case Elementwise::maxZero:
            elementwise<Elementwise::maxZero>(p1, p2, nc, s, stream);
            break;
        case Elementwise::maximum:
            elementwise<Elementwise::maximum>(p1, p2, nc, s, stream);
            break;
        case Elementwise::minimum:
            elementwise<Elementwise::minimum>(p1, p2, nc, s, stream);
            break;
        case Elementwise::maxUniform:
            elementwise<Elementwise::maxUniform>(p1, p2, nc, s, stream);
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

        case FieldOp::oneMinus:
            scalarOperand(a);
            ew = Elementwise::oneMinus;
            break;

        case FieldOp::divide:
            need(b, "b");
            scalarOperand(*b);
            sameLocation(a, *b);
            ew = Elementwise::divide;
            break;

        case FieldOp::clamp01:
            scalarOperand(a);
            ew = Elementwise::clamp01;
            break;

        case FieldOp::maxZero:
            scalarOperand(a);
            ew = Elementwise::maxZero;
            break;

        case FieldOp::maximum:
        case FieldOp::minimum:
            need(b, "b");
            scalarOperand(a);
            scalarOperand(*b);
            sameType(a, *b);
            ew = call.op == FieldOp::maximum ? Elementwise::maximum : Elementwise::minimum;
            break;

        case FieldOp::maxUniform:
            scalarOperand(a);
            ew = Elementwise::maxUniform;
            break;

        case FieldOp::copy:
        {
            const int r = resultField(call.result, a.kind, {&a});
            Field& R = field(r);
            GPUFV_CUDA_CHECK
            (
                cudaMemcpyAsync
                (
                    R.internal.data(), a.internal.data(), a.internal.bytes(),
                    cudaMemcpyDeviceToDevice, stream_
                )
            );
            GPUFV_CUDA_CHECK
            (
                cudaMemcpyAsync
                (
                    R.boundary.data(), a.boundary.data(), a.boundary.bytes(),
                    cudaMemcpyDeviceToDevice, stream_
                )
            );
            return r;
        }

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

        case FieldOp::mag:
        {
            if (a.nCmpt != 3)
            {
                throw Error
                (
                    ErrorCode::invalidArgument,
                    "fieldOp mag: " + a.name + " is not a vector field"
                );
            }
            const int r = resultField
            (
                call.result,
                a.isVol() ? FieldKind::volScalar : FieldKind::surfaceScalar,
                {&a}
            );
            Field& R = field(r);

            // Internal and boundary values in one launch
            const label n1 = a.nInternal;
            const label n2 = a.nBoundary;
            if (n1 + n2 == 0)
            {
                return r;
            }
            const scalar* v1 = a.internal.data();
            const scalar* v2 = a.boundary.data();
            scalar* m1 = R.internal.data();
            scalar* m2 = R.boundary.data();
            parallelFor
            (
                n1 + n2,
                [=] __device__ (const label t)
                {
                    const bool first = t < n1;
                    const label i = first ? t : t - n1;
                    const label n = first ? n1 : n2;
                    const scalar* v = first ? v1 : v2;
                    const scalar x = v[i];
                    const scalar y = v[std::size_t(n) + i];
                    const scalar z = v[std::size_t(2)*n + i];
                    (first ? m1 : m2)[i] = ::sqrt
                    (
                        __dadd_rn
                        (
                            __dadd_rn(__dmul_rn(x, x), __dmul_rn(y, y)),
                            __dmul_rn(z, z)
                        )
                    );
                },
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

    // Internal and boundary values in one launch
    ElementwisePart internalPart, boundaryPart;
    internalPart.n = R.nInternal;
    internalPart.a = a.internal.data();
    internalPart.b = bi;
    internalPart.c = ci;
    internalPart.r = R.internal.data();
    boundaryPart.n = R.nBoundary;
    boundaryPart.a = a.boundary.data();
    boundaryPart.b = bb;
    boundaryPart.c = cb;
    boundaryPart.r = R.boundary.data();
    elementwise(ew, internalPart, boundaryPart, nc, call.s, stream_);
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

    // GPUFV_SPEEDUP bit 2: the boundary values in one copy or one kernel
    // with the mask on the device, not one copy per patch and component
    if (speedup(speedupPressure))
    {
        if (internal)
        {
            GPUFV_CUDA_CHECK
            (
                cudaMemcpyAsync
                (
                    t.internal.data(), s.internal.data(), t.internal.bytes(),
                    cudaMemcpyDeviceToDevice, stream_
                )
            );
        }
        if (!patchMask)
        {
            GPUFV_CUDA_CHECK
            (
                cudaMemcpyAsync
                (
                    t.boundary.data(), s.boundary.data(), t.boundary.bytes(),
                    cudaMemcpyDeviceToDevice, stream_
                )
            );
            return;
        }
        const std::int8_t* mask = devicePatchMask(patchMask);
        const label* facePatch = mesh_->ptrs().boundaryFacePatch;
        const label nB = t.nBoundary;
        scalar* to = t.boundary.data();
        const scalar* from = s.boundary.data();
        parallelFor
        (
            label(t.nCmpt)*nB,
            [=] __device__ (const label k)
            {
                if (mask[facePatch[k % nB]])
                {
                    to[k] = from[k];
                }
            },
            stream_
        );
        return;
    }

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


// * * * * * * * * * * * * * * * * * * MULES  * * * * * * * * * * * * * * * //

void EngineImpl::constrainPressure
(
    const int pId,
    const int UId,
    const int phiHbyAId,
    const int rAUfId
)
{
    requireMesh("constrainPressure");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));

    Field& p = field(pId);
    const Field& U = field(UId);
    const Field& phiHbyA = field(phiHbyAId);
    const Field& rAUf = field(rAUfId);
    if
    (
        p.kind != FieldKind::volScalar || U.kind != FieldKind::volVector
     || phiHbyA.kind != FieldKind::surfaceScalar
     || rAUf.kind != FieldKind::surfaceScalar
    )
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "constrainPressure: needs a vol scalar p, a vol vector U and"
            " surface scalars phiHbyA and rAUf"
        );
    }

    const std::vector<PatchBc>& pbcs = p.bcs->patches();
    std::vector<std::int8_t> ffp(pbcs.size(), 0);
    bool any = false;
    for (std::size_t i = 0; i < pbcs.size(); i++)
    {
        if (pbcs[i].type == BcType::fixedFluxPressure)
        {
            ffp[i] = 1;
            any = true;
        }
    }
    if (!any)
    {
        return;
    }
    patchFlags_.upload(ffp.data(), ffp.size());
    const std::int8_t* fx = patchFlags_.data();

    const MeshPtrs m = mesh_->ptrs();
    const label nI = m.nInternalFaces;
    const label nB = m.nBoundaryFaces;
    if (p.computed)
    {
        // (operator results share their boundary set: it is not written)
        throw Error
        (
            ErrorCode::invalidArgument,
            "constrainPressure: " + p.name + " is an operator result"
        );
    }
    scalar* grad = p.bcs->refGradDevice();
    const scalar* Ub = U.boundary.data();
    const scalar* phb = phiHbyA.boundary.data();
    const scalar* rb = rAUf.boundary.data();

    // snGrad = (phiHbyA_b - (Sf_b & U_b))/(magSf_b*rAUf_b), per-patch field
    // loops (the dot's form follows the boundary face's loop position)
    parallelFor
    (
        nB,
        [=] __device__ (const label b)
        {
            if (m.boundaryFaceEmpty[b] || !fx[m.boundaryFacePatch[b]])
            {
                return;
            }
            const label f = nI + b;
            const scalar s[3] = {m.Sfx[f], m.Sfy[f], m.Sfz[f]};
            const scalar u[3] = {Ub[b], Ub[nB + b], Ub[2*nB + b]};
            const scalar SfU =
                m.boundaryFaceTail[b] ? fv::dot(s, u) : fv::dotSeq(s, u);
            grad[b] =
                __dsub_rn(phb[b], SfU)/__dmul_rn(m.magSf[f], rb[b]);
        },
        stream_
    );
}


void EngineImpl::deviceMaxTo(const scalar* x, const label n, scalar* out)
{
    std::size_t tmpBytes = 0;
    GPUFV_CUDA_CHECK
    (
        cub::DeviceReduce::Max(nullptr, tmpBytes, x, out, n, stream_)
    );
    if (maxTemp_.size() < tmpBytes)
    {
        maxTemp_.resize(tmpBytes);
    }
    GPUFV_CUDA_CHECK
    (
        cub::DeviceReduce::Max(maxTemp_.data(), tmpBytes, x, out, n, stream_)
    );
}


void EngineImpl::deviceMinTo(const scalar* x, const label n, scalar* out)
{
    std::size_t tmpBytes = 0;
    GPUFV_CUDA_CHECK
    (
        cub::DeviceReduce::Min(nullptr, tmpBytes, x, out, n, stream_)
    );
    if (maxTemp_.size() < tmpBytes)
    {
        maxTemp_.resize(tmpBytes);
    }
    GPUFV_CUDA_CHECK
    (
        cub::DeviceReduce::Min(maxTemp_.data(), tmpBytes, x, out, n, stream_)
    );
}


scalar EngineImpl::deviceMax(const scalar* x, const label n)
{
    maxResult_.resize(1);
    deviceMaxTo(x, n, maxResult_.data());
    hostScalar_.reserve(1);
    GPUFV_CUDA_CHECK
    (
        cudaMemcpyAsync
        (
            hostScalar_.data(), maxResult_.data(), sizeof(scalar),
            cudaMemcpyDeviceToHost, stream_
        )
    );
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return hostScalar_.data()[0];
}


scalar EngineImpl::deviceMin(const scalar* x, const label n)
{
    maxResult_.resize(1);
    deviceMinTo(x, n, maxResult_.data());
    hostScalar_.reserve(1);
    GPUFV_CUDA_CHECK
    (
        cudaMemcpyAsync
        (
            hostScalar_.data(), maxResult_.data(), sizeof(scalar),
            cudaMemcpyDeviceToHost, stream_
        )
    );
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return hostScalar_.data()[0];
}


int EngineImpl::mulesCorrect(const MulesCall& call)
{
    requireMesh("mulesCorrect");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const char* what = "mulesCorrect";

    Field& psiF = namedField(call.psi, what);
    const Field& phiBDF = namedField(call.phiBD, what);
    Field& phiCorrF = namedField(call.phiCorr, what);
    if
    (
        psiF.kind != FieldKind::volScalar
     || phiBDF.kind != FieldKind::surfaceScalar
     || phiCorrF.kind != FieldKind::surfaceScalar
    )
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "mulesCorrect: psi must be a vol scalar, phiBD and phiCorr"
            " surface scalars"
        );
    }
    if (!(call.deltaT > 0) || call.nLimiterIter < 0)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "mulesCorrect: deltaT must be positive and nLimiterIter >= 0"
        );
    }

    const auto& patches = mesh_->patches();
    const int nP = int(patches.size());
    std::vector<std::int8_t> fixes(nP, 0);
    if (call.fixesValue)
    {
        fixes.assign(call.fixesValue, call.fixesValue + nP);
    }
    patchFlags_.upload(fixes.data(), nP);
    const std::int8_t* fx = patchFlags_.data();

    const MeshPtrs m = mesh_->ptrs();
    const label n = m.nCells;
    const label nI = m.nInternalFaces;
    const label nB = m.nBoundaryFaces;

    scalar* psi = psiF.internal.data();
    const scalar* psiB = psiF.boundary.data();
    const scalar* bdIn = phiBDF.internal.data();
    const scalar* bdB = phiBDF.boundary.data();
    scalar* pcIn = phiCorrF.internal.data();
    scalar* pcB = phiCorrF.boundary.data();

    // CMULES: rDeltaT = 1.0/deltaT (Euler)
    const scalar rDeltaT = 1.0/call.deltaT;
    const bool rDeltaOk = rDeltaT > 0 && std::isfinite(rDeltaT);
    const scalar psiMax = call.psiMax;
    const scalar psiMin = call.psiMin;
    const scalar rootVSmall = std::sqrt(vSmall_);
    const scalar smallSqr = small_*small_;

    fv::ScratchPool::Handle hCells = scratch_.acquire(6*std::size_t(n));
    scalar* psiMaxn = hCells.data();
    scalar* psiMinn = psiMaxn + n;
    scalar* sumPhip = psiMinn + n;
    scalar* mSumPhim = sumPhip + n;
    scalar* lambdam = mSumPhim + n;
    scalar* lambdap = lambdam + n;
    fv::ScratchPool::Handle hFaces = scratch_.acquire(std::size_t(nI) + nB);
    scalar* lambdaIn = hFaces.data();
    scalar* lambdaB = lambdaIn + nI;

    // The convergence test (tolerance > 0): per face |delta lambda|*res
    const scalar tol = call.tolerance;
    fv::ScratchPool::Handle hRes =
        scratch_.acquire(tol > 0 ? std::size_t(nI) + nB : 1);
    scalar* dIn = hRes.data();
    scalar* dB = dIn + nI;
    int passes = 0;

    // Fp32Kernel::mulesLimiter (iterations without a tolerance): the first
    // pass below in FP64, its cell bounds and flux sums and the internal
    // faces' phiCorr rounded to float, then the limiter iterations in FP32
    // (float lambdas)
    const bool fp32 = !(tol > 0) && (m.fp32 & Fp32Kernel::mulesLimiter);
    fv::ScratchPool::Handle hF =
        scratch_.acquire(fp32 ? (8*std::size_t(n) + nI)/2 + 1 : 1);
    float* psiMaxnF = reinterpret_cast<float*>(hF.data());
    float* psiMinnF = psiMaxnF + n;
    float* sumPhipF = psiMinnF + n;
    float* mSumPhimF = sumPhipF + n;
    float* pcF = mSumPhimF + 5*std::size_t(n);  // after 4 lambda arrays

    // limitCorr: lambda = 1; MULES::limiter, local bounds (globalBounds no):
    // per cell, its faces in ascending order as OpenFOAM's face loops reach
    // it (internal faces, then the patches in order)
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            scalar pmax = psiMin;
            scalar pmin = psiMax;
            scalar sp = 0;
            scalar ms = 0;
            forEachCellFaceNb
            (
                m, c,
                [&](const label f, const bool own, const label nb)
            {
                if (f < nI)
                {
                    pmax = ofMaxS(pmax, psi[nb]);
                    pmin = ofMinS(pmin, psi[nb]);
                    const scalar pc = pcIn[f];
                    if (fp32 && own)
                    {
                        pcF[f] = float(pc);
                    }
                    if (own)
                    {
                        if (pc > 0) sp += pc; else ms -= pc;
                    }
                    else
                    {
                        if (pc > 0) ms += pc; else sp -= pc;
                    }
                }
                else
                {
                    const label b = f - nI;
                    if (fx[m.boundaryFacePatch[b]])
                    {
                        pmax = ofMaxS(pmax, psiB[b]);
                        pmin = ofMinS(pmin, psiB[b]);
                    }
                    const scalar pc = pcB[b];
                    if (pc > 0) sp += pc; else ms -= pc;
                }
            }
            );

            // psiMaxn = min(psiMaxn, psiMax); psiMinn = max(psiMinn, psiMin)
            pmax = ofMinS(pmax, psiMax);
            pmin = ofMaxS(pmin, psiMin);

            // SuCorr = (V*rDeltaT)*psi; psiMaxn = V*(rDeltaT*psiMaxn) - SuCorr;
            // psiMinn = SuCorr - V*(rDeltaT*psiMinn): separate field
            // operations, not fused
            const scalar V = m.V[c];
            const scalar SuCorr = __dmul_rn(__dmul_rn(V, rDeltaT), psi[c]);
            const scalar maxn =
                __dsub_rn(__dmul_rn(V, __dmul_rn(rDeltaT, pmax)), SuCorr);
            const scalar minn =
                __dsub_rn(SuCorr, __dmul_rn(V, __dmul_rn(rDeltaT, pmin)));
            if (fp32)
            {
                psiMaxnF[c] = float(maxn);
                psiMinnF[c] = float(minn);
                sumPhipF[c] = float(sp);
                mSumPhimF[c] = float(ms);
            }
            else
            {
                psiMaxn[c] = maxn;
                psiMinn[c] = minn;
                sumPhip[c] = sp;
                mSumPhim[c] = ms;
            }
        },
        stream_
    );
    // Without a tolerance the face lambdas are a function of the previous
    // iteration's lambdam/lambdap (internal: pcIn's sign picks min(lambdap,
    // lambdam) of owner and neighbour; outlet boundary faces: the owner's;
    // other faces keep 1): each iteration is one cell pass that rebuilds
    // its faces' lambdas from the previous iteration's cell values (ping-
    // pong buffers), and phiCorr *= lambda takes the last ones. The same
    // values in the same order as the face-array passes below.
    const bool singlePass = !(tol > 0);
    fv::ScratchPool::Handle hPrev =
        scratch_.acquire(singlePass && !fp32 ? 2*std::size_t(n) : 1);
    if (fp32)
    {
        // The single-pass iterations below in FP32: rootVSmall becomes the
        // smallest normal float (a zero sum still gives a 0 or 1 lambda)
        float* lmBuf[2] = {mSumPhimF + n, mSumPhimF + 2*std::size_t(n)};
        float* lpBuf[2] =
            {mSumPhimF + 3*std::size_t(n), mSumPhimF + 4*std::size_t(n)};
        const float rootVSmallF = std::numeric_limits<float>::min();
        const int nIter = call.nLimiterIter;

        for (int j = 0; j < nIter; j++)
        {
            const float* lmOld = lmBuf[(j + 1) % 2];
            const float* lpOld = lpBuf[(j + 1) % 2];
            float* lmNew = lmBuf[j % 2];
            float* lpNew = lpBuf[j % 2];
            parallelFor
            (
                n,
                [=] __device__ (const label c)
                {
                    float slp = 0;
                    float mslm = 0;
                    if (j > 0)
                    {
                        forEachCellFaceNb
                        (
                            m, c,
                            [&](const label f, const bool own, const label nb)
                        {
                            if (f < nI)
                            {
                                const label o = own ? c : nb;
                                const label ne = own ? nb : c;
                                const float pc = pcF[f];
                                const float l =
                                    pc > 0
                                  ? ofMinF(lpOld[o], lmOld[ne])
                                  : ofMinF(lmOld[o], lpOld[ne]);
                                const float q = l*pc;
                                if (own)
                                {
                                    if (q > 0) slp += q; else mslm -= q;
                                }
                                else
                                {
                                    if (q > 0) mslm += q; else slp -= q;
                                }
                            }
                            else
                            {
                                const label b = f - nI;
                                const float l =
                                    bdB[b] + pcB[b] > smallSqr
                                  ? (pcB[b] > 0 ? lpOld[c] : lmOld[c])
                                  : 1.0f;
                                const float q = l*float(pcB[b]);
                                if (q > 0) slp += q; else mslm -= q;
                            }
                        });
                    }
                    const float numM = j > 0 ? slp + psiMaxnF[c] : psiMaxnF[c];
                    const float numP = j > 0 ? mslm + psiMinnF[c] : psiMinnF[c];
                    lmNew[c] = clampedRatioF(numM, mSumPhimF[c] + rootVSmallF);
                    lpNew[c] = clampedRatioF(numP, sumPhipF[c] + rootVSmallF);
                },
                stream_
            );
        }
        passes = nIter;

        // phiCorr *= lambda with the last iteration's lambdas (1 without
        // iterations)
        const float* lmLast = nIter > 0 ? lmBuf[(nIter - 1) % 2] : nullptr;
        const float* lpLast = nIter > 0 ? lpBuf[(nIter - 1) % 2] : nullptr;
        parallelForInternalFaces
        (
            m,
            [=] __device__ (const label f, const label own, const label nei)
            {
                const float l =
                    !lmLast ? 1.0f
                  : pcIn[f] > 0
                  ? ofMinF(lpLast[own], lmLast[nei])
                  : ofMinF(lmLast[own], lpLast[nei]);
                pcIn[f] = __dmul_rn(pcIn[f], scalar(l));
            },
            stream_
        );
        parallelFor
        (
            nB,
            [=] __device__ (const label b)
            {
                if (m.boundaryFaceEmpty[b])
                {
                    return;
                }
                const label c = m.owner[nI + b];
                const float l =
                    lmLast && bdB[b] + pcB[b] > smallSqr
                  ? (pcB[b] > 0 ? lpLast[c] : lmLast[c])
                  : 1.0f;
                pcB[b] = __dmul_rn(pcB[b], scalar(l));
            },
            stream_
        );
    }
    else if (singlePass)
    {
        scalar* lmBuf[2] = {lambdam, hPrev.data()};
        scalar* lpBuf[2] = {lambdap, hPrev.data() + n};
        const int nIter = call.nLimiterIter;

        for (int j = 0; j < nIter; j++)
        {
            const scalar* lmOld = lmBuf[(j + 1) % 2];
            const scalar* lpOld = lpBuf[(j + 1) % 2];
            scalar* lmNew = lmBuf[j % 2];
            scalar* lpNew = lpBuf[j % 2];
            parallelFor
            (
                n,
                [=] __device__ (const label c)
                {
                    scalar slp = 0;
                    scalar mslm = 0;
                    if (j > 0)
                    {
                        forEachCellFaceNb
                        (
                            m, c,
                            [&](const label f, const bool own, const label nb)
                        {
                            if (f < nI)
                            {
                                const label o = own ? c : nb;
                                const label ne = own ? nb : c;
                                const scalar l =
                                    pcIn[f] > 0
                                  ? ofMinS(lpOld[o], lmOld[ne])
                                  : ofMinS(lmOld[o], lpOld[ne]);
                                const scalar q = __dmul_rn(l, pcIn[f]);
                                if (own)
                                {
                                    if (q > 0) slp += q; else mslm -= q;
                                }
                                else
                                {
                                    if (q > 0) mslm += q; else slp -= q;
                                }
                            }
                            else
                            {
                                const label b = f - nI;
                                const scalar l =
                                    bdB[b] + pcB[b] > smallSqr
                                  ? (pcB[b] > 0 ? lpOld[c] : lmOld[c])
                                  : 1.0;
                                const scalar q = __dmul_rn(l, pcB[b]);
                                if (q > 0) slp += q; else mslm -= q;
                            }
                        });
                    }
                    const scalar numM = j > 0 ? slp + psiMaxn[c] : psiMaxn[c];
                    const scalar numP = j > 0 ? mslm + psiMinn[c] : psiMinn[c];
                    lmNew[c] = clampedRatio(numM, mSumPhim[c] + rootVSmall);
                    lpNew[c] = clampedRatio(numP, sumPhip[c] + rootVSmall);
                },
                stream_
            );
        }
        passes = nIter;

        // phiCorr *= lambda with the last iteration's lambdas (1 without
        // iterations)
        const scalar* lmLast = nIter > 0 ? lmBuf[(nIter - 1) % 2] : nullptr;
        const scalar* lpLast = nIter > 0 ? lpBuf[(nIter - 1) % 2] : nullptr;
        parallelForInternalFaces
        (
            m,
            [=] __device__ (const label f, const label own, const label nei)
            {
                const scalar l =
                    !lmLast ? 1.0
                  : pcIn[f] > 0
                  ? ofMinS(lpLast[own], lmLast[nei])
                  : ofMinS(lmLast[own], lpLast[nei]);
                pcIn[f] = __dmul_rn(pcIn[f], l);
            },
            stream_
        );
        parallelFor
        (
            nB,
            [=] __device__ (const label b)
            {
                if (m.boundaryFaceEmpty[b])
                {
                    return;
                }
                const label c = m.owner[nI + b];
                const scalar l =
                    lmLast && bdB[b] + pcB[b] > smallSqr
                  ? (pcB[b] > 0 ? lpLast[c] : lmLast[c])
                  : 1.0;
                pcB[b] = __dmul_rn(pcB[b], l);
            },
            stream_
        );
    }
    else
    {
        parallelFor
        (
            nI + nB,
            [=] __device__ (const label f)
            {
                lambdaIn[f] = 1.0;
            },
            stream_
        );
    }

    for (int j = 0; !singlePass && j < call.nLimiterIter; j++)
    {
        // lambdam, lambdap; from the second iteration with the sums of the
        // limited fluxes
        parallelFor
        (
            n,
            [=] __device__ (const label c)
            {
                scalar slp = 0;
                scalar mslm = 0;
                if (j > 0)
                {
                    forEachCellFaceNb
                    (
                        m, c,
                        [&](const label f, const bool own, const label)
                    {
                        if (f < nI)
                        {
                            const scalar q = __dmul_rn(lambdaIn[f], pcIn[f]);
                            if (own)
                            {
                                if (q > 0) slp += q; else mslm -= q;
                            }
                            else
                            {
                                if (q > 0) mslm += q; else slp -= q;
                            }
                        }
                        else
                        {
                            const label b = f - nI;
                            const scalar q = __dmul_rn(lambdaB[b], pcB[b]);
                            if (q > 0) slp += q; else mslm -= q;
                        }
                    });
                }
                const scalar numM = j > 0 ? slp + psiMaxn[c] : psiMaxn[c];
                const scalar numP = j > 0 ? mslm + psiMinn[c] : psiMinn[c];
                lambdam[c] = clampedRatio(numM, mSumPhim[c] + rootVSmall);
                lambdap[c] = clampedRatio(numP, sumPhip[c] + rootVSmall);
            },
            stream_
        );

        // Internal faces; boundary faces (non-coupled): outlet faces only.
        // With a tolerance, each face's |lambda - lambda0|*res where
        // res = |phiCorr|/phiCorrNorm > tol (else 0), phiCorrNorm =
        // V*rDeltaT and its min over the two cells of an internal face
        parallelForInternalFaces
        (
            m,
            [=] __device__ (const label f, const label own, const label nei)
            {
                const scalar l0 = lambdaIn[f];
                const scalar l =
                    pcIn[f] > 0
                  ? ofMinS(lambdap[own], lambdam[nei])
                  : ofMinS(lambdam[own], lambdap[nei]);
                lambdaIn[f] = l;
                if (tol > 0)
                {
                    const scalar res =
                        ::fabs(pcIn[f])
                       /ofMinS
                        (
                            __dmul_rn(m.V[own], rDeltaT),
                            __dmul_rn(m.V[nei], rDeltaT)
                        );
                    dIn[f] = res > tol ? __dmul_rn(::fabs(l - l0), res) : 0.0;
                }
            },
            stream_
        );
        parallelFor
        (
            nB,
            [=] __device__ (const label b)
            {
                if (tol > 0)
                {
                    dB[b] = 0;
                }
                if (m.boundaryFaceEmpty[b])
                {
                    return;
                }
                if (bdB[b] + pcB[b] > smallSqr)
                {
                    const label c = m.owner[nI + b];
                    const scalar l0 = lambdaB[b];
                    const scalar l = pcB[b] > 0 ? lambdap[c] : lambdam[c];
                    lambdaB[b] = l;
                    if (tol > 0)
                    {
                        const scalar res =
                            ::fabs(pcB[b])/__dmul_rn(m.V[c], rDeltaT);
                        if (res > tol)
                        {
                            dB[b] = __dmul_rn(::fabs(l - l0), res);
                        }
                    }
                }
            },
            stream_
        );

        passes = j + 1;
        if (tol > 0 && deviceMax(dIn, nI + nB) < tol)
        {
            break;
        }
    }

    // phiCorr *= lambda (single pass: done above); then MULES::correct:
    // psi = (rDeltaT*psi - surfaceIntegrate(phiCorr))/rDeltaT
    if (!singlePass)
    {
        parallelFor
        (
            nI,
            [=] __device__ (const label f)
            {
                pcIn[f] = __dmul_rn(pcIn[f], lambdaIn[f]);
            },
            stream_
        );
        parallelFor
        (
            nB,
            [=] __device__ (const label b)
            {
                if (!m.boundaryFaceEmpty[b])
                {
                    pcB[b] = __dmul_rn(pcB[b], lambdaB[b]);
                }
            },
            stream_
        );
    }
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            scalar s = 0;
            forEachCellFaceNb
            (
                m, c,
                [&](const label f, const bool own, const label)
            {
                if (f < nI)
                {
                    if (own) s += pcIn[f]; else s -= pcIn[f];
                }
                else
                {
                    s += pcB[f - nI];
                }
            });
            s = fv::divSkipZero(s, m.V[c]);

            // s a signed zero and psi +0 or 1 (bulk cells): rDeltaT*psi is
            // +0 or rDeltaT exactly, minus s unchanged, divided by rDeltaT
            // gives psi back, so psi stays (the same bits)
            const scalar p = psi[c];
            const bool unchanged =
                s == 0 && rDeltaOk
             && (p == 1.0 || (p == 0 && !::signbit(p)));
            if (!unchanged)
            {
                psi[c] = __dsub_rn(__dmul_rn(rDeltaT, p), s)/rDeltaT;
            }
        },
        stream_
    );
    return passes;
}


int EngineImpl::interfaceCompression(const InterfaceCompressionCall& call)
{
    requireMesh("interfaceCompression");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const char* what = "interfaceCompression";

    const Field& alpha = namedField(call.alpha, what);
    const Field& phi = namedField(call.phi, what);
    const Field& nHatf = namedField(call.nHatf, what);
    if
    (
        alpha.kind != FieldKind::volScalar
     || phi.kind != FieldKind::surfaceScalar
     || nHatf.kind != FieldKind::surfaceScalar
    )
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "interfaceCompression: alpha must be a vol scalar, phi and nHatf"
            " surface scalars"
        );
    }
    const int r = resultField
    (
        call.result, FieldKind::surfaceScalar, {&alpha, &phi, &nHatf}
    );

    // Optional products of the same pass: flux = phi*result, corr = flux -
    // corrBase
    const bool withFlux = call.flux || call.corr || call.corrBase;
    int rFlux = -1;
    int rCorr = -1;
    const Field* base = nullptr;
    if (withFlux)
    {
        if (!call.flux || !call.corr || !call.corrBase)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "interfaceCompression: flux, corr and corrBase go together"
            );
        }
        base = &namedField(call.corrBase, what);
        if (base->kind != FieldKind::surfaceScalar)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "interfaceCompression: corrBase must be a surface scalar"
            );
        }
        rFlux = resultField
        (
            call.flux, FieldKind::surfaceScalar,
            {&alpha, &phi, &nHatf, base, &field(r)}
        );
        rCorr = resultField
        (
            call.corr, FieldKind::surfaceScalar,
            {&alpha, &phi, &nHatf, base, &field(r), &field(rFlux)}
        );
    }

    // tScheme_().interpolate(vf) with vanLeer weights from the Gauss
    // gradient of alpha (interpolationWeights), the linear vff, the
    // compression term (each product its own field operation, 0 on the
    // non-coupled boundary faces), then (vanLeer + vfc).maxMin(0, 1): one
    // face pass (fv::interfaceCompressionFlux)
    const MeshPtrs m = mesh_->ptrs();
    checkGradScheme("grad(" + alpha.name + ')');
    fv::ScratchPool::Handle gH;
    const scalar* grad = nullptr;
    if (call.grad)
    {
        // The caller's gradient of the current alpha (the same
        // fv::gaussGrad values)
        const Field& G = namedField(call.grad, what);
        if (G.kind != FieldKind::volVector)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "interfaceCompression: grad must be a vol vector"
            );
        }
        grad = G.internal.data();
    }
    else
    {
        gH = scratch_.acquire(std::size_t(3)*(m.nCells + m.nBoundaryFaces));
        fv::VolOut g;
        g.in = gH.data();
        g.bnd = gH.data() + std::size_t(3)*m.nCells;
        fv::gaussGrad(m, volIn(alpha), g, stream_);
        grad = g.in;
    }

    fv::CompressionFluxArgs a;
    a.alpha = alpha.internal.data();
    a.alphaB = alpha.boundary.data();
    a.grad = grad;
    a.phi = surfIn(phi);
    a.nHatf = nHatf.internal.data();
    a.cAlpha = call.cAlpha;
    a.fusedLinear = call.fusedLinear;
    a.result = surfOut(field(r));
    if (withFlux)
    {
        a.flux = surfOut(field(rFlux));
        a.corr = surfOut(field(rCorr));
        a.base = surfIn(*base);
    }
    fv::interfaceCompressionFlux(m, a, stream_);
    return r;
}


int EngineImpl::interfaceNormal(const InterfaceNormalCall& call)
{
    requireMesh("interfaceNormal");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const Field& alpha = namedField(call.alpha, "interfaceNormal");
    if (alpha.kind != FieldKind::volScalar)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "interfaceNormal: " + alpha.name + " is not a vol scalar"
        );
    }

    // gradAlpha = fvc::grad(alpha1, "nHat"); gradAlphaf = fvc::interpolate
    const std::string gName =
        call.grad ? std::string(call.grad)
      : "interfaceNormal:grad(" + alpha.name + ')';
    const std::string gfName = "interfaceNormal:interpolate(" + gName + ')';
    FvcCall g;
    g.op = Fvc::grad;
    g.result = gName.c_str();
    g.field = call.alpha;
    g.scheme = "nHat";
    const int gId = fvc(g);

    // With the linear scheme the face gradient is interpolated in the
    // nHatf kernel (same arithmetic as fv::interpolate, not stored);
    // other schemes interpolate into a surface field first
    const bool linear =
        schemes_.interpolation("interpolate(" + gName + ')', false).kind
     == fv::InterpKind::linear;
    int gfId = gId;
    if (!linear)
    {
        FvcCall gi;
        gi.op = Fvc::interpolate;
        gi.result = gfName.c_str();
        gi.field = gName.c_str();
        gfId = fvc(gi);
    }

    const int r = resultField
    (
        call.nHatf, FieldKind::surfaceScalar, {&alpha, &field(gfId)}
    );
    const Field& GF = field(gfId);
    Field& R = field(r);

    // nHatfv = gradAlphaf/(mag(gradAlphaf) + deltaN); nHatf = nHatfv & Sf.
    // mag and & are contiguous field loops: the vectorized body fuses left
    // to right (dotSeq), the scalar epilogue of an odd-sized loop (the last
    // internal face, the last face of an odd-sized patch) the first product
    // (dot)
    const MeshPtrs m = mesh_->ptrs();
    const label nC = m.nCells;
    const label nI = m.nInternalFaces;
    const label nB = m.nBoundaryFaces;
    const scalar deltaN = call.deltaN;
    const scalar* gIn = GF.internal.data();
    const scalar* gB = GF.boundary.data();
    scalar* rIn = R.internal.data();
    scalar* rB = R.boundary.data();
    const bool oddInternal = nI % 2 == 1;
    const bool fp32 = (m.fp32 & Fp32Kernel::interfaceNormal) != 0;
    const float deltaNf = float(deltaN);

    if (linear)
    {
        // gIn: the cell gradient; interpolateN<3> with fused weights
        parallelForInternalFaces
        (
            m,
            [=] __device__ (const label f, const label P, const label Nb)
            {
                const scalar w = m.weights[f];
                scalar v[3];
                for (int d = 0; d < 3; d++)
                {
                    const scalar vP = gIn[d*nC + P];
                    const scalar vN = gIn[d*nC + Nb];
                    v[d] = fv::fmaOF(w, vP - vN, vN);
                }
                const scalar s[3] = {m.Sfx[f], m.Sfy[f], m.Sfz[f]};
                rIn[f] =
                    fp32
                  ? normalFluxFp32(v, s, deltaNf)
                  : normalFlux(v, s, oddInternal && f == nI - 1, deltaN);
            },
            stream_
        );
    }
    else
    {
        parallelFor
        (
            nI,
            [=] __device__ (const label f)
            {
                const scalar v[3] = {gIn[f], gIn[nI + f], gIn[2*nI + f]};
                const scalar s[3] = {m.Sfx[f], m.Sfy[f], m.Sfz[f]};
                rIn[f] =
                    fp32
                  ? normalFluxFp32(v, s, deltaNf)
                  : normalFlux(v, s, oddInternal && f == nI - 1, deltaN);
            },
            stream_
        );
    }
    parallelFor
    (
        nB,
        [=] __device__ (const label b)
        {
            if (m.boundaryFaceEmpty[b])
            {
                rB[b] = 0;
                return;
            }
            const scalar v[3] = {gB[b], gB[nB + b], gB[2*nB + b]};
            const label f = nI + b;
            const scalar s[3] = {m.Sfx[f], m.Sfy[f], m.Sfz[f]};
            rB[b] =
                fp32
              ? normalFluxFp32(v, s, deltaNf)
              : normalFlux(v, s, m.boundaryFaceTail[b], deltaN);
        },
        stream_
    );

    // K = -fvc::div(nHatf)
    if (call.K)
    {
        const std::string divName = std::string(call.K) + ":div";
        FvcCall d;
        d.op = Fvc::div;
        d.result = divName.c_str();
        d.field = call.nHatf;
        fvc(d);
        FieldOpCall neg;
        neg.op = FieldOp::negate;
        neg.result = call.K;
        neg.a = divName.c_str();
        fieldOp(neg);
    }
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

    return courantFrom(sumPhi, perV, deltaT);
}


CourantNumber EngineImpl::courantFrom
(
    const scalar* sumPhi,
    const scalar* perV,
    const scalar deltaT
)
{
    const MeshPtrs m = mesh_->ptrs();
    const label nC = m.nCells;

    // max(sumPhi/V), sum(sumPhi), sum(V), then one readback
    scalar* slot = reductions_.slots(3, stream_);
    deviceMaxTo(perV, nC, slot);
    reductions_.sumTo(sumPhi, nC, slot + 1, stream_);
    reductions_.sumTo(m.V, nC, slot + 2, stream_);
    const scalar* h = reductions_.fetch(3, stream_);

    CourantNumber co;
    co.max = 0.5*h[0]*deltaT;
    co.mean = 0.5*(h[1]/h[2])*deltaT;
    return co;
}


CourantNumber EngineImpl::interfaceCourantNumber
(
    const int phiId,
    const int alphaId,
    const scalar deltaT
)
{
    const Field& phi = field(phiId);
    const Field& alpha = field(alphaId);
    if
    (
        phi.kind != FieldKind::surfaceScalar
     || alpha.kind != FieldKind::volScalar
    )
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "interfaceCourantNumber: needs a surface scalar flux and a vol"
            " scalar volume fraction"
        );
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));

    const MeshPtrs m = mesh_->ptrs();
    const label nC = m.nCells;
    const label nI = m.nInternalFaces;
    const scalar* pin = phi.internal.data();
    const scalar* pb = phi.boundary.data();
    const scalar* a = alpha.internal.data();

    fv::ScratchPool::Handle h = scratch_.acquire(std::size_t(2)*nC);
    scalar* sumPhi = h.data();
    scalar* perV = sumPhi + nC;

    // sumPhi = nearInterface*surfaceSum(mag(phi)), nearInterface =
    // pos0(alpha - 0.01)*pos0(0.99 - alpha); then sumPhi/V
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
            const scalar near =
                (a[c] - 0.01 >= 0 ? 1.0 : 0.0)*(0.99 - a[c] >= 0 ? 1.0 : 0.0);
            const scalar sp = near*s;
            sumPhi[c] = sp;
            perV[c] = sp/m.V[c];
        },
        stream_
    );

    return courantFrom(sumPhi, perV, deltaT);
}


void EngineImpl::accumulatePatchSums(const int fluxId, const scalar weight)
{
    const Field& flux = field(fluxId);
    if (flux.kind != FieldKind::surfaceScalar)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "accumulatePatchSums: " + flux.name + " is not a surface scalar"
        );
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));

    const std::vector<PatchInfo>& patches = mesh_->patches();
    const label nP = label(patches.size());
    if (nP == 0)
    {
        return;
    }
    if (label(patchSums_.size()) != nP)
    {
        patchSums_.resize(nP);
        patchSums_.setZero(stream_);
        patchStepSums_.resize(nP);
    }
    patchStepSums_.setZero(stream_);
    const scalar* b = flux.boundary.data();
    for (label p = 0; p < nP; p++)
    {
        const PatchInfo& pi = patches[p];
        if (pi.empty || pi.size <= 0)
        {
            continue;
        }
        reductions_.sumTo
        (
            b + pi.boundaryStart, pi.size, patchStepSums_.data() + p, stream_
        );
    }
    scalar* acc = patchSums_.data();
    const scalar* step = patchStepSums_.data();
    parallelFor
    (
        nP,
        [=] __device__ (const label p)
        {
            acc[p] += weight*step[p];
        },
        stream_
    );
}


PatchSums EngineImpl::patchSums()
{
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    PatchSums r;
    const std::vector<PatchInfo>& patches = mesh_->patches();
    for (const PatchInfo& pi : patches)
    {
        r.names.push_back(pi.name);
    }
    r.sums.assign(patches.size(), 0);
    if (!patchSums_.empty() && patchSums_.size() == patches.size())
    {
        GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream_));
        patchSums_.download(r.sums.data());
    }
    return r;
}


VolumeFractionStats EngineImpl::volumeFractionStats(const int alphaId)
{
    const Field& alpha = field(alphaId);
    if (alpha.kind != FieldKind::volScalar)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "volumeFractionStats: " + alpha.name + " is not a vol scalar"
        );
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));

    const MeshPtrs m = mesh_->ptrs();
    const label nC = m.nCells;
    const scalar* a = alpha.internal.data();

    fv::ScratchPool::Handle h = scratch_.acquire(std::size_t(nC));
    scalar* aV = h.data();
    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            aV[c] = __dmul_rn(m.V[c], a[c]);
        },
        stream_
    );

    // The four reductions, then one readback
    scalar* slot = reductions_.slots(4, stream_);
    reductions_.sumTo(aV, nC, slot, stream_);
    reductions_.sumTo(m.V, nC, slot + 1, stream_);
    deviceMinTo(a, nC, slot + 2);
    deviceMaxTo(a, nC, slot + 3);
    const scalar* hs = reductions_.fetch(4, stream_);

    VolumeFractionStats s;
    s.volume = hs[0];
    s.meshVolume = hs[1];
    s.weightedAverage = hs[0]/hs[1];
    s.min = hs[2];
    s.max = hs[3];
    return s;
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
            forEachCellFaceNb
            (
                m, c,
                [&](const label f, const bool own, const label)
            {
                if (f < nI)
                {
                    s += own ? pin[f] : -pin[f];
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

    // sum(V), sum(|e|V), sum(eV), then one readback
    scalar* slot = reductions_.slots(3, stream_);
    reductions_.sumTo(m.V, nC, slot, stream_);
    reductions_.sumTo(magErrV, nC, slot + 1, stream_);
    reductions_.sumTo(errV, nC, slot + 2, stream_);
    const scalar* hs = reductions_.fetch(3, stream_);
    const scalar sumV = hs[0];
    ContinuityErrors ce;
    ce.sumLocal = deltaT*hs[1]/sumV;
    ce.global = deltaT*hs[2]/sumV;
    return ce;
}

} // namespace detail
} // namespace gpufv
