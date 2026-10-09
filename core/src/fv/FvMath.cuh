// Small-vector arithmetic with OpenFOAM's exact operation order.
//
// Every function evaluates its result with the same sequence of IEEE
// operations as the corresponding OpenFOAM primitive (VectorSpace, Tensor,
// Scalar.H), so that the bitwise-oracle build reproduces OpenFOAM results
// exactly. Tensors are row-major: T[3*i + j] is T_ij (xx, xy, xz, yx, ...).
//
// FMA contraction: the OpenFOAM 13 package (openfoam.org, x86-64-v3) is
// compiled by GCC with -O3 and FMA enabled, so a product feeding an
// addition inside one OpenFOAM loop is fused. Which product of a sum GCC
// fuses depends on the expression and the loop (see docs/fma-contraction.md);
// the functions here reproduce the fused forms explicitly with fma(), which
// both core builds evaluate as written. The oracle build (--fmad=false)
// fuses nothing else, matching OpenFOAM where it does not contract (field
// algebra evaluates one operation per loop).

#pragma once

#include <cmath>

#include "gpufv/Types.hpp"

namespace gpufv
{
namespace fv
{

// OpenFOAM 13 "small" is the double machine epsilon
constexpr scalar ofSmall = 2.220446049250313080847e-16;

__host__ __device__ inline scalar ofPos0(const scalar s)
{
    return (s >= 0) ? 1 : 0;
}

__host__ __device__ inline scalar ofNeg(const scalar s)
{
    return (s < 0) ? 1 : 0;
}

__host__ __device__ inline int ofSign(const scalar s)
{
    return (s >= 0) ? 1 : -1;
}

__host__ __device__ inline scalar ofMag(const scalar s)
{
    return ::fabs(s);
}

__host__ __device__ inline scalar ofMax(const scalar a, const scalar b)
{
    return (a > b) ? a : b;
}

__host__ __device__ inline scalar ofMin(const scalar a, const scalar b)
{
    return (a < b) ? a : b;
}


//- a/b where a is often a signed zero (bulk cells, zero gradients): for b
//  > 0 and finite, +-0/b is a's zero, so the division is skipped (the same
//  bits; NaN and every other value are divided)
__host__ __device__ inline scalar divSkipZero(const scalar a, const scalar b)
{
    return (a == 0 && b > 0 && b <= 1.7976931348623157e308) ? a : a/b;
}


//- a*b + c with one rounding, where OpenFOAM's compiled code fuses it
__host__ __device__ inline scalar fmaOF(const scalar a, const scalar b, const scalar c)
{
    return ::fma(a, b, c);
}

//- a0*b0 + a1*b1 + a2*b2 with the first product fused:
//  fma(a2, b2, fma(a0, b0, a1*b1)). The form GCC produces for v1 & v2 in
//  loops with indirect addressing (dotInterpolate, linearUpwind, limiters)
//  and for each component of tensor-vector products.
__host__ __device__ inline scalar dot3First(const scalar a0, const scalar a1, const scalar a2, const scalar b0, const scalar b1, const scalar b2)
{
    return ::fma(a2, b2, ::fma(a0, b0, a1*b1));
}

//- v1 & v2 in OpenFOAM's face loops (first product fused)
__host__ __device__ inline scalar dot(const scalar* a, const scalar* b)
{
    return dot3First(a[0], a[1], a[2], b[0], b[1], b[2]);
}

//- v1 & v2 in contiguous field loops (dot of two fields, magSqr):
//  left to right, fma(a2, b2, fma(a1, b1, a0*b0))
__host__ __device__ inline scalar dotSeq(const scalar* a, const scalar* b)
{
    return ::fma(a[2], b[2], ::fma(a[1], b[1], a[0]*b[0]));
}

//- v & T (vector & tensor): result_j = v_x T_xj + v_y T_yj + v_z T_zj
__host__ __device__ inline void dotVT(const scalar* v, const scalar* T, scalar* r)
{
    r[0] = dot3First(v[0], v[1], v[2], T[0], T[3], T[6]);
    r[1] = dot3First(v[0], v[1], v[2], T[1], T[4], T[7]);
    r[2] = dot3First(v[0], v[1], v[2], T[2], T[5], T[8]);
}

//- T & v (tensor & vector): result_i = T_ix v_x + T_iy v_y + T_iz v_z
__host__ __device__ inline void dotTV(const scalar* T, const scalar* v, scalar* r)
{
    r[0] = dot3First(T[0], T[1], T[2], v[0], v[1], v[2]);
    r[1] = dot3First(T[3], T[4], T[5], v[0], v[1], v[2]);
    r[2] = dot3First(T[6], T[7], T[8], v[0], v[1], v[2]);
}

//- Symmetric tensor S = (xx, xy, xz, yy, yz, zz) & v (transform(S, v))
__host__ __device__ inline void dotSymmV(const scalar* S, const scalar* v, scalar* r)
{
    r[0] = dot3First(S[0], S[1], S[2], v[0], v[1], v[2]);
    r[1] = dot3First(S[1], S[3], S[4], v[0], v[1], v[2]);
    r[2] = dot3First(S[2], S[4], S[5], v[0], v[1], v[2]);
}

//- v1 & v2 of a per-patch field operation (pSf & pvf, n & gGrad): the
//  vectorized body fuses left to right; the scalar epilogue (the last
//  element of an odd-sized patch, MeshPtrs::boundaryFaceTail) fuses the
//  first product
__host__ __device__ inline scalar dotPatch(const scalar* a, const scalar* b, const bool tail)
{
    return tail ? dot(a, b) : dotSeq(a, b);
}

//- magSqr(vector) as OpenFOAM's field function computes it
__host__ __device__ inline scalar magSqrV(const scalar* v)
{
    return dotSeq(v, v);
}

//- cmptAv of an N-component value: (v0 + v1 + ...)/N
template<int N>
__host__ __device__ inline scalar cmptAv(const scalar* v)
{
    scalar sum = v[0];
    for (int d = 1; d < N; d++)
    {
        sum += v[d];
    }
    return sum/N;
}

//- cmptMax(cmptMag(v))
template<int N>
__host__ __device__ inline scalar cmptMaxMag(const scalar* v)
{
    scalar m = ofMag(v[0]);
    for (int d = 1; d < N; d++)
    {
        m = ofMax(m, ofMag(v[d]));
    }
    return m;
}

//- cmptMin(v)
template<int N>
__host__ __device__ inline scalar cmptMin(const scalar* v)
{
    scalar m = v[0];
    for (int d = 1; d < N; d++)
    {
        m = ofMin(m, v[d]);
    }
    return m;
}

//- magSqr of a tensor: the squared components summed in order, the first
//  product fused: fma(T8, T8, ... fma(T2, T2, fma(T0, T0, T1*T1)))
__host__ __device__ inline scalar magSqrT(const scalar* T)
{
    scalar ms = ::fma(T[0], T[0], T[1]*T[1]);
    for (int d = 2; d < 9; d++)
    {
        ms = ::fma(T[d], T[d], ms);
    }
    return ms;
}

//- det(T) = xx*yy*zz + xy*yz*zx + xz*yx*zy - xx*yz*zy - xy*yx*zz
//  - xz*yy*zx with each term's last product fused into the running sum
__host__ __device__ inline scalar detT(const scalar* t)
{
    const scalar xx = t[0], xy = t[1], xz = t[2];
    const scalar yx = t[3], yy = t[4], yz = t[5];
    const scalar zx = t[6], zy = t[7], zz = t[8];
    scalar d = ::fma(xx*yy, zz, (xy*yz)*zx);
    d = ::fma(xz*yx, zy, d);
    d = ::fma(-(xx*yz), zy, d);
    d = ::fma(-(xy*yx), zz, d);
    return ::fma(-(xz*yy), zx, d);
}

//- inv(T) = inv(T, det(T)). The cofactors a*b - c*d are evaluated as
//  fma(-c, d, a*b), except zz = xx*yy - yx*xy whose products the compiled
//  OpenFOAM shares with det and does not fuse.
__host__ __device__ inline void invT(const scalar* t, scalar* r)
{
    const scalar xx = t[0], xy = t[1], xz = t[2];
    const scalar yx = t[3], yy = t[4], yz = t[5];
    const scalar zx = t[6], zy = t[7], zz = t[8];
    const scalar dett = detT(t);

    r[0] = ::fma(-zy, yz, yy*zz)/dett;
    r[1] = ::fma(-xy, zz, xz*zy)/dett;
    r[2] = ::fma(-xz, yy, xy*yz)/dett;

    r[3] = ::fma(-yx, zz, zx*yz)/dett;
    r[4] = ::fma(-xz, zx, xx*zz)/dett;
    r[5] = ::fma(-xx, yz, yx*xz)/dett;

    r[6] = ::fma(-yy, zx, yx*zy)/dett;
    r[7] = ::fma(-xx, zy, xy*zx)/dett;
    r[8] = (xx*yy - yx*xy)/dett;
}

} // namespace fv
} // namespace gpufv
