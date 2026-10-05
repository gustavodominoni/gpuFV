// OpenFOAM-shaped loops, compiled like the OpenFOAM 13 package
// (g++ -O3 -march=x86-64-v3, default FP contraction).

#include "tensor.H"
#include "vector.H"

using namespace Foam;

void ofInterpS(const double* w, const double* vf, const int* P, const int* N, double* r, int n)
{
    for (int fi = 0; fi < n; fi++)
        r[fi] = w[fi]*(vf[P[fi]] - vf[N[fi]]) + vf[N[fi]];
}

void ofInterpV(const double* w, const vector* vf, const int* P, const int* N, vector* r, int n)
{
    for (int fi = 0; fi < n; fi++)
        r[fi] = w[fi]*(vf[P[fi]] - vf[N[fi]]) + vf[N[fi]];
}

void ofInv(const tensor* t, tensor* r, int n)
{
    for (int i = 0; i < n; i++) r[i] = inv(t[i]);
}

void ofTensorDotV(const tensor* t, const vector* v, vector* r, int n)
{
    for (int i = 0; i < n; i++) r[i] = t[i] & v[i];
}

void ofMagSqrV(const vector* v, double* r, int n)
{
    for (int i = 0; i < n; i++) r[i] = magSqr(v[i]);
}
