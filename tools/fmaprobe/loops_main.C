// Emulations for loops_of.C (compiled with -ffp-contract=off: only explicit
// std::fma calls fuse)

#include "tensor.H"
#include "vector.H"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace Foam;

void ofInterpS(const double*, const double*, const int*, const int*, double*, int);
void ofInterpV(const double*, const vector*, const int*, const int*, vector*, int);
void ofInv(const tensor*, tensor*, int);
void ofTensorDotV(const tensor*, const vector*, vector*, int);
void ofMagSqrV(const vector*, double*, int);

static bool same(double a, double b)
{
    return a == b || (std::isnan(a) && std::isnan(b));
}

int main()
{
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    const int nc = 50000, nf = 120000;

    std::vector<int> P(nf), N(nf);
    std::uniform_int_distribution<int> ci(0, nc - 1);
    for (int f = 0; f < nf; f++) { P[f] = ci(rng); N[f] = ci(rng); }
    std::vector<double> s(nc), w(nf), r(nf);
    std::vector<vector> v(nc), vr(nf);
    std::vector<tensor> t(nc), tr(nc);
    for (int c = 0; c < nc; c++)
    {
        s[c] = U(rng);
        v[c] = vector(U(rng), U(rng), U(rng));
        for (int k = 0; k < 9; k++) t[c][k] = U(rng) + (k%4 == 0 ? 2 : 0);
    }
    for (int f = 0; f < nf; f++) w[f] = 0.5 + 0.45*U(rng);

    ofInterpS(w.data(), s.data(), P.data(), N.data(), r.data(), nf);
    long mF = 0, mN = 0;
    for (int f = 0; f < nf; f++)
    {
        mF += !same(r[f], std::fma(w[f], s[P[f]] - s[N[f]], s[N[f]]));
        mN += !same(r[f], w[f]*(s[P[f]] - s[N[f]]) + s[N[f]]);
    }
    std::printf("interpolate scalar: fma %ld, none %ld (of %d)\n", mF, mN, nf);

    ofInterpV(w.data(), v.data(), P.data(), N.data(), vr.data(), nf);
    mF = 0; mN = 0;
    for (int f = 0; f < nf; f++) for (int d = 0; d < 3; d++)
    {
        mF += !same(vr[f][d], std::fma(w[f], v[P[f]][d] - v[N[f]][d], v[N[f]][d]));
        mN += !same(vr[f][d], w[f]*(v[P[f]][d] - v[N[f]][d]) + v[N[f]][d]);
    }
    std::printf("interpolate vector: fma %ld, none %ld (of %d)\n", mF, mN, 3*nf);

    ofMagSqrV(v.data(), r.data(), nc);
    long mA = 0, mB = 0; mN = 0;
    for (int c = 0; c < nc; c++)
    {
        const double* x = v[c].v_;
        mA += !same(r[c], std::fma(x[2], x[2], std::fma(x[0], x[0], x[1]*x[1])));
        mB += !same(r[c], std::fma(x[2], x[2], std::fma(x[1], x[1], x[0]*x[0])));
        mN += !same(r[c], x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
    }
    std::printf("magSqr(vector): A %ld, B %ld, none %ld (of %d)\n", mA, mB, mN, nc);

    ofTensorDotV(t.data(), v.data(), vr.data(), nc);
    mA = 0; mB = 0; mN = 0;
    for (int c = 0; c < nc; c++) for (int j = 0; j < 3; j++)
    {
        const double* a = &t[c][3*j]; const double* b = v[c].v_;
        mA += !same(vr[c][j], std::fma(a[2], b[2], std::fma(a[0], b[0], a[1]*b[1])));
        mB += !same(vr[c][j], std::fma(a[2], b[2], std::fma(a[1], b[1], a[0]*b[0])));
        mN += !same(vr[c][j], a[0]*b[0] + a[1]*b[1] + a[2]*b[2]);
    }
    std::printf("tensor & vector: A %ld, B %ld, none %ld (of %d)\n", mA, mB, mN, 3*nc);

    // inv: det chain (first product of each term fused) and cofactors
    ofInv(t.data(), tr.data(), nc);
    static const int cf[9][4] =
    {
        {4,8,7,5}, {2,7,1,8}, {1,5,2,4},
        {6,5,3,8}, {0,8,2,6}, {3,2,0,5},
        {3,7,4,6}, {1,6,0,7}, {0,4,3,1}
    };
    long m1[9] = {}, m2[9] = {}, m3[9] = {}, dMiss = 0;
    for (int c = 0; c < nc; c++)
    {
        const double* x = t[c].v_;
        const double xx=x[0],xy=x[1],xz=x[2],yx=x[3],yy=x[4],yz=x[5],zx=x[6],zy=x[7],zz=x[8];
        double dt = std::fma(xx*yy, zz, (xy*yz)*zx);
        dt = std::fma(xz*yx, zy, dt); dt = std::fma(-(xx*yz), zy, dt);
        dt = std::fma(-(xy*yx), zz, dt); dt = std::fma(-(xz*yy), zx, dt);
        dMiss += !same(det(t[c]), dt);
        for (int k = 0; k < 9; k++)
        {
            const double a = x[cf[k][0]], b = x[cf[k][1]], e = x[cf[k][2]], d = x[cf[k][3]];
            m1[k] += !same(tr[c][k], std::fma(a, b, -(e*d))/dt);
            m2[k] += !same(tr[c][k], std::fma(-e, d, a*b)/dt);
            m3[k] += !same(tr[c][k], (a*b - e*d)/dt);
        }
    }
    std::printf("det (in main, no contraction except fma calls) chain mismatch vs OpenFOAM inline det: %ld\n", dMiss);
    for (int k = 0; k < 9; k++)
        std::printf("inv[%d]: fma(a,b,-cd) %ld  fma(-c,d,ab) %ld  none %ld  (of %d)\n", k, m1[k], m2[k], m3[k], nc);
    return 0;
}
