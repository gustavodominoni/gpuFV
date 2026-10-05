// Emulations for fields_of.C (compiled with -ffp-contract=off)

#include "tensorField.H"
#include "symmTensorField.H"
#include "vectorField.H"

#include <cmath>
#include <cstdio>
#include <random>

using namespace Foam;

scalarField ofDotVV(const vectorField&, const vectorField&);
scalarField ofMagSqrV(const vectorField&);
vectorField ofDotTV(const tensorField&, const vectorField&);
vectorField ofDotVT(const vectorField&, const tensorField&);
vectorField ofTrSV(const symmTensorField&, const vectorField&);
vectorField ofTrTV(const tensor&, const vectorField&);
tensorField ofTrST(const symmTensorField&, const tensorField&);
tensorField ofTrTT(const tensor&, const tensorField&);
symmTensorField ofRot(const vectorField&);

static bool same(double a, double b)
{
    return a == b || (std::isnan(a) && std::isnan(b));
}

static double d3(int k, double a0, double a1, double a2, double b0, double b1, double b2)
{
    switch (k)
    {
        case 0: return std::fma(a2, b2, std::fma(a0, b0, a1*b1));
        case 1: return std::fma(a2, b2, std::fma(a1, b1, a0*b0));
        default: return a0*b0 + a1*b1 + a2*b2;
    }
}
static const char* nm[3] = {"A", "B", "N"};

static void line3(const char* what, const long* m, long n)
{
    std::printf("%-28s A %7ld  B %7ld  N %7ld   (of %ld)\n", what, m[0], m[1], m[2], n);
}

int main()
{
    std::mt19937_64 rng(9);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    const label n = 40000;

    vectorField v(n), v2(n), nh(n);
    tensorField t(n);
    for (label i = 0; i < n; i++)
    {
        v[i] = vector(U(rng), U(rng), U(rng));
        v2[i] = vector(U(rng), U(rng), U(rng));
        vector x(U(rng), U(rng), U(rng)); nh[i] = x/mag(x);
        for (direction k = 0; k < 9; k++) t[i][k] = U(rng);
    }

    {
        const scalarField r(ofDotVV(v, v2));
        long m[3] = {};
        for (label i = 0; i < n; i++) for (int k = 0; k < 3; k++)
            m[k] += !same(r[i], d3(k, v[i].x(), v[i].y(), v[i].z(), v2[i].x(), v2[i].y(), v2[i].z()));
        line3("field v & v", m, n);
    }
    {
        const scalarField r(ofMagSqrV(v));
        long m[3] = {};
        for (label i = 0; i < n; i++) for (int k = 0; k < 3; k++)
            m[k] += !same(r[i], d3(k, v[i].x(), v[i].y(), v[i].z(), v[i].x(), v[i].y(), v[i].z()));
        line3("field magSqr(v)", m, n);
    }
    {
        const vectorField r(ofDotTV(t, v));
        long m[3] = {};
        for (label i = 0; i < n; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++)
            m[k] += !same(r[i][j], d3(k, t[i][3*j], t[i][3*j+1], t[i][3*j+2], v[i].x(), v[i].y(), v[i].z()));
        line3("field T & v", m, 3*n);
    }
    {
        const vectorField r(ofDotVT(v, t));
        long m[3] = {};
        for (label i = 0; i < n; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++)
            m[k] += !same(r[i][j], d3(k, v[i].x(), v[i].y(), v[i].z(), t[i][j], t[i][3+j], t[i][6+j]));
        line3("field v & T", m, 3*n);
    }

    // Rotations: per face (symmetry) and a single one (symmetryPlane)
    const symmTensorField S(ofRot(nh));
    {
        // check I - 2.0*sqr(nHat) itself (field operations, no fusion expected)
        long mr = 0;
        for (label i = 0; i < n; i++)
        {
            const vector& x = nh[i];
            const double e[6] =
            {
                1.0 - 2.0*(x.x()*x.x()), -(2.0*(x.x()*x.y())), -(2.0*(x.x()*x.z())),
                1.0 - 2.0*(x.y()*x.y()), -(2.0*(x.y()*x.z())), 1.0 - 2.0*(x.z()*x.z())
            };
            for (int k = 0; k < 6; k++) mr += !same(S[i][k], e[k]);
        }
        std::printf("%-28s %7ld differ (of %ld)\n", "I - 2.0*sqr(nHat) unfused", mr, 6*n);
    }
    const vector n0 = vector(0.3, -0.8, 0.4)/mag(vector(0.3, -0.8, 0.4));
    const tensor R0(tensor(I) - 2.0*tensor(sqr(n0)));

    auto rowsS = [&](label i, double* R)
    {
        const symmTensor& s = S[i];
        const double r[9] = {s.xx(), s.xy(), s.xz(), s.xy(), s.yy(), s.yz(), s.xz(), s.yz(), s.zz()};
        for (int k = 0; k < 9; k++) R[k] = r[k];
    };
    auto rowsT = [&](label, double* R) { for (int k = 0; k < 9; k++) R[k] = R0[k]; };

    auto vecProbe = [&](const char* what, const vectorField& r, auto rows)
    {
        long m[3] = {};
        for (label i = 0; i < n; i++)
        {
            double R[9]; rows(i, R);
            for (int a = 0; a < 3; a++) for (int k = 0; k < 3; k++)
                m[k] += !same(r[i][a], d3(k, R[3*a], R[3*a+1], R[3*a+2], v[i].x(), v[i].y(), v[i].z()));
        }
        line3(what, m, 3*n);
    };
    vecProbe("transform(symmField, v)", ofTrSV(S, v), rowsS);
    vecProbe("transform(tensor, v)", ofTrTV(R0, v), rowsT);

    auto tenProbe = [&](const char* what, const tensorField& rt, auto rows)
    {
        long m[3][3][9] = {};
        for (label i = 0; i < n; i++)
        {
            double R[9]; rows(i, R);
            const double* T = t[i].v_;
            for (int ki = 0; ki < 3; ki++)
            {
                double P[9];
                for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++)
                    P[3*a + c] = d3(ki, R[3*a], R[3*a+1], R[3*a+2], T[c], T[3+c], T[6+c]);
                for (int ko = 0; ko < 3; ko++)
                    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++)
                        m[ki][ko][3*a + b] +=
                            !same(rt[i][3*a + b], d3(ko, P[3*a], P[3*a+1], P[3*a+2], R[3*b], R[3*b+1], R[3*b+2]));
            }
        }
        for (int c = 0; c < 9; c++)
        {
            std::printf("%-24s [%d]:", what, c);
            for (int ki = 0; ki < 3; ki++) for (int ko = 0; ko < 3; ko++)
                std::printf(" %s%s=%ld", nm[ki], nm[ko], m[ki][ko][c]);
            std::printf("\n");
        }
    };
    tenProbe("transform(symmField, T)", ofTrST(S, t), rowsS);
    tenProbe("transform(tensor, T)", ofTrTT(R0, t), rowsT);
    return 0;
}
