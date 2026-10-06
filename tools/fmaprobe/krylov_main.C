// Emulations for krylov_of.C (compiled with -ffp-contract=off: only explicit
// std::fma calls fuse)

#include "scalarField.H"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace Foam;

double ofSumProd(const scalarField&, const scalarField&);
double ofSumSqr(const scalarField&);
double ofSumMag(const scalarField&);
double ofSum(const scalarField&);
void ofBiCGStabP(double*, const double*, const double*, double, double, int);
void ofBiCGStabS(double*, const double*, const double*, double, int);
void ofBiCGStabPsiS(double*, const double*, double, int);
void ofBiCGStabUpdate
(
    double*, double*, const double*, const double*, const double*,
    const double*, double, double, int
);
void ofPCGP(double*, const double*, double, int);
void ofPCGUpdate(double*, double*, const double*, const double*, double, int);
void ofResidual
(
    double*, const double*, const double*, const double*, const int*,
    const int*, const double*, const double*, int, int
);
void ofDILU
(
    double*, const double*, const double*, const int*, const int*,
    const double*, const double*, int, int
);

static bool same(double a, double b)
{
    return a == b || (std::isnan(a) && std::isnan(b));
}

int main()
{
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> U(-1.0, 1.0);

    // Odd sizes exercise the vectorized body and the scalar epilogue
    for (const int n : {1003, 40001})
    {
        std::printf("n = %d\n", n);
        scalarField a(n), b(n);
        for (int i = 0; i < n; i++)
        {
            a[i] = U(rng);
            b[i] = U(rng);
        }

        // Reductions
        {
            double sF = 0, sN = 0;
            for (int i = 0; i < n; i++)
            {
                sF = std::fma(a[i], b[i], sF);
                volatile double p = a[i]*b[i];
                sN += p;
            }
            const double r = ofSumProd(a, b);
            std::printf
            (
                "  sumProd: sequential fma %s, sequential unfused %s\n",
                same(r, sF) ? "MATCH" : "differs",
                same(r, sN) ? "MATCH" : "differs"
            );
        }
        {
            double sF = 0, sN = 0;
            for (int i = 0; i < n; i++)
            {
                sF = std::fma(a[i], a[i], sF);
                volatile double p = a[i]*a[i];
                sN += p;
            }
            const double r = ofSumSqr(a);
            std::printf
            (
                "  sumSqr: sequential fma %s, sequential unfused %s\n",
                same(r, sF) ? "MATCH" : "differs",
                same(r, sN) ? "MATCH" : "differs"
            );
        }
        {
            double s = 0, sm = 0;
            for (int i = 0; i < n; i++)
            {
                s += a[i];
                sm += std::abs(a[i]);
            }
            std::printf
            (
                "  sum: sequential %s; sumMag: sequential %s\n",
                same(ofSum(a), s) ? "MATCH" : "differs",
                same(ofSumMag(a), sm) ? "MATCH" : "differs"
            );
        }

        std::vector<double> p(n), r(n), y(n), z(n), s(n), t(n), psi(n);
        for (int i = 0; i < n; i++)
        {
            p[i] = U(rng); r[i] = U(rng); y[i] = U(rng); z[i] = U(rng);
            s[i] = U(rng); t[i] = U(rng); psi[i] = U(rng);
        }
        const double alpha = 0.7312, beta = -0.4127, omega = 1.3391;

        // pA = rA + beta*(pA - omega*AyA)
        {
            std::vector<double> out(p);
            ofBiCGStabP(out.data(), r.data(), y.data(), beta, omega, n);
            long m1 = 0, m2 = 0, m3 = 0;
            for (int i = 0; i < n; i++)
            {
                m1 += !same(out[i], std::fma(beta, std::fma(-omega, y[i], p[i]), r[i]));
                volatile double q = omega*y[i];
                m2 += !same(out[i], std::fma(beta, p[i] - q, r[i]));
                volatile double q2 = beta*(p[i] - q);
                m3 += !same(out[i], r[i] + q2);
            }
            std::printf
            (
                "  BiCGStab pA: fma(beta, fma(-omega, AyA, pA), rA) %ld,"
                " fma(beta, pA - omega*AyA, rA) %ld, none %ld\n", m1, m2, m3
            );
        }

        // sA = rA - alpha*AyA
        {
            std::vector<double> out(n);
            ofBiCGStabS(out.data(), r.data(), y.data(), alpha, n);
            long m1 = 0, m2 = 0;
            for (int i = 0; i < n; i++)
            {
                m1 += !same(out[i], std::fma(-alpha, y[i], r[i]));
                volatile double q = alpha*y[i];
                m2 += !same(out[i], r[i] - q);
            }
            std::printf("  BiCGStab sA: fma(-alpha, AyA, rA) %ld, none %ld\n", m1, m2);
        }

        // psi += alpha*yA
        {
            std::vector<double> out(psi);
            ofBiCGStabPsiS(out.data(), y.data(), alpha, n);
            long m1 = 0, m2 = 0;
            for (int i = 0; i < n; i++)
            {
                m1 += !same(out[i], std::fma(alpha, y[i], psi[i]));
                volatile double q = alpha*y[i];
                m2 += !same(out[i], psi[i] + q);
            }
            std::printf("  BiCGStab psi (sA converged): fma %ld, none %ld\n", m1, m2);
        }

        // psi += alpha*yA + omega*zA; rA = sA - omega*tA
        {
            std::vector<double> po(psi), ro(n);
            ofBiCGStabUpdate
            (
                po.data(), ro.data(), y.data(), z.data(), s.data(), t.data(),
                alpha, omega, n
            );
            long m1 = 0, m2 = 0, m3 = 0, m4 = 0, mr1 = 0, mr2 = 0;
            for (int i = 0; i < n; i++)
            {
                volatile double ay = alpha*y[i], oz = omega*z[i];
                m1 += !same(po[i], psi[i] + std::fma(alpha, y[i], oz));
                m2 += !same(po[i], psi[i] + std::fma(omega, z[i], ay));
                m3 += !same(po[i], std::fma(omega, z[i], std::fma(alpha, y[i], psi[i])));
                volatile double sum = ay + oz;
                m4 += !same(po[i], psi[i] + sum);
                mr1 += !same(ro[i], std::fma(-omega, t[i], s[i]));
                volatile double ot = omega*t[i];
                mr2 += !same(ro[i], s[i] - ot);
            }
            std::printf
            (
                "  BiCGStab psi: psi + fma(alpha, yA, omega*zA) %ld,"
                " psi + fma(omega, zA, alpha*yA) %ld, chained %ld, none %ld\n",
                m1, m2, m3, m4
            );
            std::printf
            (
                "  BiCGStab rA: fma(-omega, tA, sA) %ld, none %ld\n", mr1, mr2
            );
        }

        // PCG
        {
            std::vector<double> out(p);
            ofPCGP(out.data(), y.data(), beta, n);
            long m1 = 0, m2 = 0;
            for (int i = 0; i < n; i++)
            {
                m1 += !same(out[i], std::fma(beta, p[i], y[i]));
                volatile double q = beta*p[i];
                m2 += !same(out[i], y[i] + q);
            }
            std::printf("  PCG pA: fma(beta, pA, wA) %ld, none %ld\n", m1, m2);
        }
        {
            std::vector<double> po(psi), ro(r);
            ofPCGUpdate(po.data(), ro.data(), p.data(), y.data(), alpha, n);
            long m1 = 0, m2 = 0, mr1 = 0, mr2 = 0;
            for (int i = 0; i < n; i++)
            {
                m1 += !same(po[i], std::fma(alpha, p[i], psi[i]));
                volatile double q = alpha*p[i];
                m2 += !same(po[i], psi[i] + q);
                mr1 += !same(ro[i], std::fma(-alpha, y[i], r[i]));
                volatile double q2 = alpha*y[i];
                mr2 += !same(ro[i], r[i] - q2);
            }
            std::printf
            (
                "  PCG psi: fma %ld, none %ld; rA: fma(-alpha, wA, rA) %ld,"
                " none %ld\n", m1, m2, mr1, mr2
            );
        }
    }

    // Short sums, where the rounding of each product is visible in the sum
    // (in long sums of positive terms it rarely is)
    for (const int n : {3, 8, 13})
    {
        long pF = 0, pN = 0, qF = 0, qN = 0;
        const int trials = 20000;
        for (int k = 0; k < trials; k++)
        {
            scalarField a(n), b(n);
            for (int i = 0; i < n; i++)
            {
                a[i] = U(rng);
                b[i] = U(rng);
            }
            double sF = 0, sN = 0, tF = 0, tN = 0;
            for (int i = 0; i < n; i++)
            {
                sF = std::fma(a[i], b[i], sF);
                volatile double p = a[i]*b[i];
                sN += p;
                tF = std::fma(a[i], a[i], tF);
                volatile double q = a[i]*a[i];
                tN += q;
            }
            const double rp = ofSumProd(a, b);
            const double rq = ofSumSqr(a);
            pF += !same(rp, sF);
            pN += !same(rp, sN);
            qF += !same(rq, tF);
            qN += !same(rq, tN);
        }
        std::printf
        (
            "short sums n = %d: sumProd fma %ld none %ld; sumSqr fma %ld"
            " none %ld (of %d)\n", n, pF, pN, qF, qN, trials
        );
    }

    // lduMatrix::residual and DILU on a random upper-triangular addressing
    {
        const int nc = 30001, nf = 90000;
        std::uniform_int_distribution<int> ci(0, nc - 1);
        std::vector<int> l(nf), u(nf);
        for (int f = 0; f < nf; f++)
        {
            int a = ci(rng), b = ci(rng);
            while (b == a) b = ci(rng);
            l[f] = std::min(a, b);
            u[f] = std::max(a, b);
        }
        // Upper-triangular order: by l, then u
        std::vector<int> order(nf);
        for (int f = 0; f < nf; f++) order[f] = f;
        std::sort
        (
            order.begin(), order.end(),
            [&](int x, int y) { return l[x] != l[y] ? l[x] < l[y] : u[x] < u[y]; }
        );
        std::vector<int> L(nf), Uu(nf);
        for (int f = 0; f < nf; f++) { L[f] = l[order[f]]; Uu[f] = u[order[f]]; }

        std::vector<double> diag(nc), src(nc), x(nc), lo(nf), up(nf), rD(nc);
        for (int i = 0; i < nc; i++)
        {
            diag[i] = 4 + U(rng); src[i] = U(rng); x[i] = U(rng);
            rD[i] = 1/(3 + U(rng));
        }
        for (int f = 0; f < nf; f++) { lo[f] = U(rng); up[f] = U(rng); }

        std::vector<double> res(nc);
        ofResidual
        (
            res.data(), x.data(), diag.data(), src.data(), Uu.data(), L.data(),
            up.data(), lo.data(), nc, nf
        );
        std::vector<double> rF(nc), rN(nc);
        for (int i = 0; i < nc; i++)
        {
            rF[i] = std::fma(-diag[i], x[i], src[i]);
            volatile double q = diag[i]*x[i];
            rN[i] = src[i] - q;
        }
        for (int f = 0; f < nf; f++)
        {
            rF[Uu[f]] = std::fma(-lo[f], x[L[f]], rF[Uu[f]]);
            rF[L[f]] = std::fma(-up[f], x[Uu[f]], rF[L[f]]);
            volatile double q1 = lo[f]*x[L[f]];
            rN[Uu[f]] = rN[Uu[f]] - q1;
            volatile double q2 = up[f]*x[Uu[f]];
            rN[L[f]] = rN[L[f]] - q2;
        }
        long mF = 0, mN = 0;
        for (int i = 0; i < nc; i++)
        {
            mF += !same(res[i], rF[i]);
            mN += !same(res[i], rN[i]);
        }
        std::printf("residual: all fused %ld, none %ld (of %d)\n", mF, mN, nc);

        // DILU forward/backward (face order, no losort: the forward loop
        // form is what matters)
        std::vector<double> w(nc);
        ofDILU
        (
            w.data(), src.data(), rD.data(), Uu.data(), L.data(), up.data(),
            lo.data(), nc, nf
        );
        std::vector<double> wF(nc), wN(nc);
        for (int i = 0; i < nc; i++)
        {
            wF[i] = rD[i]*src[i];
            wN[i] = wF[i];
        }
        for (int f = 0; f < nf; f++)
        {
            wF[Uu[f]] = std::fma(-(rD[Uu[f]]*lo[f]), wF[L[f]], wF[Uu[f]]);
            volatile double q = rD[Uu[f]]*lo[f]*wN[L[f]];
            wN[Uu[f]] = wN[Uu[f]] - q;
        }
        for (int f = nf - 1; f >= 0; f--)
        {
            wF[L[f]] = std::fma(-(rD[L[f]]*up[f]), wF[Uu[f]], wF[L[f]]);
            volatile double q = rD[L[f]]*up[f]*wN[Uu[f]];
            wN[L[f]] = wN[L[f]] - q;
        }
        mF = 0; mN = 0;
        for (int i = 0; i < nc; i++)
        {
            mF += !same(w[i], wF[i]);
            mN += !same(w[i], wN[i]);
        }
        std::printf
        (
            "DILU sweeps: fma(-(rD*coeff), w, w) %ld, none %ld (of %d)\n",
            mF, mN, nc
        );
    }

    return 0;
}
