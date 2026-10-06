// The loops and reductions of OpenFOAM's Krylov solvers (PBiCGStab.C,
// PCG.C, lduMatrixATmul.C, FieldFunctions.C), compiled like the OpenFOAM 13
// package (g++ -O3 -march=x86-64-v3, default FP contraction).

#include "scalarField.H"

using namespace Foam;

double ofSumProd(const scalarField& a, const scalarField& b)
{
    return sumProd(a, b);
}

double ofSumSqr(const scalarField& a)
{
    return sumSqr(a);
}

double ofSumMag(const scalarField& a)
{
    return sumMag(a);
}

double ofSum(const scalarField& a)
{
    return sum(a);
}

// PBiCGStab: pA = rA + beta*(pA - omega*AyA)
void ofBiCGStabP
(
    double* __restrict__ pAPtr,
    const double* __restrict__ rAPtr,
    const double* __restrict__ AyAPtr,
    const double beta,
    const double omega,
    const int nCells
)
{
    for (int cell=0; cell<nCells; cell++)
    {
        pAPtr[cell] =
            rAPtr[cell] + beta*(pAPtr[cell] - omega*AyAPtr[cell]);
    }
}

// PBiCGStab: sA = rA - alpha*AyA
void ofBiCGStabS
(
    double* __restrict__ sAPtr,
    const double* __restrict__ rAPtr,
    const double* __restrict__ AyAPtr,
    const double alpha,
    const int nCells
)
{
    for (int cell=0; cell<nCells; cell++)
    {
        sAPtr[cell] = rAPtr[cell] - alpha*AyAPtr[cell];
    }
}

// PBiCGStab: converged on sA: psi += alpha*yA
void ofBiCGStabPsiS
(
    double* __restrict__ psiPtr,
    const double* __restrict__ yAPtr,
    const double alpha,
    const int nCells
)
{
    for (int cell=0; cell<nCells; cell++)
    {
        psiPtr[cell] += alpha*yAPtr[cell];
    }
}

// PBiCGStab: psi += alpha*yA + omega*zA; rA = sA - omega*tA
void ofBiCGStabUpdate
(
    double* __restrict__ psiPtr,
    double* __restrict__ rAPtr,
    const double* __restrict__ yAPtr,
    const double* __restrict__ zAPtr,
    const double* __restrict__ sAPtr,
    const double* __restrict__ tAPtr,
    const double alpha,
    const double omega,
    const int nCells
)
{
    for (int cell=0; cell<nCells; cell++)
    {
        psiPtr[cell] += alpha*yAPtr[cell] + omega*zAPtr[cell];
        rAPtr[cell] = sAPtr[cell] - omega*tAPtr[cell];
    }
}

// PCG: pA = wA + beta*pA
void ofPCGP
(
    double* __restrict__ pAPtr,
    const double* __restrict__ wAPtr,
    const double beta,
    const int nCells
)
{
    for (int cell=0; cell<nCells; cell++)
    {
        pAPtr[cell] = wAPtr[cell] + beta*pAPtr[cell];
    }
}

// PCG: psi += alpha*pA; rA -= alpha*wA
void ofPCGUpdate
(
    double* __restrict__ psiPtr,
    double* __restrict__ rAPtr,
    const double* __restrict__ pAPtr,
    const double* __restrict__ wAPtr,
    const double alpha,
    const int nCells
)
{
    for (int cell=0; cell<nCells; cell++)
    {
        psiPtr[cell] += alpha*pAPtr[cell];
        rAPtr[cell] -= alpha*wAPtr[cell];
    }
}

// lduMatrix::residual: rA = source - diag*psi; then per face
// rA[u] -= lower*psi[l], rA[l] -= upper*psi[u]
void ofResidual
(
    double* __restrict__ rAPtr,
    const double* const __restrict__ psiPtr,
    const double* const __restrict__ diagPtr,
    const double* const __restrict__ sourcePtr,
    const int* const __restrict__ uPtr,
    const int* const __restrict__ lPtr,
    const double* const __restrict__ upperPtr,
    const double* const __restrict__ lowerPtr,
    const int nCells,
    const int nFaces
)
{
    for (int cell=0; cell<nCells; cell++)
    {
        rAPtr[cell] = sourcePtr[cell] - diagPtr[cell]*psiPtr[cell];
    }

    for (int face=0; face<nFaces; face++)
    {
        rAPtr[uPtr[face]] -= lowerPtr[face]*psiPtr[lPtr[face]];
        rAPtr[lPtr[face]] -= upperPtr[face]*psiPtr[uPtr[face]];
    }
}

// DILU: rD[u] -= upper*lower/rD[l]; forward wA[u] -= rD[u]*lower*wA[l];
// backward wA[l] -= rD[l]*upper*wA[u]
void ofDILU
(
    double* __restrict__ wAPtr,
    const double* __restrict__ rAPtr,
    const double* __restrict__ rDPtr,
    const int* const __restrict__ uPtr,
    const int* const __restrict__ lPtr,
    const double* const __restrict__ upperPtr,
    const double* const __restrict__ lowerPtr,
    const int nCells,
    const int nFaces
)
{
    for (int cell=0; cell<nCells; cell++)
    {
        wAPtr[cell] = rDPtr[cell]*rAPtr[cell];
    }
    for (int face=0; face<nFaces; face++)
    {
        wAPtr[uPtr[face]] -= rDPtr[uPtr[face]]*lowerPtr[face]*wAPtr[lPtr[face]];
    }
    for (int face=nFaces-1; face>=0; face--)
    {
        wAPtr[lPtr[face]] -= rDPtr[lPtr[face]]*upperPtr[face]*wAPtr[uPtr[face]];
    }
}
