// OpenFOAM field functions instantiated with the package's flags
// (g++ -O3 -march=x86-64-v3): the same template code OpenFOAM's libraries
// instantiate wherever they use these operations.

#include "tensorField.H"
#include "symmTensorField.H"
#include "vectorField.H"
#include "transformField.H"

using namespace Foam;

// symmTransformField's templates (included by transformField.H in OF-13
// only through symmTransformField.H in some versions)
#include "symmTransformField.H"

scalarField ofDotVV(const vectorField& a, const vectorField& b) { return a & b; }
scalarField ofMagSqrV(const vectorField& a) { return magSqr(a); }
vectorField ofDotTV(const tensorField& t, const vectorField& v) { return t & v; }
vectorField ofDotVT(const vectorField& v, const tensorField& t) { return v & t; }
vectorField ofTrSV(const symmTensorField& s, const vectorField& v) { return transform(s, v); }
vectorField ofTrTV(const tensor& t, const vectorField& v) { return transform(t, v); }
tensorField ofTrST(const symmTensorField& s, const tensorField& t) { return transform(s, t); }
tensorField ofTrTT(const tensor& r, const tensorField& t) { return transform(r, t); }
symmTensorField ofRot(const vectorField& nHat) { return symmTensorField(I - 2.0*sqr(nHat)); }
