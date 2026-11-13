// Engine operators: OpenFOAM fvc/fvm calls on the engine's fields, and the
// registry of fvMatrix objects.
//
// Scheme lookup names, old-time rules and boundary updates follow
// OpenFOAM-13 (fvc*.C, fvm*.C, fvMatrix.C); the numerics are in fv/.

#include "EngineImpl.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "linsolve/Solvers.hpp"

namespace gpufv
{
namespace detail
{

namespace
{

std::string str(const char* s)
{
    return s ? s : "";
}


FieldKind surfaceKindOf(const int nCmpt, const char* what)
{
    switch (nCmpt)
    {
        case 1: return FieldKind::surfaceScalar;
        case 3: return FieldKind::surfaceVector;
        default:
            throw Error
            (
                ErrorCode::unsupported,
                std::string(what) + ": surface fields with "
              + std::to_string(nCmpt) + " components are not supported"
            );
    }
}


FieldKind volKindOf(const int nCmpt, const char* what)
{
    switch (nCmpt)
    {
        case 1: return FieldKind::volScalar;
        case 3: return FieldKind::volVector;
        case 9: return FieldKind::volTensor;
        default:
            throw Error
            (
                ErrorCode::unsupported,
                std::string(what) + ": vol fields with "
              + std::to_string(nCmpt) + " components are not supported"
            );
    }
}


void requireKind
(
    const Field& f,
    std::initializer_list<FieldKind> kinds,
    const char* what
)
{
    for (const FieldKind k : kinds)
    {
        if (f.kind == k)
        {
            return;
        }
    }
    throw Error
    (
        ErrorCode::invalidArgument,
        std::string(what) + ": field " + f.name
      + " is not of a supported type for this operator"
    );
}


std::vector<scalar> downloadDevice
(
    const scalar* d,
    const std::size_t n
)
{
    std::vector<scalar> h(n);
    if (n)
    {
        GPUFV_CUDA_CHECK
        (
            cudaMemcpy(h.data(), d, n*sizeof(scalar), cudaMemcpyDeviceToHost)
        );
    }
    return h;
}

} // namespace


// * * * * * * * * * * * * * * * * * Helpers  * * * * * * * * * * * * * * * //

fv::VolIn EngineImpl::volIn(const Field& f, const bool withBcFlux) const
{
    if (!f.isVol())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            f.name + " is not a vol field"
        );
    }

    fv::VolIn v;
    v.in = f.internal.data();
    v.bnd = f.boundary.data();
    v.nCmpt = f.nCmpt;

    const scalar* phiB = nullptr;
    if (f.bcs->needsPhi())
    {
        const Field* phi = lookup(f.bcs->phiName());
        if (phi && phi->kind == FieldKind::surfaceScalar)
        {
            phiB = phi->boundary.data();
        }
        else if (withBcFlux)
        {
            throw Error
            (
                ErrorCode::notFound,
                "the boundary conditions of " + f.name + " need the flux "
              + f.bcs->phiName() + ", which is not a surface scalar field"
                " of the engine"
            );
        }
    }
    v.bc = f.bcs->ptrs(phiB);
    return v;
}


fv::SurfIn EngineImpl::surfIn(const Field& f) const
{
    if (f.isVol())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            f.name + " is not a surface field"
        );
    }
    fv::SurfIn s;
    s.in = f.internal.data();
    s.bnd = f.boundary.data();
    s.nCmpt = f.nCmpt;
    return s;
}


fv::VolOut EngineImpl::volOut(Field& f)
{
    fv::VolOut v;
    v.in = f.internal.data();
    v.bnd = f.boundary.data();
    return v;
}


fv::SurfOut EngineImpl::surfOut(Field& f)
{
    fv::SurfOut s;
    s.in = f.internal.data();
    s.bnd = f.boundary.data();
    return s;
}


int EngineImpl::resultField
(
    const char* name,
    const FieldKind kind,
    std::initializer_list<const Field*> inputs
)
{
    const DeviceBucketScope bucketScope(DeviceBucket::fields);
    const std::string n = str(name);
    if (n.empty())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "operator call without a result field name"
        );
    }

    const int existing = findField(n.c_str());
    if (existing >= 0)
    {
        Field& f = anyField(existing);
        if (f.released && f.kind == kind)
        {
            // Made again: memory from the arena, zero as a new field's (or
            // NaN, GPUFV_FIELD_POOL=2)
            static const bool nan =
                std::getenv("GPUFV_FIELD_POOL")
             && std::string(std::getenv("GPUFV_FIELD_POOL")) == "2";
            const std::size_t count = std::size_t(f.nCmpt)*f.nInternal;
            fieldArena_.setChunkSize(std::size_t(12)*mesh_->summary().nCells);
            f.internal.view(fieldArena_.acquire(count), count);
            GPUFV_CUDA_CHECK
            (
                cudaMemsetAsync
                (
                    f.internal.data(), nan ? 0xFF : 0, f.internal.bytes(),
                    stream_
                )
            );
            f.released = false;
        }
        if (f.kind != kind)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "result field " + n + " exists with a different type"
            );
        }
        for (const Field* in : inputs)
        {
            if (in == &f)
            {
                throw Error
                (
                    ErrorCode::invalidArgument,
                    "result field " + n + " is also an input of the operator"
                );
            }
        }
        return existing;
    }

    const MeshSummary& ms = mesh_->summary();

    auto f = std::make_unique<Field>();
    f->name = n;
    f->kind = kind;
    f->nCmpt = nComponents(kind);
    f->nInternal = isSurface(kind) ? ms.nInternalFaces : ms.nCells;
    f->nBoundary = ms.nBoundaryFaces;
    f->computed = true;

    f->internal.resize(std::size_t(f->nCmpt)*f->nInternal);
    f->internal.setZero(stream_);
    f->boundary.resize(std::size_t(f->nCmpt)*f->nBoundary);
    f->boundary.setZero(stream_);
    if (f->isVol())
    {
        static const bool share =
            !(std::getenv("GPUFV_SHARED_BCS")
           && std::string(std::getenv("GPUFV_SHARED_BCS")) == "0");
        if (share)
        {
            std::shared_ptr<BoundarySet>& d = defaultBcs_[f->nCmpt];
            if (!d)
            {
                d = std::make_shared<BoundarySet>(*mesh_, f->nCmpt);
            }
            f->bcs = d;
        }
        else
        {
            f->bcs = std::make_shared<BoundarySet>(*mesh_, f->nCmpt);
        }
    }

    const int id = int(fields_.size());
    fieldIndex_[n] = id;
    fields_.push_back(std::move(f));
    return id;
}


const Field& EngineImpl::oldTimeOf(const Field& f) const
{
    return f.oldTime >= 0 ? field(f.oldTime) : f;
}


void EngineImpl::updateCoeffs(Field& psi)
{
    const BoundarySet& bcs = *psi.bcs;
    if (!bcs.needsUpdateCoeffs())
    {
        return;
    }
    bcs.evaluate
    (
        mesh_->ptrs(),
        psi.internal.data(),
        psi.boundary.data(),
        bcDependencies(bcs),
        stream_,
        true
    );
}


void EngineImpl::requireCoefficientBcs(const Field& psi, const char* op) const
{
    if (psi.bcs->hasCalculatedPatches())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            std::string(op) + ": " + psi.name + " has calculated patches,"
            " whose matrix coefficients are undefined (OpenFOAM: you are"
            " probably trying to solve for a field with a default boundary"
            " condition)"
        );
    }
}


void EngineImpl::checkGradScheme(const std::string& name) const
{
    schemes_.grad(name);
}


const Field* EngineImpl::fluxFor
(
    const fv::InterpScheme& scheme,
    const char* callFlux,
    const char* what
)
{
    if (!scheme.needsFlux())
    {
        return nullptr;
    }
    const std::string name = callFlux ? std::string(callFlux) : scheme.fluxName;
    if (name.empty())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            std::string(what) + ": the interpolation scheme needs a flux"
        );
    }
    const Field& phi = namedField(name.c_str(), what);
    requireKind(phi, {FieldKind::surfaceScalar}, what);
    return &phi;
}


const scalar* EngineImpl::interpolationWeights
(
    const fv::InterpScheme& scheme,
    const Field& vf,
    const Field* flux,
    fv::ScratchPool::Handle& w,
    fv::ScratchPool::Handle& grad
)
{
    const MeshPtrs m = mesh_->ptrs();
    if (scheme.kind == fv::InterpKind::linear)
    {
        return m.weights;
    }
    if (!flux)
    {
        throw Error
        (
            ErrorCode::internal,
            "interpolationWeights: no flux for an upwind-type scheme"
        );
    }

    // Limited schemes use fvc::grad of the field (Gauss linear)
    const scalar* gradVf = nullptr;
    if (scheme.limited())
    {
        checkGradScheme("grad(" + vf.name + ')');
        grad = scratch_.acquire(std::size_t(3*vf.nCmpt)*(m.nCells + m.nBoundaryFaces));
        fv::VolOut g;
        g.in = grad.data();
        g.bnd = grad.data() + std::size_t(3*vf.nCmpt)*m.nCells;
        fv::gaussGrad(m, volIn(vf), g, stream_);
        gradVf = g.in;
    }

    w = scratch_.acquire(std::size_t(m.nInternalFaces) + m.nBoundaryFaces);
    fv::SurfOut wo;
    wo.in = w.data();
    wo.bnd = w.data() + m.nInternalFaces;
    fv::schemeWeights(m, scheme, surfIn(*flux), volIn(vf), gradVf, wo, stream_);
    return w.data();
}


void EngineImpl::interpolateWith
(
    const fv::InterpScheme& scheme,
    const Field& vf,
    const Field* flux,
    fv::SurfOut out
)
{
    const MeshPtrs m = mesh_->ptrs();
    const int nc = vf.nCmpt;

    fv::ScratchPool::Handle wH, gH;
    const scalar* w = interpolationWeights(scheme, vf, flux, wH, gH);
    fv::interpolate(m, w, volIn(vf), out, stream_);

    if (scheme.corrected())
    {
        // linearUpwind: += (Cf - C_upwind) & grad(vf)_upwind
        checkGradScheme(scheme.gradName);
        fv::ScratchPool::Handle grad =
            scratch_.acquire(std::size_t(3*nc)*(m.nCells + m.nBoundaryFaces));
        fv::VolOut g;
        g.in = grad.data();
        g.bnd = grad.data() + std::size_t(3*nc)*m.nCells;
        fv::gaussGrad(m, volIn(vf), g, stream_);

        fv::ScratchPool::Handle corrH =
            scratch_.acquire(std::size_t(nc)*(m.nInternalFaces + m.nBoundaryFaces));
        fv::SurfOut corr;
        corr.in = corrH.data();
        corr.bnd = corrH.data() + std::size_t(nc)*m.nInternalFaces;
        fv::linearUpwindCorrection(m, surfIn(*flux), g.in, nc, corr, stream_);

        fv::SurfIn ci;
        ci.in = corr.in;
        ci.bnd = corr.bnd;
        ci.nCmpt = nc;
        fv::addSurface(m, out, ci, stream_);
    }
}


EngineImpl::MatrixEntry& EngineImpl::matrix(const int id)
{
    const auto iter = matrices_.find(id);
    if (iter == matrices_.end())
    {
        throw Error
        (
            ErrorCode::notFound,
            "invalid matrix id " + std::to_string(id)
        );
    }
    return iter->second;
}


const EngineImpl::MatrixEntry& EngineImpl::matrix(const int id) const
{
    return const_cast<EngineImpl*>(this)->matrix(id);
}


int EngineImpl::newMatrix(const int psiId)
{
    const Field& psi = field(psiId);

    // Reuse a destroyed matrix of the same field type. One of the other
    // type is not converted: its buffers would be resized (freed and
    // allocated, and cudaFree synchronises the device) every time scalar
    // and vector equations alternate, as momentum and energy do each step.
    std::unique_ptr<fv::FvMatrix> M;
    auto same = std::find_if
    (
        matrixPool_.begin(),
        matrixPool_.end(),
        [&](const std::unique_ptr<fv::FvMatrix>& p)
        {
            return p->nCmpt() == psi.nCmpt;
        }
    );
    if (same != matrixPool_.end())
    {
        M = std::move(*same);
        matrixPool_.erase(same);
    }

    if (M)
    {
        M->reset(psi.nCmpt, stream_);
    }
    else
    {
        M = std::make_unique<fv::FvMatrix>(mesh_->ptrs(), psi.nCmpt, stream_);
    }

    const int id = nextMatrixId_++;
    MatrixEntry& e = matrices_[id];
    e.M = std::move(M);
    e.psi = psiId;
    return id;
}


bool EngineImpl::needReference(const Field& psi) const
{
    for (const PatchBc& p : psi.bcs->patches())
    {
        switch (p.kind)
        {
            case BcKind::fixedValue:
            case BcKind::mixed:
            case BcKind::inletOutlet:
            case BcKind::pressureInletOutletVelocity:
            case BcKind::totalPressure:
            case BcKind::prghTotalPressure:
                return false;
            default:
                break;
        }
    }
    return true;
}


// * * * * * * * * * * * * * * * Explicit operators * * * * * * * * * * * * //

int EngineImpl::fvc(const FvcCall& call)
{
    requireMesh("fvc");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const MeshPtrs m = mesh_->ptrs();
    const label nI = m.nInternalFaces;
    const label nB = m.nBoundaryFaces;

    switch (call.op)
    {
        case Fvc::interpolate:
        {
            const char* what = "fvc::interpolate";
            const Field& vf = namedField(call.field, what);
            requireKind(vf, {FieldKind::volScalar, FieldKind::volVector}, what);

            // interpolate(vf): "interpolate(vf)", flux named in the scheme;
            // interpolate(vf, phi): "interpolate(phi,vf)"
            const std::string sname =
                call.scheme ? std::string(call.scheme)
              : call.flux ? "interpolate(" + str(call.flux) + ',' + vf.name + ')'
              : "interpolate(" + vf.name + ')';
            const fv::InterpScheme s =
                schemes_.interpolation(sname, call.flux != nullptr);
            const Field* flux = fluxFor(s, call.flux, what);

            const int r = resultField
            (
                call.result, surfaceKindOf(vf.nCmpt, what), {&vf, flux}
            );
            interpolateWith(s, vf, flux, surfOut(field(r)));
            return r;
        }

        case Fvc::flux:
        {
            const char* what = "fvc::flux";
            const Field& U = namedField(call.field, what);
            requireKind(U, {FieldKind::volVector}, what);

            const std::string sname =
                call.scheme ? std::string(call.scheme) : "flux(" + U.name + ')';
            const fv::InterpScheme s = schemes_.interpolation(sname);
            if (s.kind != fv::InterpKind::linear)
            {
                throw Error
                (
                    ErrorCode::unsupported,
                    "fvc::flux: only linear interpolation is supported ("
                  + sname + ')'
                );
            }

            const int r = resultField(call.result, FieldKind::surfaceScalar, {&U});
            fv::dotInterpolateLinear
            (
                m, m.Sfx, m.Sfy, m.Sfz, volIn(U), surfOut(field(r)), stream_
            );
            return r;
        }

        case Fvc::snGrad:
        {
            const char* what = "fvc::snGrad";
            const Field& vf = namedField(call.field, what);
            requireKind(vf, {FieldKind::volScalar, FieldKind::volVector}, what);

            const std::string sname =
                call.scheme ? std::string(call.scheme) : "snGrad(" + vf.name + ')';
            const bool corrected = schemes_.snGradCorrected(sname);

            const int r = resultField
            (
                call.result, surfaceKindOf(vf.nCmpt, what), {&vf}
            );
            const fv::SurfOut out = surfOut(field(r));

            // Both corrected and uncorrected use the non-orthogonal
            // delta coefficients
            fv::snGradUncorrected(m, true, volIn(vf), out, stream_);

            if (corrected)
            {
                // += nonOrthCorrectionVectors & linear(grad(vf))
                checkGradScheme("grad(" + vf.name + ')');
                const int nc = vf.nCmpt;
                fv::ScratchPool::Handle gH =
                    scratch_.acquire(std::size_t(3*nc)*(m.nCells + nB));
                fv::VolOut g;
                g.in = gH.data();
                g.bnd = gH.data() + std::size_t(3*nc)*m.nCells;
                fv::gaussGrad(m, volIn(vf), g, stream_);

                fv::VolIn gi;
                gi.in = g.in;
                gi.bnd = g.bnd;
                gi.nCmpt = 3*nc;
                fv::ScratchPool::Handle cH =
                    scratch_.acquire(std::size_t(nc)*(nI + nB));
                fv::SurfOut c;
                c.in = cH.data();
                c.bnd = cH.data() + std::size_t(nc)*nI;
                fv::dotInterpolateLinear(m, m.corrx, m.corry, m.corrz, gi, c, stream_);

                fv::SurfIn ci;
                ci.in = c.in;
                ci.bnd = c.bnd;
                ci.nCmpt = nc;
                fv::addSurface(m, out, ci, stream_);
            }
            return r;
        }

        case Fvc::grad:
        {
            const char* what = "fvc::grad";
            const Field& vf = namedField(call.field, what);
            requireKind(vf, {FieldKind::volScalar, FieldKind::volVector}, what);

            checkGradScheme
            (
                call.scheme ? std::string(call.scheme) : "grad(" + vf.name + ')'
            );
            const int r = resultField
            (
                call.result, volKindOf(3*vf.nCmpt, what), {&vf}
            );
            fv::gaussGrad(m, volIn(vf), volOut(field(r)), stream_);
            return r;
        }

        case Fvc::div:
        case Fvc::surfaceIntegrate:
        {
            // fvc::div(ssf) = surfaceIntegrate(ssf), extrapolated boundaries
            const char* what =
                call.op == Fvc::div ? "fvc::div" : "fvc::surfaceIntegrate";
            const Field& ssf = namedField(call.field, what);
            requireKind
            (
                ssf, {FieldKind::surfaceScalar, FieldKind::surfaceVector}, what
            );
            const int r = resultField
            (
                call.result, volKindOf(ssf.nCmpt, what), {&ssf}
            );
            fv::surfaceIntegrate
            (
                m, surfIn(ssf), nullptr, volOut(field(r)), true, stream_
            );
            return r;
        }

        case Fvc::divVol:
        {
            // fvc::div(vf) = surfaceIntegrate(Sf & interpolate(vf))
            const char* what = "fvc::div(vf)";
            const Field& vf = namedField(call.field, what);
            requireKind(vf, {FieldKind::volVector, FieldKind::volTensor}, what);

            const std::string sname =
                call.scheme ? std::string(call.scheme) : "div(" + vf.name + ')';
            const fv::DivScheme ds = schemes_.div(sname);
            if (ds.interp.kind != fv::InterpKind::linear)
            {
                throw Error
                (
                    ErrorCode::unsupported,
                    std::string(what) + ": only Gauss linear is supported ("
                  + sname + ')'
                );
            }

            const int nr = vf.nCmpt/3;
            const int r = resultField(call.result, volKindOf(nr, what), {&vf});

            fv::ScratchPool::Handle sH = scratch_.acquire(std::size_t(nr)*(nI + nB));
            fv::SurfOut s;
            s.in = sH.data();
            s.bnd = sH.data() + std::size_t(nr)*nI;
            fv::dotInterpolateLinear(m, m.Sfx, m.Sfy, m.Sfz, volIn(vf), s, stream_);

            fv::SurfIn si;
            si.in = s.in;
            si.bnd = s.bnd;
            si.nCmpt = nr;
            fv::surfaceIntegrate(m, si, nullptr, volOut(field(r)), true, stream_);
            return r;
        }

        case Fvc::divFlux:
        {
            // fvc::div(phi, vf) =
            //     surfaceIntegrate(phi*interpolate(phi, vf)) with the
            //     convection scheme of "div(phi,vf)"
            const char* what = "fvc::div(phi, vf)";
            const Field& vf = namedField(call.field, what);
            requireKind(vf, {FieldKind::volScalar, FieldKind::volVector}, what);
            const Field& phi = namedField(call.flux, what);
            requireKind(phi, {FieldKind::surfaceScalar}, what);

            const std::string sname =
                call.scheme ? std::string(call.scheme)
              : "div(" + phi.name + ',' + vf.name + ')';
            const fv::DivScheme ds = schemes_.div(sname);

            const int nc = vf.nCmpt;
            const int r = resultField
            (
                call.result, volKindOf(nc, what), {&vf, &phi}
            );

            fv::ScratchPool::Handle sH = scratch_.acquire(std::size_t(nc)*(nI + nB));
            fv::SurfOut s;
            s.in = sH.data();
            s.bnd = sH.data() + std::size_t(nc)*nI;
            interpolateWith(ds.interp, vf, &phi, s);

            fv::SurfIn si;
            si.in = s.in;
            si.bnd = s.bnd;
            si.nCmpt = nc;
            fv::multiplySurface(m, surfIn(phi), si, s, stream_);
            fv::surfaceIntegrate(m, si, nullptr, volOut(field(r)), true, stream_);
            return r;
        }

        case Fvc::surfaceSum:
        {
            const char* what = "fvc::surfaceSum";
            const Field& ssf = namedField(call.field, what);
            requireKind
            (
                ssf, {FieldKind::surfaceScalar, FieldKind::surfaceVector}, what
            );
            const int r = resultField
            (
                call.result, volKindOf(ssf.nCmpt, what), {&ssf}
            );
            Field& rf = field(r);
            fv::surfaceSum(m, surfIn(ssf), rf.internal.data(), stream_);
            fv::correctResultBoundary
            (
                m, rf.nCmpt, rf.internal.data(), rf.boundary.data(), true,
                stream_
            );
            return r;
        }

        case Fvc::reconstruct:
        {
            const char* what = "fvc::reconstruct";
            const Field& ssf = namedField(call.field, what);
            requireKind(ssf, {FieldKind::surfaceScalar}, what);

            if (!reconstructInvValid_)
            {
                // (derived geometry: counted with the mesh)
                const DeviceBucketScope bucketScope(DeviceBucket::mesh);
                reconstructInv_.resize(std::size_t(9)*m.nCells);
                reconstructSfHat_.resize
                (
                    std::size_t(3)*(m.nInternalFaces + m.nBoundaryFaces)
                );
                fv::ScratchPool::Handle work =
                    scratch_.acquire(std::size_t(9)*m.nCells);
                fv::reconstructInverse
                (
                    m, reconstructInv_.data(), reconstructSfHat_.data(),
                    work.data(), stream_
                );
                reconstructInvValid_ = true;
            }

            const int r = resultField(call.result, FieldKind::volVector, {&ssf});
            fv::reconstruct
            (
                m, reconstructInv_.data(), reconstructSfHat_.data(),
                surfIn(ssf), volOut(field(r)), stream_
            );
            return r;
        }

        case Fvc::average:
        {
            const char* what = "fvc::average";
            const Field& ssf = namedField(call.field, what);
            requireKind(ssf, {FieldKind::surfaceScalar}, what);
            const int r = resultField(call.result, FieldKind::volScalar, {&ssf});
            fv::average(m, surfIn(ssf), volOut(field(r)), stream_);
            return r;
        }

        case Fvc::averageVol:
        {
            // fvc::average(vf) = average(linearInterpolate(vf))
            const char* what = "fvc::average(vf)";
            const Field& vf = namedField(call.field, what);
            requireKind(vf, {FieldKind::volScalar}, what);
            const int r = resultField(call.result, FieldKind::volScalar, {&vf});

            fv::ScratchPool::Handle sH = scratch_.acquire(std::size_t(nI) + nB);
            fv::SurfOut s;
            s.in = sH.data();
            s.bnd = sH.data() + nI;
            fv::interpolate
            (
                m, m.weights, volIn(vf, false), s, stream_, false
            );

            fv::SurfIn si;
            si.in = s.in;
            si.bnd = s.bnd;
            si.nCmpt = 1;
            fv::average(m, si, volOut(field(r)), stream_);
            return r;
        }

        case Fvc::averageVolRounded:
        {
            const char* what = "fvc::average(vf), rounded";
            const Field& vf = namedField(call.field, what);
            requireKind(vf, {FieldKind::volScalar}, what);
            const int r = resultField(call.result, FieldKind::volScalar, {&vf});

            fv::ScratchPool::Handle sH = scratch_.acquire(std::size_t(nI) + nB);
            fv::SurfOut s;
            s.in = sH.data();
            s.bnd = sH.data() + nI;
            fv::averageVolRounded
            (
                m, volIn(vf, false), s, volOut(field(r)), stream_
            );
            return r;
        }

        case Fvc::ddt:
        {
            const char* what = "fvc::ddt";
            const Field& vf = namedField(call.field, what);
            requireKind
            (
                vf, {FieldKind::volScalar, FieldKind::volVector}, what
            );
            if (!(deltaT_ > 0))
            {
                throw Error(ErrorCode::invalidState, "fvc::ddt: deltaT not set");
            }

            const Field* rho = nullptr;
            if (call.coeff)
            {
                rho = &namedField(call.coeff, what);
                requireKind(*rho, {FieldKind::volScalar}, what);
            }
            schemes_.ddt
            (
                call.scheme ? std::string(call.scheme)
              : rho ? "ddt(" + rho->name + ',' + vf.name + ')'
              : "ddt(" + vf.name + ')'
            );

            const int r = resultField
            (
                call.result, vf.kind, {&vf, rho}
            );
            const scalar rDeltaT = 1.0/deltaT_;
            const fv::VolIn vfi = volIn(vf, false);
            const fv::VolIn vf0i = volIn(oldTimeOf(vf), false);
            if (rho)
            {
                const fv::VolIn ri = volIn(*rho, false);
                const fv::VolIn r0i = volIn(oldTimeOf(*rho), false);
                fv::fvcDdt(m, rDeltaT, vfi, vf0i, &ri, &r0i, volOut(field(r)), stream_);
            }
            else
            {
                fv::fvcDdt
                (
                    m, rDeltaT, vfi, vf0i, nullptr, nullptr, volOut(field(r)),
                    stream_
                );
            }
            return r;
        }

        case Fvc::ddtCorr:
        {
            const char* what = "fvc::ddtCorr";
            const Field& U = namedField(call.field, what);
            requireKind(U, {FieldKind::volVector}, what);
            const Field& phi = namedField(call.flux, what);
            requireKind(phi, {FieldKind::surfaceScalar}, what);
            if (!(deltaT_ > 0))
            {
                throw Error
                (
                    ErrorCode::invalidState, "fvc::ddtCorr: deltaT not set"
                );
            }
            schemes_.ddt
            (
                call.scheme ? std::string(call.scheme) : "ddt(" + U.name + ')'
            );

            const int r = resultField
            (
                call.result, FieldKind::surfaceScalar, {&U, &phi}
            );
            fv::ddtCorr
            (
                m, 1.0/deltaT_, volIn(oldTimeOf(U), false),
                surfIn(oldTimeOf(phi)), surfOut(field(r)), stream_
            );
            return r;
        }
    }

    throw Error(ErrorCode::invalidArgument, "fvc: unknown operator");
}


// * * * * * * * * * * * * * * * Implicit operators * * * * * * * * * * * * //

int EngineImpl::fvm(const FvmCall& call)
{
    requireMesh("fvm");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const MeshPtrs m = mesh_->ptrs();

    const int psiId = findField(call.field);
    if (psiId < 0)
    {
        throw Error
        (
            ErrorCode::notFound,
            "fvm: field '" + str(call.field) + "' does not exist"
        );
    }
    Field& psi = field(psiId);
    requireKind(psi, {FieldKind::volScalar, FieldKind::volVector}, "fvm");

    // Validate everything that can fail before creating the matrix
    const Field* coeff = call.coeff ? &namedField(call.coeff, "fvm") : nullptr;
    const bool fluxRequired = fluxRequired_.count(psi.name) > 0;

    // The caller's gradient of psi for div and laplacian (Fvc::grad: the
    // same gaussGrad values the operator would compute)
    fv::VolIn gradIn;
    const fv::VolIn* grad = nullptr;
    if (call.grad)
    {
        const Field& G = namedField(call.grad, "fvm");
        if
        (
            (call.op != Fvm::div && call.op != Fvm::laplacian)
         || !G.isVol() || G.nCmpt != 3*psi.nCmpt
        )
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "fvm: " + G.name + " is not a gradient of " + psi.name
              + " for this operator"
            );
        }
        gradIn.in = G.internal.data();
        gradIn.bnd = G.boundary.data();
        gradIn.nCmpt = G.nCmpt;
        grad = &gradIn;
    }

    // The fvMatrix constructor updates the coefficients of psi's boundary
    // conditions (totalPressure values)
    auto construct = [&]() -> int
    {
        updateCoeffs(psi);
        return newMatrix(psiId);
    };

    switch (call.op)
    {
        case Fvm::ddt:
        {
            if (!(deltaT_ > 0))
            {
                throw Error(ErrorCode::invalidState, "fvm::ddt: deltaT not set");
            }
            fv::DdtCoeff rho;
            if (coeff)
            {
                requireKind(*coeff, {FieldKind::volScalar}, "fvm::ddt");
                rho.kind = fv::DdtCoeff::Kind::field;
                rho.rho = coeff->internal.data();
                rho.rho0 = oldTimeOf(*coeff).internal.data();
            }
            else if (call.coeffValue != 1)
            {
                rho.kind = fv::DdtCoeff::Kind::uniform;
                rho.value = call.coeffValue;
            }
            schemes_.ddt
            (
                call.scheme ? std::string(call.scheme)
              : coeff ? "ddt(" + coeff->name + ',' + psi.name + ')'
              : "ddt(" + psi.name + ')'
            );

            const int id = construct();
            fv::fvmDdt
            (
                *matrix(id).M, 1.0/deltaT_,
                oldTimeOf(psi).internal.data(), rho, stream_
            );
            return id;
        }

        case Fvm::div:
        {
            const char* what = "fvm::div";
            requireCoefficientBcs(psi, what);
            const Field& phi = namedField(call.flux, what);
            requireKind(phi, {FieldKind::surfaceScalar}, what);

            const std::string sname =
                call.scheme ? std::string(call.scheme)
              : "div(" + phi.name + ',' + psi.name + ')';
            const fv::DivScheme ds = schemes_.div(sname);
            if (ds.interp.corrected())
            {
                checkGradScheme(ds.interp.gradName);
            }
            if (ds.interp.limited())
            {
                checkGradScheme("grad(" + psi.name + ')');
            }
            const fv::VolIn vf = volIn(psi);

            const int id = construct();
            fv::fvmDiv
            (
                *matrix(id).M, surfIn(phi), ds.interp, fluxRequired, vf,
                scratch_, stream_, grad
            );
            return id;
        }

        case Fvm::laplacian:
        {
            const char* what = "fvm::laplacian";
            requireCoefficientBcs(psi, what);

            const std::string sname =
                call.scheme ? std::string(call.scheme)
              : coeff ? "laplacian(" + coeff->name + ',' + psi.name + ')'
              : "laplacian(" + psi.name + ')';
            const fv::LaplacianScheme ls = schemes_.laplacian(sname);
            if (ls.corrected)
            {
                checkGradScheme("grad(" + psi.name + ')');
            }
            if (coeff)
            {
                requireKind
                (
                    *coeff, {FieldKind::volScalar, FieldKind::surfaceScalar},
                    what
                );
            }
            const fv::VolIn vf = volIn(psi);

            // gamma on the faces: a surface coefficient as is, a vol one
            // interpolated with the laplacian's interpolation (linear)
            fv::ScratchPool::Handle gH;
            fv::SurfIn gamma;
            if (coeff && coeff->isVol())
            {
                const label nI = m.nInternalFaces;
                gH = scratch_.acquire(std::size_t(nI) + m.nBoundaryFaces);
                fv::SurfOut g;
                g.in = gH.data();
                g.bnd = gH.data() + nI;
                fv::interpolate(m, m.weights, volIn(*coeff, false), g, stream_);
                gamma.in = g.in;
                gamma.bnd = g.bnd;
            }
            else if (coeff)
            {
                gamma = surfIn(*coeff);
            }

            const int id = construct();
            fv::fvmLaplacian
            (
                *matrix(id).M, gamma, call.coeffValue, ls.corrected,
                fluxRequired, vf, scratch_, stream_, grad
            );
            return id;
        }

        case Fvm::Sp:
        {
            if (coeff)
            {
                requireKind(*coeff, {FieldKind::volScalar}, "fvm::Sp");
            }
            const int id = construct();
            fv::fvmSp
            (
                *matrix(id).M, coeff ? coeff->internal.data() : nullptr,
                call.coeffValue, stream_
            );
            return id;
        }

        case Fvm::Su:
        {
            if (!coeff)
            {
                throw Error
                (
                    ErrorCode::invalidArgument,
                    "fvm::Su: the source field (coeff) is required"
                );
            }
            requireKind(*coeff, {psi.kind}, "fvm::Su");
            const int id = construct();
            fv::fvmSu(*matrix(id).M, coeff->internal.data(), stream_);
            return id;
        }

        case Fvm::SuSp:
        {
            if (!coeff)
            {
                throw Error
                (
                    ErrorCode::invalidArgument,
                    "fvm::SuSp: the coefficient field (coeff) is required"
                );
            }
            requireKind(*coeff, {FieldKind::volScalar}, "fvm::SuSp");
            const int id = construct();
            fv::fvmSuSp
            (
                *matrix(id).M, coeff->internal.data(), psi.internal.data(),
                stream_
            );
            return id;
        }
    }

    throw Error(ErrorCode::invalidArgument, "fvm: unknown operator");
}


// * * * * * * * * * * * * * * * * * Matrices  * * * * * * * * * * * * * * //

int EngineImpl::uploadMatrix(const int fieldId, const MatrixInView& in)
{
    const DeviceBucketScope bucketScope(DeviceBucket::matrices);
    requireMesh("uploadMatrix");
    Field& psi = field(fieldId);
    requireKind
    (
        psi, {FieldKind::volScalar, FieldKind::volVector}, "uploadMatrix"
    );
    if (in.lower && !in.upper)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "uploadMatrix: lower coefficients without upper ones"
        );
    }

    const MeshSummary& ms = mesh_->summary();
    const std::vector<PatchInfo>& patches = mesh_->patches();
    const label nC = ms.nCells;
    const label nI = ms.nInternalFaces;
    const label nB = ms.nBoundaryFaces;
    const int nc = psi.nCmpt;

    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const int id = newMatrix(fieldId);
    fv::FvMatrix& M = *matrix(id).M;

    // Host staging, alive until the copies have completed
    auto copy = [&](scalar* d, const scalar* h, const std::size_t n)
    {
        GPUFV_CUDA_CHECK
        (
            cudaMemcpyAsync
            (
                d, h, n*sizeof(scalar), cudaMemcpyHostToDevice, stream_
            )
        );
    };

    if (in.diag)
    {
        copy(M.diag(stream_), in.diag, nC);
    }
    if (in.upper)
    {
        copy(M.upper(stream_), in.upper, nI);
    }
    if (in.lower)
    {
        copy(M.lower(stream_), in.lower, nI);
    }

    // Interleaved -> component-major
    std::vector<scalar> source;
    if (in.source)
    {
        source.resize(std::size_t(nc)*nC);
        for (label i = 0; i < nC; i++)
        {
            for (int d = 0; d < nc; d++)
            {
                source[std::size_t(d)*nC + i] = in.source[nc*i + d];
            }
        }
        copy(M.source(), source.data(), source.size());
    }

    auto perPatch = [&](const scalar* const* h, scalar* d, std::vector<scalar>& buf)
    {
        buf.assign(std::size_t(nc)*nB, 0);
        for (label p = 0; p < ms.nPatches; p++)
        {
            const PatchInfo& mp = patches[p];
            if (!h[p] || mp.empty)
            {
                continue;
            }
            for (label i = 0; i < mp.size; i++)
            {
                for (int k = 0; k < nc; k++)
                {
                    buf[std::size_t(k)*nB + mp.boundaryStart + i] = h[p][nc*i + k];
                }
            }
        }
        copy(d, buf.data(), buf.size());
    };
    std::vector<scalar> ic, bc;
    if (in.internalCoeffs)
    {
        perPatch(in.internalCoeffs, M.internalCoeffs(), ic);
    }
    if (in.boundaryCoeffs)
    {
        perPatch(in.boundaryCoeffs, M.boundaryCoeffs(), bc);
    }

    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return id;
}


void EngineImpl::matrixAdd(const int target, const int other)
{
    MatrixEntry& t = matrix(target);
    const MatrixEntry& o = matrix(other);
    if (t.psi != o.psi)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "fvMatrix +=: incompatible fields " + field(t.psi).name + " and "
          + field(o.psi).name
        );
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    t.M->add(*o.M, false, stream_);
}


void EngineImpl::matrixSubtract(const int target, const int other)
{
    MatrixEntry& t = matrix(target);
    const MatrixEntry& o = matrix(other);
    if (t.psi != o.psi)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "fvMatrix -=: incompatible fields " + field(t.psi).name + " and "
          + field(o.psi).name
        );
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    t.M->add(*o.M, true, stream_);
}


void EngineImpl::matrixNegate(const int id)
{
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    matrix(id).M->negate(stream_);
}


void EngineImpl::matrixAddSource(const int id, const char* name, const int sign)
{
    MatrixEntry& e = matrix(id);
    const Field& su = namedField(name, "fvMatrix source");
    if (!su.isVol() || su.nCmpt != e.M->nCmpt())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "fvMatrix source: " + su.name + " is not a vol field of the"
            " matrix's type"
        );
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    e.M->addSource(su.internal.data(), sign > 0, stream_);
}


void EngineImpl::matrixRelax(const int id, const scalar alpha)
{
    MatrixEntry& e = matrix(id);
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    e.M->relax(alpha, field(e.psi).internal.data(), stream_);
}


void EngineImpl::matrixSetReference
(
    const int id,
    const label cell,
    const scalar value
)
{
    MatrixEntry& e = matrix(id);
    if (needReference(field(e.psi)))
    {
        GPUFV_CUDA_CHECK(cudaSetDevice(device_));
        e.M->setReference(cell, value, stream_);
    }
}


int EngineImpl::matrixField
(
    const int id,
    const MatrixField what,
    const char* result
)
{
    MatrixEntry& e = matrix(id);
    const fv::FvMatrix& M = *e.M;
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));

    switch (what)
    {
        case MatrixField::A:
        {
            const int r = resultField
            (
                result, FieldKind::volScalar, {&field(e.psi)}
            );
            M.A(volOut(field(r)), stream_);
            return r;
        }

        case MatrixField::H:
        {
            const Field& psi = field(e.psi);
            const int r = resultField(result, psi.kind, {&psi});
            M.H
            (
                field(e.psi).internal.data(), mesh_->solutionD(),
                volOut(field(r)), stream_
            );
            return r;
        }

        case MatrixField::H1:
        {
            const int r = resultField
            (
                result, FieldKind::volScalar, {&field(e.psi)}
            );
            M.H1(volOut(field(r)), stream_);
            return r;
        }

        case MatrixField::flux:
        {
            const Field& psi = field(e.psi);
            if (!fluxRequired_.count(psi.name))
            {
                throw Error
                (
                    ErrorCode::invalidArgument,
                    "flux requested but " + psi.name + " not specified in the"
                    " fluxRequired sub-dictionary of fvSchemes"
                );
            }
            const int r = resultField
            (
                result, surfaceKindOf(psi.nCmpt, "fvMatrix::flux"), {&psi}
            );
            M.flux(field(e.psi).internal.data(), surfOut(field(r)), stream_);
            return r;
        }
    }

    throw Error(ErrorCode::invalidArgument, "matrixField: unknown field");
}


MatrixResidual EngineImpl::matrixResidual(const int id, const int cmpt)
{
    MatrixEntry& e = matrix(id);
    if (cmpt < 0 || cmpt >= e.M->nCmpt())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "matrixResidual: component " + std::to_string(cmpt)
          + " out of range"
        );
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const scalar* psi =
        field(e.psi).internal.data()
      + std::size_t(cmpt)*mesh_->summary().nCells;
    const linsolve::Residual r = linsolve::initialResidual
    (
        *e.M, cmpt, psi, mesh_->colouring(), scratch_, reductions_, stream_
    );
    MatrixResidual out;
    out.residual = r.residual;
    out.normFactor = r.normFactor;
    return out;
}


SolveResult EngineImpl::solve(const int id, const char* name)
{
    MatrixEntry& e = matrix(id);
    const linsolve::SolverControls c = solvers_.controls(str(name));

    // fvMatrix::solve
    SolveResult result;
    if (c.skip)
    {
        return result;
    }
    if (c.type != "segregated")
    {
        throw Error
        (
            ErrorCode::unsupported,
            "solve " + c.name + ": solver type " + c.type
          + " is not supported on the GPU (only segregated)"
        );
    }

    // fvMatrix::solveSegregated: each valid component, then
    // psi.correctBoundaryConditions()
    Field& psi = field(e.psi);
    const label nC = mesh_->summary().nCells;
    const int nc = e.M->nCmpt();
    static const char* const componentNames[3] = {"x", "y", "z"};

    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    linsolve::SolverContext ctx
    {
        *mesh_, scratch_, reductions_, amgx_, structuredMg_, device_, stream_
    };

    int cmpts[3];
    std::string fieldNames[3];
    int nValid = 0;
    for (int cmpt = 0; cmpt < nc; cmpt++)
    {
        if (nc == 3 && mesh_->solutionD()[cmpt] == -1)
        {
            continue;
        }
        cmpts[nValid] = cmpt;
        fieldNames[nValid] =
            nc == 1 ? psi.name : psi.name + componentNames[cmpt];
        nValid++;
    }

    // A smoothSolver sweeps the components together (and on structured
    // blocks with the block's numbering); anything else solves them one by
    // one (GPUFV_SOLVE_COMPONENTS_SEPARATELY: always one by one, to check
    // that both give the same results)
    linsolve::Performance perf[3];
    const bool together =
        nValid >= 1
     && !std::getenv("GPUFV_SOLVE_COMPONENTS_SEPARATELY")
     && linsolve::solveSmoothComponents
    (
        *e.M, cmpts, nValid, psi.internal.data(), c, fieldNames, ctx, perf
    );

    for (int j = 0; j < nValid; j++)
    {
        const int cmpt = cmpts[j];
        const linsolve::Performance p =
            together
          ? perf[j]
          : linsolve::solveComponent
            (
                *e.M, cmpt, psi.internal.data() + std::size_t(cmpt)*nC, c,
                fieldNames[j], psi.name, ctx
            );

        SolverPerformance& out = result.component[result.nComponents++];
        std::snprintf
        (
            out.solverName, sizeof(out.solverName), "%s", p.solverName.c_str()
        );
        std::snprintf
        (
            out.fieldName, sizeof(out.fieldName), "%s", p.fieldName.c_str()
        );
        out.initialResidual = p.initialResidual;
        out.finalResidual = p.finalResidual;
        out.nIterations = p.nIterations;
        out.converged = p.converged;
        out.singular = p.singular;
    }

    evaluateBoundaries(e.psi);
    return result;
}


MatrixInfo EngineImpl::matrixInfo(const int id) const
{
    const fv::FvMatrix& M = *matrix(id).M;
    MatrixInfo info;
    info.nComponents = M.nCmpt();
    info.hasDiag = M.hasDiag();
    info.hasLower = M.hasLower();
    info.hasUpper = M.hasUpper();
    info.hasFaceFluxCorrection = M.hasFaceFluxCorrection();
    return info;
}


void EngineImpl::downloadMatrix(const int id, const MatrixOutView& out)
{
    const fv::FvMatrix& M = *matrix(id).M;
    const MeshSummary& ms = mesh_->summary();
    const std::vector<PatchInfo>& patches = mesh_->patches();
    const label nC = ms.nCells;
    const label nI = ms.nInternalFaces;
    const label nB = ms.nBoundaryFaces;
    const int nc = M.nCmpt();

    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    synchronize();

    // Component-major device data -> interleaved host data
    auto interleave = [nc]
    (
        const std::vector<scalar>& d,
        const label n,
        const label offset,
        const label count,
        scalar* dest
    )
    {
        for (label i = 0; i < count; i++)
        {
            for (int k = 0; k < nc; k++)
            {
                dest[nc*i + k] = d[std::size_t(k)*n + offset + i];
            }
        }
    };

    auto perPatch = [&]
    (
        const std::vector<scalar>& d,
        scalar* const* dest
    )
    {
        for (label p = 0; p < ms.nPatches; p++)
        {
            const PatchInfo& mp = patches[p];
            if (!dest[p] || mp.empty)
            {
                continue;
            }
            interleave(d, nB, mp.boundaryStart, mp.size, dest[p]);
        }
    };

    if (out.diag && M.hasDiag())
    {
        const std::vector<scalar> d = downloadDevice(M.diagC(), nC);
        std::copy(d.begin(), d.end(), out.diag);
    }
    if (M.hasLower() || M.hasUpper())
    {
        if (out.lower)
        {
            const std::vector<scalar> d = downloadDevice(M.lowerC(), nI);
            std::copy(d.begin(), d.end(), out.lower);
        }
        if (out.upper)
        {
            const std::vector<scalar> d = downloadDevice(M.upperC(), nI);
            std::copy(d.begin(), d.end(), out.upper);
        }
    }
    if (out.source)
    {
        interleave
        (
            downloadDevice(M.sourceC(), std::size_t(nc)*nC), nC, 0, nC,
            out.source
        );
    }
    if (out.internalCoeffs)
    {
        perPatch
        (
            downloadDevice(M.internalCoeffsC(), std::size_t(nc)*nB),
            out.internalCoeffs
        );
    }
    if (out.boundaryCoeffs)
    {
        perPatch
        (
            downloadDevice(M.boundaryCoeffsC(), std::size_t(nc)*nB),
            out.boundaryCoeffs
        );
    }
    if (M.hasFaceFluxCorrection())
    {
        const fv::SurfIn ffc = M.faceFluxCorrectionC();
        if (out.faceFluxCorrection)
        {
            interleave
            (
                downloadDevice(ffc.in, std::size_t(nc)*nI), nI, 0, nI,
                out.faceFluxCorrection
            );
        }
        if (out.faceFluxCorrectionPatches)
        {
            perPatch
            (
                downloadDevice(ffc.bnd, std::size_t(nc)*nB),
                out.faceFluxCorrectionPatches
            );
        }
    }
}


void EngineImpl::destroyMatrix(const int id)
{
    const auto iter = matrices_.find(id);
    if (iter == matrices_.end())
    {
        throw Error
        (
            ErrorCode::notFound,
            "invalid matrix id " + std::to_string(id)
        );
    }
    matrixPool_.push_back(std::move(iter->second.M));
    matrices_.erase(iter);
}


int EngineImpl::copyMatrix(const int id)
{
    const int psi = matrix(id).psi;
    const int copy = newMatrix(psi);
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    matrix(copy).M->assign(*matrix(id).M, stream_);
    return copy;
}

} // namespace detail
} // namespace gpufv
