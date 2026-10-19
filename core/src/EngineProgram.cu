// Engine field programs: a chain of elementwise FieldOps evaluated in one
// pass (Engine::fieldProgram). Each value is computed with the operation
// and rounding of the separate fieldOp call (explicitly rounded intrinsics:
// nothing is contracted across steps), so the stored fields equal those of
// the fieldOp sequence bit for bit; the gain is one launch and one pass over
// the operands instead of one per operation, and no intermediate fields.

#include "EngineImpl.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace gpufv
{
namespace detail
{

namespace
{

constexpr int fpMaxSteps = 48;
constexpr int fpMaxInputs = 16;
constexpr int fpMaxStores = 12;

//- Operand code of an unused operand
constexpr std::int8_t fpNone = 127;

enum class FpOp : std::int8_t
{
    copy, negate, scale, reciprocal, add, subtract, multiply,
    subtractMultiply, oneMinus, divide, clamp01, maxZero, maximum,
    minimum, maxUniform
};

//- Operand codes: >= 0 the value of that step, < 0 input -1 - code
struct FpStep
{
    scalar s;
    std::int8_t op;
    std::int8_t a;
    std::int8_t b;
    std::int8_t c;
};

struct FpInput
{
    const scalar* in;    //!< internal values
    const scalar* bd;    //!< boundary values
    std::int8_t vector;  //!< 1: one value per component, 0: a scalar
};

struct FpStore
{
    scalar* in;
    scalar* bd;
    const std::int8_t* mask;  //!< per patch (device), or null: all
    std::int8_t value;        //!< step index
    std::int8_t internal;
    std::int8_t vector;
};

struct FpProgram
{
    FpStep step[fpMaxSteps];
    FpInput input[fpMaxInputs];
    FpStore store[fpMaxStores];
    int nSteps;
    int nStores;
    int nc;
    label n1;                  //!< internal values per component
    label n2;                  //!< boundary values per component
    const label* facePatch;    //!< patch of each boundary face
};


//- Foam::max and Foam::min of scalars (ternaries, as EngineAlgebra.cu's)
__device__ inline scalar fpMax(const scalar a, const scalar b)
{
    return (a > b) ? a : b;
}

__device__ inline scalar fpMin(const scalar a, const scalar b)
{
    return (a < b) ? a : b;
}


//- elementwiseValue's arithmetic (EngineAlgebra.cu), one operation each
__device__ inline scalar fpApply
(
    const std::int8_t op,
    const scalar a,
    const scalar b,
    const scalar c,
    const scalar s
)
{
    switch (FpOp(op))
    {
        case FpOp::copy:
            return a;
        case FpOp::negate:
            return -a;
        case FpOp::scale:
            return __dmul_rn(s, a);
        case FpOp::reciprocal:
            return __ddiv_rn(1.0, a);
        case FpOp::add:
            return __dadd_rn(a, b);
        case FpOp::subtract:
            return __dsub_rn(a, b);
        case FpOp::multiply:
            return __dmul_rn(a, b);
        case FpOp::subtractMultiply:
            return __dsub_rn(a, __dmul_rn(b, c));
        case FpOp::oneMinus:
            return __dsub_rn(1.0, a);
        case FpOp::divide:
            return __ddiv_rn(a, b);
        case FpOp::clamp01:
            return fpMin(fpMax(a, 0.0), 1.0);
        case FpOp::maxZero:
            return fpMax(a, 0.0);
        case FpOp::minimum:
            return fpMin(a, b);
        case FpOp::maxUniform:
            return fpMax(a, s);
        default:
            return fpMax(a, b);
    }
}

} // namespace


// The step values v[] are read only after the step that sets them (operand
// codes >= 0 name earlier steps), which the compiler cannot see
#pragma nv_diag_suppress 549

const std::int8_t* EngineImpl::devicePatchMask(const std::int8_t* mask)
{
    const std::size_t nPatches = mesh_->patches().size();
    std::vector<std::int8_t> key(mask, mask + nPatches);
    auto it = patchMasks_.find(key);
    if (it == patchMasks_.end())
    {
        DeviceBuffer<std::int8_t> d;
        d.upload(key.data(), key.size());
        it = patchMasks_.emplace(std::move(key), std::move(d)).first;
    }
    return it->second.data();
}


void EngineImpl::fieldProgram(const FieldProgramCall& call)
{
    requireMesh("fieldProgram");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const char* what = "fieldProgram";

    auto fail = [&](const std::string& msg)
    {
        throw Error(ErrorCode::invalidArgument, std::string(what) + ": " + msg);
    };

    if (call.nSteps <= 0)
    {
        return;
    }
    if (call.nSteps > fpMaxSteps)
    {
        fail("more than " + std::to_string(fpMaxSteps) + " steps");
    }

    FpProgram P;
    std::memset(&P, 0, sizeof(P));
    P.nSteps = call.nSteps;

    // Value names and components per step; the input fields
    std::vector<std::string> names(call.nSteps);
    std::vector<int> nCmpt(call.nSteps, 1);
    std::vector<const Field*> inputs;
    int vol = -1;   // location: 1 vol, 0 surface
    int nc = 1;

    auto location = [&](const Field& f)
    {
        const int v = f.isVol() ? 1 : 0;
        if (vol < 0)
        {
            vol = v;
        }
        else if (v != vol)
        {
            fail(f.name + " is not of the program's location (vol/surface)");
        }
    };

    // An operand: the latest earlier value of that name, else a field
    auto operand = [&](const int stepi, const char* name, int& cmpt)
    {
        if (!name)
        {
            fail("step " + std::to_string(stepi) + ": operand missing");
        }
        for (int s = stepi - 1; s >= 0; s--)
        {
            if (names[s] == name)
            {
                cmpt = nCmpt[s];
                return std::int8_t(s);
            }
        }
        const Field& f = namedField(name, what);
        location(f);
        cmpt = f.nCmpt;
        for (std::size_t k = 0; k < inputs.size(); k++)
        {
            if (inputs[k] == &f)
            {
                return std::int8_t(-1 - int(k));
            }
        }
        if (int(inputs.size()) == fpMaxInputs)
        {
            fail("more than " + std::to_string(fpMaxInputs) + " input fields");
        }
        inputs.push_back(&f);
        return std::int8_t(-int(inputs.size()));
    };

    for (int si = 0; si < call.nSteps; si++)
    {
        const FieldProgramStep& st = call.steps[si];
        if (!st.result)
        {
            fail("step " + std::to_string(si) + " without a result name");
        }
        FpStep& ps = P.step[si];
        ps.s = st.s;
        ps.a = ps.b = ps.c = fpNone;
        int ca = 1, cb = 1, cc = 1;
        auto scalarOperand = [&](const int c, const char* name)
        {
            if (c != 1)
            {
                fail(std::string(name) + " is not a scalar (step " + st.result + ")");
            }
        };
        auto sameType = [&](const int c1, const int c2)
        {
            if (c1 != c2)
            {
                fail(std::string("operands of different types (step ") + st.result + ")");
            }
        };

        int r = 1;
        switch (st.op)
        {
            case FieldOp::copy:
            case FieldOp::negate:
            case FieldOp::scale:
                ps.op = std::int8_t
                (
                    st.op == FieldOp::copy ? FpOp::copy
                  : st.op == FieldOp::negate ? FpOp::negate : FpOp::scale
                );
                ps.a = operand(si, st.a, ca);
                r = ca;
                break;

            case FieldOp::reciprocal:
            case FieldOp::oneMinus:
            case FieldOp::clamp01:
            case FieldOp::maxZero:
                ps.op = std::int8_t
                (
                    st.op == FieldOp::reciprocal ? FpOp::reciprocal
                  : st.op == FieldOp::oneMinus ? FpOp::oneMinus
                  : st.op == FieldOp::clamp01 ? FpOp::clamp01 : FpOp::maxZero
                );
                ps.a = operand(si, st.a, ca);
                scalarOperand(ca, st.a);
                break;

            case FieldOp::add:
            case FieldOp::subtract:
                ps.op = std::int8_t
                (
                    st.op == FieldOp::add ? FpOp::add : FpOp::subtract
                );
                ps.a = operand(si, st.a, ca);
                ps.b = operand(si, st.b, cb);
                sameType(ca, cb);
                r = ca;
                break;

            case FieldOp::multiply:
                ps.op = std::int8_t(FpOp::multiply);
                ps.a = operand(si, st.a, ca);
                ps.b = operand(si, st.b, cb);
                scalarOperand(ca, st.a);
                r = cb;
                break;

            case FieldOp::subtractMultiply:
                ps.op = std::int8_t(FpOp::subtractMultiply);
                ps.a = operand(si, st.a, ca);
                ps.b = operand(si, st.b, cb);
                ps.c = operand(si, st.c, cc);
                scalarOperand(cb, st.b);
                sameType(ca, cc);
                r = ca;
                break;

            case FieldOp::divide:
                ps.op = std::int8_t(FpOp::divide);
                ps.a = operand(si, st.a, ca);
                ps.b = operand(si, st.b, cb);
                scalarOperand(cb, st.b);
                r = ca;
                break;

            case FieldOp::maximum:
            case FieldOp::minimum:
                ps.op = std::int8_t
                (
                    st.op == FieldOp::maximum ? FpOp::maximum : FpOp::minimum
                );
                ps.a = operand(si, st.a, ca);
                ps.b = operand(si, st.b, cb);
                scalarOperand(ca, st.a);
                scalarOperand(cb, st.b);
                break;

            case FieldOp::maxUniform:
                ps.op = std::int8_t(FpOp::maxUniform);
                ps.a = operand(si, st.a, ca);
                scalarOperand(ca, st.a);
                break;

            default:
                fail(std::string("step ") + st.result + ": not an elementwise operation");
        }
        names[si] = st.result;
        nCmpt[si] = r;
        nc = std::max(nc, r);
    }
    if (vol < 0)
    {
        fail("no input field");
    }
    for (const Field* f : inputs)
    {
        nc = std::max(nc, f->nCmpt);
    }
    P.nc = nc;

    // Stores (fields created after the inputs were resolved: a new result
    // field is not an input)
    for (int si = 0; si < call.nSteps; si++)
    {
        const FieldProgramStep& st = call.steps[si];
        if (!st.store)
        {
            continue;
        }
        if (P.nStores == fpMaxStores)
        {
            fail("more than " + std::to_string(fpMaxStores) + " stores");
        }
        const int c = nCmpt[si];
        if ((c != 1 && c != nc) || (!vol && c == 9))
        {
            fail(std::string("store ") + st.store + ": no field type for the value");
        }
        const FieldKind kind =
            vol
          ? (c == 1 ? FieldKind::volScalar : c == 3 ? FieldKind::volVector : FieldKind::volTensor)
          : (c == 1 ? FieldKind::surfaceScalar : FieldKind::surfaceVector);
        Field& F = field(resultField(st.store, kind, {}));
        FpStore& o = P.store[P.nStores++];
        o.in = F.internal.data();
        o.bd = F.boundary.data();
        o.mask = st.patchMask ? devicePatchMask(st.patchMask) : nullptr;
        o.value = std::int8_t(si);
        o.internal = st.storeInternal ? 1 : 0;
        o.vector = c > 1 ? 1 : 0;
    }

    for (std::size_t k = 0; k < inputs.size(); k++)
    {
        P.input[k].in = inputs[k]->internal.data();
        P.input[k].bd = inputs[k]->boundary.data();
        P.input[k].vector = inputs[k]->nCmpt > 1 ? 1 : 0;
    }

    const MeshSummary& ms = mesh_->summary();
    P.n1 = vol ? ms.nCells : ms.nInternalFaces;
    P.n2 = ms.nBoundaryFaces;
    P.facePatch = mesh_->ptrs().boundaryFacePatch;

    const label total = label(nc)*(P.n1 + P.n2);
    if (total == 0 || P.nStores == 0)
    {
        return;
    }
    parallelForNamed
    (
        total,
        [=] __device__ (const label t)
        {
            const label m1 = label(P.nc)*P.n1;
            const bool internal = t < m1;
            const label u = internal ? t : t - m1;
            const label n = internal ? P.n1 : P.n2;
            const label k = u/n;
            const label i = u - k*n;

            scalar v[fpMaxSteps];
            auto get = [&](const std::int8_t code)
            {
                if (code >= 0)
                {
                    return v[code];
                }
                const FpInput& in = P.input[-1 - code];
                const scalar* p = internal ? in.in : in.bd;
                return p[in.vector ? std::size_t(k)*n + i : std::size_t(i)];
            };
            for (int s = 0; s < P.nSteps; s++)
            {
                const FpStep st = P.step[s];
                const scalar a = get(st.a);
                const scalar b = st.b == fpNone ? 0.0 : get(st.b);
                const scalar c = st.c == fpNone ? 0.0 : get(st.c);
                v[s] = fpApply(st.op, a, b, c, st.s);
            }
            for (int s = 0; s < P.nStores; s++)
            {
                const FpStore& o = P.store[s];
                if (!o.vector && k > 0)
                {
                    continue;
                }
                const std::size_t j = o.vector ? std::size_t(k)*n + i : std::size_t(i);
                if (internal)
                {
                    if (o.internal)
                    {
                        o.in[j] = v[o.value];
                    }
                }
                else if (!o.mask || o.mask[P.facePatch[i]])
                {
                    o.bd[j] = v[o.value];
                }
            }
        },
        "fieldProgram",
        stream_
    );
}

} // namespace detail
} // namespace gpufv
