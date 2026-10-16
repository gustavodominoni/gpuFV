// Field algebra (FieldOp) against host formulas written with Foam's min/max
// ternaries, bit for bit on internal and boundary values (the operand order
// of the ternaries shows in ties of signed zeros).

#include <catch2/catch_test_macros.hpp>

#include <cstring>
#include <vector>

#include "BoxMesh.hpp"
#include "HostField.hpp"
#include "gpufv/Engine.hpp"
#include "gpufv/Error.hpp"

using namespace gpufv;
using namespace gpufv::test;

namespace
{

//- The internal values, then the values of every patch
std::vector<double> values(const HostField& f)
{
    std::vector<double> v(f.internal);
    for (const auto& p : f.patches)
    {
        v.insert(v.end(), p.value.begin(), p.value.end());
    }
    return v;
}


//- A device field's values in the order of values()
std::vector<double> download(Engine& e, const char* name, const HostField& like)
{
    std::vector<std::vector<double>> patchValues(like.patches.size());
    std::vector<double*> ptrs(like.patches.size(), nullptr);
    for (std::size_t p = 0; p < like.patches.size(); p++)
    {
        patchValues[p].resize(like.patches[p].value.size());
        ptrs[p] = patchValues[p].data();
    }
    std::vector<double> v(like.internal.size());

    FieldOutView out;
    out.internal = v.data();
    out.patchValues = ptrs.data();
    e.downloadField(e.findField(name), out);

    for (const auto& pv : patchValues)
    {
        v.insert(v.end(), pv.begin(), pv.end());
    }
    return v;
}


bool sameBits(const std::vector<double>& a, const std::vector<double>& b)
{
    return
        a.size() == b.size()
     && std::memcmp(a.data(), b.data(), a.size()*sizeof(double)) == 0;
}


double ofMax(const double a, const double b)
{
    return (a > b) ? a : b;
}


double ofMin(const double a, const double b)
{
    return (a < b) ? a : b;
}


int fieldOp
(
    Engine& e, const FieldOp o, const char* r, const char* a,
    const char* b = nullptr, const double s = 1
)
{
    FieldOpCall c;
    c.op = o;
    c.result = r;
    c.a = a;
    c.b = b;
    c.s = s;
    return e.fieldOp(c);
}

} // namespace


TEST_CASE("minimum and maxUniform match Foam's min and max")
{
    const BoxMesh m(4, 3, 2);
    auto e = Engine::create();
    e->setMesh(m.view());

    const std::vector<BcType> types(6, BcType::calculated);
    HostField a = makeField(m, "a", FieldKind::volScalar, types);
    HostField b = makeField(m, "b", FieldKind::volScalar, types);

    // Ties, signed zeros and the uniform value itself, where the operand
    // order of the ternaries shows
    const double small = 1e-15;
    a.internal[0] = -0.0;   b.internal[0] = 0.0;
    a.internal[1] = 0.0;    b.internal[1] = -0.0;
    a.internal[2] = 0.25;   b.internal[2] = 0.25;
    a.internal[3] = small;  b.internal[3] = 2*small;
    a.internal[4] = 0.5*small;
    a.patches[0].value[0] = -0.0;
    b.patches[0].value[0] = 0.0;

    e->addField(a.view());
    e->addField(b.view());

    const std::vector<double> va = values(a);
    const std::vector<double> vb = values(b);
    std::vector<double> rMin(va.size()), rMax(va.size()), rMax0(va.size());
    for (std::size_t i = 0; i < va.size(); i++)
    {
        rMin[i] = ofMin(va[i], vb[i]);
        rMax[i] = ofMax(va[i], small);
        rMax0[i] = ofMax(va[i], 0.0);
    }

    fieldOp(*e, FieldOp::minimum, "min(a,b)", "a", "b");
    REQUIRE(sameBits(download(*e, "min(a,b)", a), rMin));

    fieldOp(*e, FieldOp::maxUniform, "max(a,small)", "a", nullptr, small);
    REQUIRE(sameBits(download(*e, "max(a,small)", a), rMax));

    // With s = 0 the same as maxZero, signed zeros included
    fieldOp(*e, FieldOp::maxUniform, "max(a,0)", "a", nullptr, 0.0);
    fieldOp(*e, FieldOp::maxZero, "maxZero(a)", "a");
    REQUIRE(sameBits(download(*e, "max(a,0)", a), rMax0));
    REQUIRE(sameBits(download(*e, "maxZero(a)", a), rMax0));

    // minimum needs two scalar operands
    REQUIRE_THROWS_AS(fieldOp(*e, FieldOp::minimum, "x", "a"), Error);
}
