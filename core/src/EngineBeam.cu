// beamWeldFoam's physics on the engine: the beam heat source (heatSource.C).
//
// libbeamWeldFoam.so is compiled without FMA (plain -O3 for x86-64), so
// every operation of its own expressions is rounded on its own here
// (__dmul_rn, __dadd_rn, ...), in the release build as in the oracle build.

#include "EngineImpl.hpp"

#include <string>

#include "device/Cuda.hpp"

namespace gpufv
{
namespace detail
{

label EngineImpl::beamHeatSource(const BeamHeatSourceCall& call)
{
    requireMesh("beamHeatSource");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const char* what = "beamHeatSource";

    const Field& alpha = namedField(call.alpha, what);
    const Field& yDim = namedField(call.yDim, what);
    if
    (
        alpha.kind != FieldKind::volScalar
     || yDim.kind != FieldKind::volScalar
    )
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "beamHeatSource: alpha and yDim must be vol scalars"
        );
    }
    const Columns* columns = mesh_->columns();
    if (!columns || columns->summary.axis != Axis::y)
    {
        throw Error
        (
            ErrorCode::invalidState,
            "beamHeatSource: build the columns along y first (buildColumns)"
        );
    }

    const int r = resultField(call.result, FieldKind::volScalar, {&alpha, &yDim});
    Field& R = field(r);

    const MeshPtrs m = mesh_->ptrs();
    const label n = m.nCells;
    const label nCols = columns->summary.nColumns;
    const label* off = mesh_->columnOffsetsDevice();
    const label* cells = mesh_->columnCellsDevice();
    const scalar* a = alpha.internal.data();
    const scalar* yd = yDim.internal.data();
    scalar* s = R.internal.data();

    // sourceTerm_ = 0
    parallelFor(n, [=] __device__ (const label c) { s[c] = 0; }, stream_);

    deposits_.resize(1);
    label* count = deposits_.data();
    GPUFV_CUDA_CHECK(cudaMemsetAsync(count, 0, sizeof(label), stream_));

    const scalar cutoff = call.cutoff;
    const scalar Q = call.Q;
    const scalar focY = call.focY;
    const scalar xc = call.xc;
    const scalar zc = call.zc;
    const scalar ha = call.a;
    const scalar YR = call.YR;
    // constant::mathematical::pi
    const scalar pi = 3.14159265358979323846;

    parallelFor
    (
        nCols,
        [=] __device__ (const label col)
        {
            // The first cell of the column (ascending y) above the cutoff
            label hit = -1;
            for (label i = off[col]; i < off[col + 1]; i++)
            {
                if (a[cells[i]] > cutoff)
                {
                    hit = cells[i];
                    break;
                }
            }
            if (hit < 0 || !(yd[hit] > 1e-12))
            {
                return;
            }

            const scalar x = m.Cx[hit];
            const scalar y = m.Cy[hit];
            const scalar z = m.Cz[hit];

            // w = HS_a*sqrt(1.0 + sqr((y - focnow)/Y_R))
            const scalar q = __ddiv_rn(__dsub_rn(y, focY), YR);
            const scalar w =
                __dmul_rn(ha, __dsqrt_rn(__dadd_rn(1.0, __dmul_rn(q, q))));

            // (2.0*Qnow/(sqr(w)*pi))
            //  *exp(-2.0*(sqr((x - xc)/w) + sqr((z - zc)/w)))
            const scalar pre =
                __ddiv_rn(__dmul_rn(2.0, Q), __dmul_rn(__dmul_rn(w, w), pi));
            const scalar u = __ddiv_rn(__dsub_rn(x, xc), w);
            const scalar v = __ddiv_rn(__dsub_rn(z, zc), w);
            const scalar arg =
                __dmul_rn(-2.0, __dadd_rn(__dmul_rn(u, u), __dmul_rn(v, v)));

            // .../yDim_
            s[hit] = __ddiv_rn(__dmul_rn(pre, ::exp(arg)), yd[hit]);
            atomicAdd(reinterpret_cast<int*>(count), 1);
        },
        stream_
    );

    label hostCount = 0;
    GPUFV_CUDA_CHECK
    (
        cudaMemcpyAsync
        (
            &hostCount, count, sizeof(label), cudaMemcpyDeviceToHost, stream_
        )
    );
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return hostCount;
}

} // namespace detail
} // namespace gpufv
