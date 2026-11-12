// GPUFV_SPEEDUP: switches of the step-cost reductions of 2026-10-19
// (proposals P2, P3, P4, P5 and P7 of propostas/2026-10-18-propostas-
// velocidade-solver.md). Each bit selects one group; every group gives the
// same results bit for bit (benchmarks/EB_3D_coarse/ab_melt.sh), only fewer
// launches, passes or divisions. Default: all on; 0 is the earlier path.
//
//   1  P2 alpha step: no dead alphaPhi2/alpha2/alpha10 updates in the
//      sub-cycles, flux updates in place, the end of the predictor in one
//      pass
//   2  P3 pressure corrector: HbyA, phiHbyA and phi/U in fused passes,
//      assignValues in one kernel, p only when read (writes, get_field)
//   4  P4 linear solvers: the scalars of PBiCGStab/PCG and the normFactor
//      average once per iteration instead of a division per cell
//   8  P5 beam kernels: exact shortcuts that skip divisions, sqrt and exp
//      where their result is known (signed zeros, clamps)
//  16  P7 properties: updateProperties, correctMixture and the running
//      maxima in one pass each, ddte1 only when read; metal B's chains
//      (transport, fractions, density, surface tension) likewise
//  32  beamWeldFoam solid mode and zero beam power (2026-11-12): the
//      solid-mode steps that do not write skip the flow-only work
//      (momentum sources, gh, convection and viscous terms of zero flux);
//      a heat source of zero power is not recomputed
//
// Read once per process.

#pragma once

#include <cstdlib>

namespace gpufv
{

enum SpeedupBit : unsigned
{
    speedupAlpha = 1u,
    speedupPressure = 2u,
    speedupSolverScalars = 4u,
    speedupBeamShortcuts = 8u,
    speedupProperties = 16u,
    speedupSolid = 32u
};

//- The GPUFV_SPEEDUP bits (default 63: all)
inline unsigned speedupBits()
{
    static const unsigned bits = []
    {
        const char* e = std::getenv("GPUFV_SPEEDUP");
        return e ? unsigned(std::strtoul(e, nullptr, 0)) : 63u;
    }();
    return bits;
}

inline bool speedup(const SpeedupBit bit)
{
    return (speedupBits() & bit) != 0;
}

} // namespace gpufv
