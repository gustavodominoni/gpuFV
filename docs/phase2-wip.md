# Phase 2: done

Phase 2 is complete: results and acceptance in [status.md](status.md), and
the fused multiply-add rules every new kernel must follow in
[fma-contraction.md](fma-contraction.md).

Carried over to later phases:

- `beamWeldFoamDump` (instrumented copy for stage dumps): Phase 6.
- A melting-window CPU baseline (a later state of the user's run, or
  EB_3D_coarse) needs the user's go-ahead; see [baseline.md](baseline.md).
- Matrix objects are pooled and reused; fields created as operator results
  are created on first use. A time loop that repeats the same operator
  sequence therefore allocates nothing after its first step. This should be
  asserted in the Phase 4 solver tests.
