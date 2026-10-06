# FMA contraction in the OpenFOAM 13 package

## Finding

The installed OpenFOAM 13 is the openfoam.org Debian package (`openfoam13`,
build 20260624). It was compiled for **x86-64-v3**:

- `libfiniteVolume.so` contains about 9,400 `vfmadd`/`vfmsub`/`vfnmadd`
  instructions and AVX2/BMI2 code;
- it contains no legacy SSE2 arithmetic.

This is true even though OpenFOAM's wmake rules only say `-O3`. The package
was therefore built by GCC with FMA enabled and the default
`-ffp-contract=fast`. Inside each compiled loop, a product feeding an
addition or subtraction is fused into one `fma` with a single rounding.

The plan assumed an FMA-free OpenFOAM, which would make a no-FMA GPU build
bitwise identical. That premise is false here. To reproduce OpenFOAM
bitwise, the GPU kernels evaluate **exactly the fused forms the package's
code uses**, with explicit `fma()` calls. Both core builds evaluate these as
written. The oracle build (`--fmad=false`) fuses nothing else, which
matches OpenFOAM wherever it does not fuse.

The probes are in `tools/fmaprobe/` (run them with `tools/fmaprobe/run.sh`).
The helpers live in `core/src/fv/FvMath.cuh`.

## Which form, where

GCC's choice depends on the expression and on how the loop was compiled
(vectorized or scalar, and inlining/CSE context). Notation for a three-term
sum `a0*b0 + a1*b1 + a2*b2`:

- **A** = `fma(a2, b2, fma(a0, b0, a1*b1))`: the first product is fused.
  This is `dot3First`.
- **B** = `fma(a2, b2, fma(a1, b1, a0*b0))`: left to right. This is
  `dotSeq`.
- **N** = not fused.

| OpenFOAM code | Form |
|---|---|
| `lambda*(P - N) + N`, i.e. `fvc::interpolate` and `dotInterpolate` (all schemes) | fused |
| `linearInterpolate` (used by `fvc::average(vf)`) | **not** fused |
| `Sf & U_f` in `dotInterpolate`'s internal-face loop (indirect addressing) | A |
| `v & v` in contiguous per-patch field loops (`pSf & pvf`, `n & gGrad`) | B, except the scalar epilogue (below) |
| `magSqr(vectorField)` (totalPressure) | B, except the scalar epilogue |
| `(Cf - C) & grad` in linearUpwind; `d & gradc` in the NVD limiter | A |
| `tensor & vector`, `vector & tensor` (all loops seen) | A |
| `transform(symmTensorField, v)`: basicSymmetry, directionMixed | A |
| `transform(tensor, v)`: symmetryPlane (one rotation per patch) | B, except the scalar epilogue |
| `transform(R, T)` for tensor values (both kinds) | A inner, A outer |
| `det(tensor)` | `fma(-(xz*yy), zx, fma(-(xy*yx), zz, fma(-(xx*yz), zy, fma(xz*yx, zy, fma(xx*yy, zz, (xy*yz)*zx)))))` |
| `inv(tensor)` cofactors `a*b - c*d` | `fma(-c, d, a*b)`, except zz: `xx*yy - yx*xy` not fused (both products shared with `det`) |
| `inv(...) & surfaceSum(...)` in `fvc::reconstruct` | N |
| `magSqr(tensor)` | first fused, then a running `fma` |
| `gradf`: `igGrad[own] += Sf*ssf`, `igGrad[nei] -= Sf*ssf` | `fma(±Sf, ssf, g)` |
| scalar `lduMatrix::H`: `H -= L*psi` | `fma(-L, psi, H)` |
| vector `lduMatrix::H` | N |
| `lduMatrix::faceH`: `U*psi_u - L*psi_l` (`fvMatrix::flux`) | N |
| `fvMatrix::setReference`: `source += diag*value` | fused |
| limited weights: `lim*w + (1 - lim)*pos0(phi)` | `fma(lim, w, (1 - lim)*pos0)` |
| NVD `r`: `2*(gradcf/gradf) - 1` | `fma(2, q, -1)` |
| field algebra (`a*b` then `+ c` as separate field operations) | N: each operation is its own loop |
| `lduMatrix::Amul`: `Apsi[u] += lower*psi[l]` | `fma(L, psi, A)` |
| `lduMatrix::residual`: `rA = source - diag*psi`, then `rA[u] -= lower*psi[l]` | `fma(-D, psi, b)`, then `fma(-L, psi, r)` |
| `sumProd<scalar>` (compiled into libOpenFOAM, used by `gSumProd`) | products rounded and added in order; the **last product of an odd count fused** |
| `sumSqr` (inlined into PBiCGStab) | products rounded in the 4-wide body; the up to 3 remaining **fused** |
| `sumMag`, `sum` | sequential, nothing to fuse |
| PCG: `pA = wA + beta*pA`; `psi += alpha*pA`; `rA -= alpha*wA` | `fma(beta, pA, wA)`; `fma(alpha, pA, psi)`; `fma(-alpha, wA, rA)` |
| PBiCGStab: `pA = rA + beta*(pA - omega*AyA)` | `fma(beta, fma(-omega, AyA, pA), rA)` |
| PBiCGStab: `sA = rA - alpha*AyA`; `psi += alpha*yA` (converged on sA) | `fma(-alpha, AyA, rA)`; `fma(alpha, yA, psi)` |
| PBiCGStab: `psi += alpha*yA + omega*zA`; `rA = sA - omega*tA` | `psi + fma(alpha, yA, omega*zA)`; `fma(-omega, tA, sA)` |
| DILU/DIC sweeps: `wA[u] -= rD[u]*lower*wA[l]` | `fma(-(rD*L), w, wA)` |

The Krylov forms come from `tools/fmaprobe/krylov_*.C` (`tools/fmaprobe/run.sh krylov`) and from the disassembly of `PBiCGStab::solve` in libOpenFOAM.so. The disassembly showed which reductions are inlined (`sumSqr`, `sumMag`) and which call the library (`sumProd<double>`). The forms of a reduction differ between its vectorized body and its scalar tail, so they depend on the array length.

### Scalar epilogue of vectorized per-patch loops

GCC vectorizes contiguous field loops with AVX2 (4 doubles), then with a
2-wide epilogue, and computes a final odd element in scalar code.

For operations whose vectorized form is B, the scalar element uses **A**.
Over a patch field this element is the **last face of a patch with an odd
number of faces**. `MeshPtrs::boundaryFaceTail` marks these faces, and
`dotPatch` and the symmetryPlane and totalPressure code apply the rule.

The rule was confirmed on a 15-face patch: faces 0–11 (4-wide body) and
12–13 (2-wide epilogue) use B, and face 14 uses A.

## How the forms were determined

1. **Probes** (`tools/fmaprobe/`, built into `build/probe/`). OpenFOAM's own
   inline operators and field-function templates
   were compiled into one translation unit with the package's flags
   (`g++ -O3 -march=x86-64-v3`). The candidate forms were written with
   explicit `std::fma` in a second unit built with `-ffp-contract=off`. Each
   form was then compared bitwise on random data. Non-template library
   functions, such as `inv(tensorField)`, were called directly from
   `libOpenFOAM.so`.
2. **`gpuFVOracle -diagnose`.** This recomputes selected operations on the
   host from OpenFOAM's intermediates, using each candidate form, and
   reports which one reproduces the package's actual output. This is how
   reconstruct, faceH, vector H and linearInterpolate were settled.
3. **`tests/run_oracle.sh`.** This is the final arbiter. Every operator is
   compared bitwise against the package on four meshes.

## Consequences for new kernels

When porting an OpenFOAM expression:

- **Explicit loops.** If it is a single expression inside an explicit
  OpenFOAM loop, decide its fused form: use the table above, or probe it
  with `-diagnose` / a two-unit probe. Then write it with `fmaOF`,
  `dot3First`, `dotSeq` or `dotPatch`.
- **Field algebra.** For an OpenFOAM field-algebra chain (`a*b + c` across
  separate field operations), write it unfused. The oracle build then
  reproduces it.
- **Verification.** Add the operator to `gpuFVOracle` and require bitwise
  agreement in the oracle build.
