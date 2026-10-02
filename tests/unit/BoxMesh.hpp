// Synthetic single-block hex mesh with blockMesh's numbering, for unit
// tests that must not depend on OpenFOAM.
//
// Cells are numbered i fastest, then j, then k. Internal faces are in
// upper-triangular order (by owner, then neighbour). Patches: xMin, xMax,
// yMin, yMax, zMin, zMax (any of them may be made 'empty').

#pragma once

#include <array>
#include <string>
#include <vector>

#include "gpufv/MeshView.hpp"

namespace gpufv::test
{

class BoxMesh
{
public:

    label nx, ny, nz;
    double dx, dy, dz;

    std::vector<label> owner, neighbour;
    std::vector<double> C, V, bmin, bmax;
    std::vector<double> Sf, magSf, Cf, w, dc, nodc, corr;

    std::vector<std::string> patchNames, patchTypes;
    std::vector<PatchView> patches;
    label nInternalFaces = 0;

    BoxMesh
    (
        const label nx_, const label ny_, const label nz_,
        const double Lx = 1, const double Ly = 1, const double Lz = 1,
        const std::array<bool, 6> emptyPatch = {}
    )
    :
        nx(nx_), ny(ny_), nz(nz_),
        dx(Lx/nx_), dy(Ly/ny_), dz(Lz/nz_)
    {
        const label nCells = nx*ny*nz;

        for (label c = 0; c < nCells; c++)
        {
            const label i = c % nx;
            const label j = (c/nx) % ny;
            const label k = c/(nx*ny);
            C.insert(C.end(), {(i + 0.5)*dx, (j + 0.5)*dy, (k + 0.5)*dz});
            V.push_back(dx*dy*dz);
            bmin.insert(bmin.end(), {i*dx, j*dy, k*dz});
            bmax.insert(bmax.end(), {(i + 1)*dx, (j + 1)*dy, (k + 1)*dz});
        }

        // Internal faces: for each cell, faces to higher neighbours in
        // ascending neighbour order (+x, +y, +z)
        for (label c = 0; c < nCells; c++)
        {
            const label i = c % nx;
            const label j = (c/nx) % ny;
            const label k = c/(nx*ny);

            if (i + 1 < nx) addInternal(c, c + 1, 0);
            if (j + 1 < ny) addInternal(c, c + nx, 1);
            if (k + 1 < nz) addInternal(c, c + nx*ny, 2);
        }
        nInternalFaces = label(neighbour.size());

        const char* names[6] = {"xMin", "xMax", "yMin", "yMax", "zMin", "zMax"};
        for (int p = 0; p < 6; p++)
        {
            const int dir = p/2;
            const bool high = p % 2;
            const label start = label(owner.size());

            for (label c = 0; c < nCells; c++)
            {
                const label ijk[3] = {c % nx, (c/nx) % ny, c/(nx*ny)};
                const label n[3] = {nx, ny, nz};
                if (ijk[dir] == (high ? n[dir] - 1 : 0))
                {
                    addBoundary(c, dir, high);
                }
            }

            patchNames.push_back(names[p]);
            patchTypes.push_back(emptyPatch[p] ? "empty" : "patch");
            patches.push_back
            (
                PatchView
                {
                    nullptr, nullptr, start, label(owner.size()) - start
                }
            );
        }

        for (int p = 0; p < 6; p++)
        {
            patches[p].name = patchNames[p].c_str();
            patches[p].type = patchTypes[p].c_str();
        }
    }

    MeshView view() const
    {
        MeshView v;
        v.nCells = nx*ny*nz;
        v.nInternalFaces = nInternalFaces;
        v.nFaces = label(owner.size());
        v.nPatches = label(patches.size());
        v.owner = owner.data();
        v.neighbour = neighbour.data();
        v.patches = patches.data();
        v.cellCentres = C.data();
        v.cellVolumes = V.data();
        v.cellBoundsMin = bmin.data();
        v.cellBoundsMax = bmax.data();
        v.faceAreas = Sf.data();
        v.faceMagAreas = magSf.data();
        v.faceCentres = Cf.data();
        v.weights = w.data();
        v.deltaCoeffs = dc.data();
        v.nonOrthDeltaCoeffs = nodc.data();
        v.nonOrthCorrectionVectors = corr.data();
        return v;
    }

    label nCells() const
    {
        return nx*ny*nz;
    }

    label nFaces() const
    {
        return label(owner.size());
    }

    label nBoundaryFaces() const
    {
        return nFaces() - nInternalFaces;
    }

private:

    double area(const int dir) const
    {
        return dir == 0 ? dy*dz : dir == 1 ? dx*dz : dx*dy;
    }

    double spacing(const int dir) const
    {
        return dir == 0 ? dx : dir == 1 ? dy : dz;
    }

    void addInternal(const label own, const label nei, const int dir)
    {
        owner.push_back(own);
        neighbour.push_back(nei);
        addFaceGeometry(own, dir, true, 1/spacing(dir), 0.5);
    }

    void addBoundary(const label own, const int dir, const bool high)
    {
        owner.push_back(own);
        addFaceGeometry(own, dir, high, 2/spacing(dir), 1);
    }

    void addFaceGeometry
    (
        const label own,
        const int dir,
        const bool positive,
        const double deltaCoeff,
        const double weight
    )
    {
        double s[3] = {0, 0, 0};
        s[dir] = positive ? area(dir) : -area(dir);
        Sf.insert(Sf.end(), {s[0], s[1], s[2]});
        magSf.push_back(area(dir));

        double cf[3] = {C[3*own], C[3*own + 1], C[3*own + 2]};
        cf[dir] += (positive ? 0.5 : -0.5)*spacing(dir);
        Cf.insert(Cf.end(), {cf[0], cf[1], cf[2]});

        w.push_back(weight);
        dc.push_back(deltaCoeff);
        nodc.push_back(deltaCoeff);
        corr.insert(corr.end(), {0.0, 0.0, 0.0});
    }
};

} // namespace gpufv::test
