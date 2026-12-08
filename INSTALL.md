# Installing gpuFV

This guide sets up gpuFV on a new machine: Windows with WSL 2 (the tested
setup) or native Linux, an NVIDIA GPU, and OpenFOAM 13. Everything gpuFV
builds or downloads stays inside its own folder (`~/gpuFV`), and nothing here
needs `sudo` except installing OpenFOAM.

Tested on Ubuntu 26.04 under WSL 2 with an RTX 40xx laptop GPU (Ada, compute
8.9) and an RTX 2080 Ti (Turing, compute 7.5).

## 1. What you need

| Item | Requirement |
|---|---|
| GPU | NVIDIA, compute capability 7.5 or newer is tested (RTX 20xx and later). Older cards from 5.2 (Maxwell, e.g. Quadro M4000) should work with the matching build, but are untested and much slower |
| NVIDIA driver | Windows driver 551.61 or newer (CUDA 12.4). Older drivers work only with a native build for your GPU, see step 4 |
| OS | Windows 10/11 with WSL 2 and Ubuntu, or Ubuntu on bare metal |
| OpenFOAM | OpenFOAM 13 (openfoam.org), installed in `/opt/openfoam13` |
| Disk | about 6 GB for the toolchain and build, plus space for runs (a few GB each) |
| Memory | 8 GB or more visible to WSL; building AmgX uses several GB per compile job |
| Tools | `git`, `curl` (both in a standard Ubuntu install) |

Maxwell and Pascal cards need CUDA 12.x (CUDA 13 dropped Maxwell), which the toolchain
below uses, and a driver of the R550 branch or newer. CUDA support under WSL on these
older cards is not confirmed; native Linux is the safer choice for them.

Do **not** install a Linux NVIDIA driver or the CUDA toolkit inside WSL. WSL
uses the Windows driver, and gpuFV brings its own CUDA 12.4 compiler (step 4).

## 2. WSL and Ubuntu (Windows only)

In an administrator PowerShell:

```powershell
wsl --install -d Ubuntu
```

Restart when asked, open Ubuntu from the Start menu and create your Linux user.
All commands from here on run in the Ubuntu shell.

## 3. OpenFOAM 13

```bash
sudo sh -c "wget -O - https://dl.openfoam.org/gpg.key > /etc/apt/trusted.gpg.d/openfoam.asc"
sudo add-apt-repository http://dl.openfoam.org/ubuntu
sudo apt update
sudo apt -y install openfoam13
```

Check it with `source /opt/openfoam13/etc/bashrc && foamRun -help`. On some
company networks the download stalls; run `sudo apt -y install openfoam13`
again and it continues.

## 4. Get gpuFV and build it

```bash
git clone https://github.com/gustavodominoni/gpuFV.git ~/gpuFV
cd ~/gpuFV
```

The repository is private: you need read access, and Git asks for your GitHub
user name and a personal access token instead of a password.

Choose the GPU architecture before building. The default is 89 (Ada). Set it
for your GPU in every shell where you build:

| GPU | `GPUFV_CUDA_ARCHS` |
|---|---|
| Quadro M-series, GTX 9xx (Maxwell; untested) | `52` |
| GTX 10xx, Quadro P-series (Pascal; untested) | `61` (P100: `60`) |
| RTX 20xx, Quadro RTX, T4 (Turing) | `75` |
| RTX 30xx, A-series (Ampere) | `86` (A100: `80`) |
| RTX 40xx, L4, Ada workstation cards | `89` (default) |

```bash
export GPUFV_CUDA_ARCHS=75     # example: RTX 2080 Ti
```

Then build, in this order:

```bash
scripts/setup_toolchain.sh     # once: CUDA 12.4 + GCC 12 in third_party/ (about 1 GB download)
scripts/build_amgx.sh          # once: NVIDIA AmgX into third_party/install (long; see below)
scripts/build_all.sh           # gpuFV core, session library and apps
```

- `setup_toolchain.sh` makes a project-local conda environment with micromamba.
  It does not touch `~/.bashrc` or any system package.
- `build_amgx.sh` runs 3 compile jobs by default (`GPUFV_AMGX_JOBS`). If WSL runs
  out of memory or the build is killed, use `GPUFV_AMGX_JOBS=1`.
- `build_all.sh` builds two versions of the core: release, and a bitwise "oracle"
  core used by the tests. Add `--no-oracle` to skip the second and save time.
- All outputs go to `platforms/`, `build/` and `third_party/`, which Git ignores.

**Older NVIDIA drivers.** A driver older than 551.61 cannot compile CUDA 12.4
code at run time. gpuFV then runs only if it was built natively for your GPU,
so `GPUFV_CUDA_ARCHS` must match the GPU exactly, for both `build_amgx.sh` and
`build_all.sh`. A mismatch shows up as "no kernel image is available" or a PTX
error at start-up.

## 5. Check the installation

```bash
source ~/gpuFV/etc/env.sh
gpuFVRun -help
bash benchmarks/stefan1D/run_gpu.sh
```

The last command meshes the small 1-D melting case in `cases/stefan1D`, runs
it on the GPU with `gpuFVRun -solver beamWeldFoam` and compares the melt front
with the analytic solution. "gpuFVRun failed" means the build or the GPU
set-up is wrong; the log is in `build/stefan1D_gpu/log.gpuFVRun`.

`source ~/gpuFV/etc/env.sh` is needed in every new shell used for gpuFV. It
also loads OpenFOAM 13 if the shell has not already done so. Nothing is
added to your start-up files; close the shell to undo it.

## 6. The graphical interface (optional)

The UI is a local web app that runs inside WSL and opens in the Windows browser.

```bash
bash ~/gpuFV/ui/scripts/setup_venv.sh      # once: Python environment in ui/.venv
bash ~/gpuFV/ui/run_ui.sh --background     # start
```

Open http://localhost:8765. The UI starts in dry-run mode: Start, Stop and the
queue only print their commands until you switch dry-run off. Use
`run_ui.sh --status` and `run_ui.sh --stop` to check and stop it. The UI needs
Python 3.14 (Ubuntu 26.04's default); see [ui/README.md](ui/README.md) for
everything else.

## 7. Running a case

```bash
source ~/gpuFV/etc/env.sh
cd /path/to/an/OpenFOAM/beamWeldFoam/case
gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1 &
```

gpuFV reads a normal beamWeldFoam case (`0/`, `constant/`, `system/`) and writes
time directories that ParaView and the OpenFOAM tools read as usual. While it
runs you can pause, resume or write by appending a line to
`gpuFV/commands.jsonl` in the case, for example `{"id":"1","command":"pause"}`.
Each run records its settings and events in `gpuFV/runs/<id>/`.

## 8. Updating

```bash
cd ~/gpuFV
git pull
export GPUFV_CUDA_ARCHS=75     # the same value as before, if not 89
scripts/build_all.sh
```

AmgX and the toolchain do not need rebuilding unless you change the GPU
architecture. If the machine cannot reach GitHub, make a bundle on a machine that
can (`git bundle create gpuFV.bundle main`), copy it over, then run
`git fetch gpuFV.bundle main:refs/remotes/origin/main && git merge --ff-only origin/main`.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| "no kernel image is available", PTX or `cudaErrorUnsupportedPtxVersion` | Rebuild AmgX and gpuFV with the right `GPUFV_CUDA_ARCHS`, or update the Windows NVIDIA driver |
| `nvidia-smi` hangs in WSL during a run (old drivers) | Don't call it during runs. Start the UI with `GPUFV_UI_GPU_POLL=0` so it doesn't poll the GPU |
| AmgX build killed, WSL restarts | `GPUFV_AMGX_JOBS=1`, or give WSL more memory in `%UserProfile%\.wslconfig` |
| `wmake: command not found` | `source ~/gpuFV/etc/env.sh` first; check that `/opt/openfoam13` exists |
| Runs stop overnight | Signing out of Windows or a Windows update restart stops WSL and the runs. Disconnecting Remote Desktop is fine. Set the PC never to sleep on AC power |
| Windows disk fills up | WSL's virtual disk only grows. Move finished runs off it, or compact the disk with `wsl --shutdown` followed by `Optimize-VHD` (Hyper-V) or `diskpart` |

## 10. Tests (developers)

`tests/run_all.sh` is the full regression suite. Several of its steps compare
against OpenFOAM's own beamWeldFoam on the tutorial case `EB_3D_coarse`, so
they need beamWeldFoam built under `~/OpenFOAM/<user>-13/beamWeldFoam` and the
reference data in `reference/` (not in the repository). Without them, the GPU
check in step 5 is the one to use.

## Removing gpuFV

Delete the folder: `rm -rf ~/gpuFV`. Nothing outside it was changed, apart
from the OpenFOAM package from step 3.
