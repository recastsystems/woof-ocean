# gpuwm-ocean: installing, and checking an installation

## What it needs

| | |
|---|---|
| Card | One NVIDIA CUDA card. Everything runs in float64. The kernels are compiled at first use by NVRTC through CuPy: no CUDA toolkit and no C++ compiler are needed, only the card's driver. |
| Card memory | Measured: the README commands on the 5-degree grid peaked at 2,268 MiB and the card tests at 5,662 MiB; the release-size adjoint check on the real 1-degree case ran in 9.2 GB on a 16 GB card; a real 0.25-degree run has been made on a 96 GB card. The 0.25-degree adjoint of the stand-alone model has not been run (docs/adjoint.md). |
| Cards it has run on | sm_120 cards of 32, 16 and 96 GB (compute capability 12.0), and a 24 GB sm_89 card (compute capability 8.9: the 5-degree run, `adjoint-test`, `sensitivity` and the card tests). No other card family has been tried. |
| System | Linux x86-64 with glibc 2.28 or newer (wheel tag `manylinux_2_28_x86_64`), or Windows on x86-64 (`win_amd64`). On any other system, pip builds from the source distribution, which needs Rust's `cargo`. |
| Python | 3.11 or newer. |
| gpuwm | `gpuwm>=3.0.8,<3.1` (pip installs it). Its `gpuwm.ad` module runs the derivative kernels; a forward run does not import it. |
| Host memory | Building a real case takes a few GB; 0.25 degree takes the most. |
| Network | Only for `fetch` and `real`: under 1 GB from NOAA, once (below). A run needs none. |

## Install

```
pip install "recast-woof-ocean[gpu-cu13,maps]"
```

The extras:
- `gpu-cu13`: CuPy and NVIDIA's runtime compiler for CUDA 13, through `gpuwm[gpu-cu13]`;
- `maps`: empty, kept so older install lines work. Maps are drawn by gpuwm's Rust renderer,
  which comes with gpuwm;
- `real`: netCDF4 and pygrib, for real-Earth cases (`fetch`, `init`, `real`);
- `test`: pytest.

A wheel holds everything the model runs: the forward kernels, the generated tangent-linear
and adjoint kernels, and three small programs under `gpuwm_ocean/libexec`
(`gpuwm-ocean-remap` builds the remapping weights, `gpuwm-ocean-bathy` builds a real-Earth
grid, `gpuwm-ocean-zbins` converts the RTOFS analysis). The programs are Rust with no external crates; THIRD-PARTY-NOTICES.md says what a
compiled program contains.

**From the source distribution** (any other platform, or `pip install --no-binary`): pip runs
`setup.py`, which builds the three programs with `cargo` and stops with a message if `cargo` is
not installed. Install Rust from https://rustup.rs first. Nothing else is compiled.

**From a checkout:**

```
python tools/build_programs.py          # the three programs, into gpuwm_ocean/libexec
pip install -e ".[gpu-cu13,maps,real,test]"
```

## Check the installation

These are the README's commands. Times are for a recent card and include compiling.

```
gpuwm-ocean --version
gpuwm-ocean run --grid idealized-5deg --days 2 --out run5 --maps        # seconds; prints "finite": true
gpuwm-ocean adjoint-test --grid idealized-5deg                         # a few minutes; exit 0
gpuwm-ocean sensitivity --grid idealized-5deg --steps 6 --spinup-steps 1440 \
    --response sst:35,60,300,350 --out sens5                           # check.outcome "confirmed"
```

- `run` writes `run5/run.json` (budgets, wall time, the sha256 of the end state) and, with
  `--maps`, five maps of the start and five of the end. Open the maps.
- `adjoint-test` exits 0 only when every check passes (G1, G2 for the whole model and per
  kernel, G3 in every window, G4, checkpoints) and exits 1 naming the ones that did not.
- `sensitivity` exits 3 when its own finite-difference check refutes the map or cannot judge a value (every size switched, or at the floor); its last line says the perturbation size below which the map holds.

**Repeatable on one system, not across systems.** A run repeats to the byte on the same
system and card type (`run.json` carries the sha256 of the end state). Linux and Windows do
not give the same bytes: the grid and mesh are computed with each system's own math library,
so the remapping weights already differ in their last bits (measured on the 5-degree grid:
the same audit, different bytes). On Windows the package has been installed and its programs
and card-free doors run; **no model run has been made on a Windows card.**

**Across card types: the same bytes only with `--strict`.** By default the kernels are compiled
with fused multiply-adds, which each card architecture contracts in its own way, so the default end
state differs between card types in its last bits. `--strict` compiles without contraction (and with
IEEE divide and square root) and gives the same bytes on both card types measured. The end-state
sha256 of `gpuwm-ocean run --grid idealized-5deg --days 2` in 0.1.1 (Linux, gpuwm 3.0.11):

| Card | default (the fast forward path) | `GPUWM_OCEAN_FAST=0` (the reference kernels) | `--strict` |
|---|---|---|---|
| a 16 GB sm_120 card | `098aa7657520c04fc63077336ab58c53ea9ba9e7f4c496b013f5cc7e0fc826cc` | `4c302336d1126f77d5f409866e2fb689937c828101fbad602899eb206f91c1a4` | `aeedc063d44a8c1fe92aa993b3f3748901f53a80a825c74182b1ca8007c9e977` |
| a 24 GB sm_89 card | `9515ef712c8ad0914d5cbd9b02bf47fee933f25847574d3f92206134535013ac` | `c336324cf1377914f85bbb7c70cf6ce45338dd28d9a7c2a7ca4def65cd21faa9` | `aeedc063d44a8c1fe92aa993b3f3748901f53a80a825c74182b1ca8007c9e977` |

The `GPUWM_OCEAN_FAST=0` and `--strict` columns are 0.1.0's default and strict end states, byte for
byte. The default column changed in 0.1.1 with the default forward (docs/options.md).

`tools/release_gate.py` compares no end state across cards: each of its checks is made on the card
it runs on.

The package's tests, from a checkout or from the `tests/` folder of the source distribution:

```
python -m pytest -m "not gpu" -q        # no card needed: packaging, mesh, grid, remap, doors, text
python -m pytest -m gpu -q              # on a card; several minutes
```

## Environment variables

| Name | What it does |
|---|---|
| `GPUWM_OCEAN_DATA` | Where fetched data and cached remapping weights go (default `~/.cache/gpuwm-ocean`). `--data` overrides it per command. |
| `GPUWM_OCEAN_LIBEXEC` | A folder to look in first for the three programs (for a local build). |
| `GPUWM_NUMERICS` | `--strict` sets it to `strict` before anything is compiled (no contraction, IEEE divide and square root). A proof mode; slower. Not something to set by hand. |

## A machine with no network

A run needs no network. A real-Earth case needs the files `fetch` downloads; on a machine
without access, run `gpuwm-ocean fetch --date YYYY-MM-DD --data DIR` elsewhere and copy `DIR`
across, or put the files there by hand:

| File under `DIR` | From |
|---|---|
| `fixed/ETOPO_2022_v1_60s_N90W180_bed.nc` | NOAA NCEI, ETOPO 2022, 60 arc-second bed elevation |
| `fixed/woa23_decav91C0_t00_01.nc`, `..._s00_01.nc` | NOAA NCEI, World Ocean Atlas 2023, 1 degree, 1991-2020, annual temperature and salinity |
| `fixed/woa23_decav91C0_tMM_01.nc`, `..._sMM_01.nc` | the same, for the month `MM` of the start |
| `dated/YYYYMMDD/oisst.nc` | NOAA OISST v2.1, the day's file (`oisst-avhrr-v02r01.YYYYMMDD.nc`, or the preliminary one) |
| `dated/YYYYMMDD/gfs.t00z.pgrb2.1p00.f006`, `f012`, `f018`, `f024` | NOAA GFS, 1 degree, the 00 UTC cycle of the day |
| `dated/YYYYMMDD/manifest.json` | written by `fetch`: each file's address and sha256 |

The exact addresses are at the top of `gpuwm_ocean/data/fetch.py`. `fetch` checks ETOPO, the
annual WOA23 files and the November WOA23 files against the sha256 values in
`gpuwm_ocean/data/pins.json`; the other months and the dated files are not pinned, and their
sha256 is recorded in `manifest.json`. `init` reads `manifest.json`, so a hand-made folder
needs one (`{"date": "YYYY-MM-DD", "files": {}}` is enough).

NOAA's servers refuse or drop long transfers at times. `fetch` tries up to eight times and
resumes a broken transfer where it stopped; the ETOPO file is the one that has needed the
retries.

## Building the files of a release

`tools/build_release.py` makes the three files of a release and checks them; it publishes
nothing. The `wheel` and `wheel-windows` jobs of `.github/workflows/ci.yml` run it, and
`wheel-windows-test` installs the Windows wheel on Windows and runs the tests that need no card.

```
# Linux, inside quay.io/pypa/manylinux_2_28_x86_64 with cargo on PATH:
python tools/build_release.py --out dist-linux
# Windows, with the source distribution the Linux run made:
python tools/build_release.py --out dist-windows --sdist dist-linux/<name>-<version>.tar.gz
```

The published Windows wheel is built on Linux from that same source distribution (`--plat
win_amd64 --cargo-target x86_64-pc-windows-gnullvm`, with the llvm-mingw linker on PATH); the
second command above builds one natively for local use. Each run builds the wheel from
the source distribution and refuses the result unless: the platform tag is right; the two
programs are in it and can run there (auditwheel's manylinux check on Linux; on Windows, an
import table that names only libraries Windows provides); every package file of the source
distribution is in the wheel; and the command entry, licence files, name and version are
right. `SHA256SUMS` and `build.json` are written beside the files.

The distribution's name is one line of `pyproject.toml`; `python tools/set_name.py NAME`
rewrites it and the install lines of the docs together.
