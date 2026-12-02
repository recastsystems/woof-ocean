# Third-party notices

This package's own code is Apache-2.0 (LICENSE, NOTICE). This file lists what is not ours.

## 1. Inside the wheels: the three programs

`gpuwm_ocean/libexec/gpuwm-ocean-remap`, `gpuwm-ocean-bathy` and `gpuwm-ocean-zbins` are built from
`rust/remap`, `rust/bathy` and `rust/zbins`. They use no external crates (each `Cargo.lock` lists the program alone).
Like every Rust program, each has the Rust standard library compiled into it, and on
Windows the C start-up code and runtime of the toolchain that linked it. Nothing else is
inside a wheel that is not this package's own.

| Component | In which wheel | Licence | Holder |
|---|---|---|---|
| Rust standard library (`std`, `core`, `alloc`) and the crates it is built from, among them `compiler_builtins`, `libc`, `hashbrown`, `backtrace` with `addr2line`, `gimli`, `object`, `miniz_oxide` and `adler2`, `rustc-demangle`, `memchr`, `cfg-if`, `unwind` | Linux and Windows | MIT OR Apache-2.0 (a few of the crates also offer Zlib or 0BSD); taken here under Apache-2.0, whose text is LICENSE | The Rust Project contributors and the crates' authors; the full list is the `COPYRIGHT` file of the Rust release used for the build (build.json and the CI log name it) |
| Parts of LLVM's compiler-rt inside `compiler_builtins` | Linux and Windows | Apache-2.0 WITH LLVM-exception (older parts: MIT or the University of Illinois/NCSA licence) | The LLVM Project contributors |
| mingw-w64 runtime (start-up code and import libraries) | Windows wheel | Zope Public License 2.1 for the runtime, with public-domain and other permissive parts as its `COPYING.MinGW-w64-runtime.txt` lists | The mingw-w64 project contributors |
| LLVM libunwind and compiler-rt builtins, linked statically | Windows wheel | Apache-2.0 WITH LLVM-exception | The LLVM Project contributors |

mingw-w64 notice, as its licence asks of a binary distribution: "This product includes
software developed by the mingw-w64 project."

The published Windows wheel is built with the Rust target `x86_64-pc-windows-gnullvm` and the
llvm-mingw toolchain (the `wheel-windows` job of `.github/workflows/ci.yml`), which is what the
rows above describe. It is not built with `x86_64-pc-windows-gnu`: that target links parts of
GCC's runtime library into the program, and the release build refuses it. A wheel built on
Windows itself with the MSVC target instead links Microsoft's C runtime statically, under the
Visual Studio licence terms, which allow that; such a wheel is for local use and is not
what is published. The Windows programs use the Universal C Runtime that is part of Windows 10
and newer, and carry no copy of it.

The Linux programs link the system C library (glibc 2.28 or newer) at run time and carry no
copy of it.

## 2. Not in the wheels: installed beside the package by pip

These are dependencies, each under its own licence. None of their code is in this package.

| Package | When | Licence |
|---|---|---|
| gpuwm (`gpuwm.ad`: derivative launcher, checkpoint schedule, check definitions; the generator `cuda-ad-gen` that wrote `kernels/generated`) | always | Apache-2.0 |
| NumPy | always | BSD-3-Clause |
| CuPy, with NVIDIA's CUDA runtime compiler (NVRTC) and nvJitLink wheels | `[gpu-cu13]` | CuPy: MIT. The NVIDIA wheels: NVIDIA's proprietary CUDA licence; they are downloaded from the package index by pip, not redistributed here |
| netCDF4, pygrib | `[real]` | MIT |
| Matplotlib | `[maps]` | Matplotlib licence (PSF-based) |
| pytest | `[test]` | MIT |

## 3. Inside the wheels: one data table

| File | What | Licence | Holder and citation |
|---|---|---|---|
| `gpuwm_ocean/data/rivers-dai2017.tsv` | monthly river flow at the mouths of 921 rivers (the experimental river runoff, `init --runoff dai2017`; off by default) | Creative Commons Attribution 4.0 International (https://creativecommons.org/licenses/by/4.0/) | Dai, A. (2017, updated 2019), Dai and Trenberth Global River Flow and Continental Discharge Dataset, NSF NCAR GDEX d551000, doi:10.5065/D6V69H1T. Changed: monthly means over the latest 30 years with data, times the source's mouth-to-gauge ratio; tributaries marked (NOTICE, `tools/make_rivers.py`) |

`gpuwm_ocean/data/straits.tsv` holds surveyed strait widths and sill depths, each row citing the
paper it is read from (facts, not a copied data set).

## 4. Not in the wheels: data downloaded at the user's request

`gpuwm-ocean fetch` (and `real`) download public NOAA files; none is bundled. NOTICE lists
them with their citations: ETOPO 2022, World Ocean Atlas 2023, OISST v2.1 and GFS. They are
works of the United States government.

## 5. Published methods the code is written from

No source code of another ocean or sea-ice model is included. Each kernel file cites the
papers it is written from (docs/ocean.md lists them). The checkpoint
schedule is gpuwm's, written from Griewank (1992) and Griewank and Walther (2000).
