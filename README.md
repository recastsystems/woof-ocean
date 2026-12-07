# gpuwm-ocean

An experimental, differentiable ocean and sea-ice model that runs on the GPU. The model is
written from published papers and is not bitwise to MOM6, CICE or any other model. It has
three parts:

- a hydrostatic, Boussinesq ocean on terrain-following levels (z* for the tracers, so heat and
  salt are conserved; a linear free surface for momentum), no momentum advection and K-profile
  mixing;
- elastic-viscous-plastic sea ice on a collocated grid, with a four-layer column;
- bulk air-sea and air-ice fluxes, with sampled conservative remapping.

A real-Earth case is driven by the analysed air: NOAA GFS near-surface air every 6 hours through
the run, prescribed, from which the bulk formulae take the surface fluxes ([docs/ocean.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/ocean.md),
"The air"). The idealized grids, `adjoint-test` and `sensitivity` are driven by a stand-in atmosphere: a
single-level air slab that relaxes to fixed targets, not an atmosphere model. An outside atmosphere
can replace either through the coupling interface ([docs/coupling.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/coupling.md)). The model runs in float64 on one CUDA card. Its tangent-linear and adjoint are
generated from its own kernels by gpuwm's `cuda-ad-gen`, and they are checked against finite
differences of the model itself.

**It is not a forecast model.** Its sea-surface temperature and sea ice have been compared with
NOAA's daily OISST analyses over three 30-day months at 1 degree, and nothing else has been judged
against observations; [docs/ocean.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/ocean.md) says what it does and does not do.

```
pip install "recast-woof-ocean[gpu-cu13,maps]"
gpuwm-ocean doctor
gpuwm-ocean run --grid idealized-5deg --days 2 --out run5 --maps
gpuwm-ocean adjoint-test --grid idealized-5deg
gpuwm-ocean sensitivity --grid idealized-5deg --steps 6 --spinup-steps 1440 \
    --response sst:35,60,300,350 --out sens5
```

`sensitivity` checks every map against finite differences of the forward model, at its
largest values, at the values outside the response box that can be seen on the map, and along
the whole gradient, and refuses a map the check refutes (exit 3, no map drawn). Over longer
windows the tangent-linear model can grow far faster than the model's own response, and the
check then refutes the map; `--mixing held` (approximate: the mixing held at the run's values
in the derivative) is the option for longer windows. [docs/adjoint-guide.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/adjoint-guide.md) has the table of
windows; [docs/adjoint.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/adjoint.md) has the measurements.

`doctor` says whether a run can start here: the card, its driver and compute capability, the
CuPy and gpuwm versions, the card memory free against what each grid's commands need, the data
folder, and the forward a run would take; it exits 1 with the reason when a run could not start.
`run` and `real` name their forward in one line on stderr, print one line for each batch of
maps (`--verbose` shows the renderer's own lines), and write `restart.npz`; the first fast run on
a card also says, in one line, that it compiled its kernels (CuPy keeps them for later runs).

For real-Earth cases, add the `[real]` extra (netCDF4). One command fetches the public
inputs, builds the case, runs it and draws maps every 10 days:

```
gpuwm-ocean real --date 2025-11-08 --res 1 --days 30 --air-days 60 --out month1
gpuwm-ocean run --restart month1/restart.npz --days 30 --out month2
```

(or step by step: `gpuwm-ocean fetch`, `gpuwm-ocean init`, `gpuwm-ocean run --case`). The second
line continues the month for another 30 days (`--air-days 60` gave the case the air of both): a
run continued from its `restart.npz` is the run that was never stopped, to the byte
([restarts](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/grids-and-start.md#restarts)). NOAA data are downloaded only when a command
asks for them; none is bundled (see NOTICE). The air for the days of the run comes from each day's
GFS cycle; a day not yet analysed (the run goes past today) takes the newest GFS forecast, and past
its last hour (16 days) that hour is held, so a run into the future is a forecast with GFS's
forecast air, not with analyses.

Any start day works whose inputs NOAA has posted: the day's OISST v2.1 file appears the next day
at about 14:30 UTC (preliminary; the final file about 15 days after the day), and the 00 UTC GFS
files by about 03:45 UTC the same day. To check a run against the observed analysis of each of
its days, choose a start whose last day is past: the two months above, 8 November 2025 to 7
January 2026, have the final analysis of every day. `fetch` refuses a day that is not posted yet
and says when it normally appears.

Since 0.1.1, `run` and `real` step the model with the fast forward path: fused float64
kernels launched as CUDA graphs. Against the reference kernels (the forward of 0.1.0) the
forecast differs at round-off, about as far as a one-ulp change of the starting temperature
moves it. On a 16 GB sm_120 card the real 1 degree case of 2026-11-08 took 6.5 ms a step
against 22.1 ms (3.4 times), and the real 0.25 degree case 75 ms against 240 ms (3.2 times).
`GPUWM_OCEAN_FAST=0` runs the reference kernels. `--strict` and `--smooth-forward` take the
reference kernels by themselves; `adjoint-test`, `sensitivity` and every recorded run use them,
so a gradient is the reference kernels'. [docs/options.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/options.md) has the measurements.

The documents are in the source distribution and in the repository:

- [docs/install.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/install.md): what it needs, installing from a wheel or from source, checking an
  installation (`gpuwm-ocean doctor`), a machine with no network.
- [docs/grids-and-start.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/grids-and-start.md): the grids, how a real-Earth grid and start are made from public
  data, the layout of a case's files, restarts, and how to supply a different start.
- [docs/ocean.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/ocean.md): the model as built, its grids, how it behaves, the front door.
- [docs/adjoint-guide.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/adjoint-guide.md): taking a gradient: exact or held mixing, which windows hold, how a
  map is checked, the Python calls, memory and checkpoints.
- [docs/adjoint.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/adjoint.md): what is differentiated, the checks and their results, and the limits.
- [docs/options.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/options.md): the forward (the fast forward path, the default, and the way back to the
  reference kernels, `GPUWM_OCEAN_FAST=0`), then experimental opt-ins, all off by default:
  named model parameters, smoothed kernels for the derivative, and what is refused by name
  (float32).
- [docs/coupling.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/coupling.md): the coupling interface for an outside atmosphere (fluxes in, state out,
  one conservative remap).
- [docs/benchmarks.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/docs/benchmarks.md): the benchmark recipes (1 and 0.25 degree, 30 days and a year, and the
  adjoint test at the release-cut size): `gpuwm-ocean bench` fetches, builds and runs one, timing
  each stage, and `gpuwm-ocean report` prints its figures from the run's receipt.
- [CHANGELOG.md](https://github.com/recastsystems/woof-ocean/blob/v0.1.2/CHANGELOG.md): what changed in each release.

Wheels are published for Linux x86-64 (glibc 2.28 or newer) and Windows x86-64, for Python 3.11
or newer; it needs one NVIDIA CUDA card and gpuwm 3.0.8 or a later 3.0 release (pip installs it).

Licence: Apache-2.0 (LICENSE, NOTICE, THIRD-PARTY-NOTICES.md).
