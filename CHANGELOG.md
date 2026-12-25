# Changelog

## 0.1.3

Changed
- Installs beside gpuwm 3.1: the requirement is `gpuwm>=3.0.8,<3.2`, and `gpuwm-ocean doctor` says the same. 0.1.2
  asked for a gpuwm below 3.1, so pip kept gpuwm at 3.0.19.

Fixed
- `fetch --ocean-only` also fetches the WOA23 salinity of all twelve months (about 53 MB each), which gpuwm-global's
  ocean start on the tripolar grids (`gpuwm-global ocean build-init`) reads for its monthly surface-salinity targets.
  With 0.1.2 it fetched only the start's month and the annual mean, so the coupled-ocean steps of gpuwm-hex's guide
  (`fetch --ocean-only --analysis rtofs`, then `build-init --woa-dir DATA/fixed`) stopped in build-init at
  `woa23_decav91C0_s01_01.nc`, the first month not fetched. `--woa-months` names the set: `start` (the start's month
  and the annual mean of temperature and salinity, the default without `--ocean-only`, as in 0.1.2), `salinity` (the
  default with `--ocean-only`) or `all` (every month's temperature too, which gpuwm-global's start on its regular
  1 degree grid reads). Every month is checked against its sha256 (`gpuwm_ocean/data/pins.json`, read from the files
  NCEI served on 18 Dec 2026), and the manifest records `woa_months`. A fetch without `--ocean-only` downloads what
  0.1.2 did.

## 0.1.2

New
- Benchmark recipes and their receipts (docs/benchmarks.md). `gpuwm-ocean bench RECIPE --out DIR` fetches the
  public inputs, builds the case and runs it, timing each stage apart, and writes `receipt.json`: the card,
  the steps, the warm step, simulated years per day, the forecast-and-output time, the peak card memory, the
  output bytes, the switches set and the package's version, commit and file digest. `gpuwm-ocean report`
  prints those figures from a receipt (`--markdown` for a table row a receipt). Recipes shipped: the 1 and
  0.25 degree real cases of 2025-11-08, 30 days and a year forward, and the adjoint test at the release-cut
  size on the 1 degree case. A recipe runs the package's defaults: nothing is switched on.
- docs/options.md lists the fast forward path's kernels; a test checks the list against the code both ways.
- Restarts from the command line. `run` and `real` write `restart.npz` (`--no-restart` skips it), and
  `run --restart FILE --days N` continues from it. A restart holds every array of the state, the frazil heat the
  next ice step takes in, the air slab's relaxation targets apart from the air's state, the clock, the river
  runoff's date and the forward that wrote it. A run continued from its restart is the run that was never
  stopped, to the byte: on the real 1 degree case of 2026-11-08, 15 days and then 15 days from the restart in a
  new process gave the end state of 30 days straight, on the fast forward path and on the reference kernels,
  through `run --case` and through `real` on the stand-in air, and on the analysed air from 2025-11-08 (`real --days 15 --air-days 30`,
  then 15 days from the restart, against `real --days 30`) on both forwards. On the analysed air the restart carries
  the clock, so the continued run reads the air of its own days. A restart of another release, grid, air mesh,
  forward, model or air (analysed or stand-in), or a damaged copy, is refused by name before any step. Python:
  `gpuwm_ocean.restart.write` and `.load`.
- `gpuwm-ocean doctor`: the card, driver, compute capability, CuPy and gpuwm versions, a kernel compiled on the
  card, the card memory each grid's commands need against the memory free, the data folder, the map renderer
  and the forward a run would take, one line each (`--json` too); exit 1 with the reason when a run could not
  start.
- `real --air-days N` gives the case the analysed air for N days (default: `--days`), so a run continued from
  its restart has the air of its days.

Changed
- `fetch` and `init` take the analysed air for `--days` days (default 30; only the eight GRIB records a day's
  6 hours need, by byte range, about 0.6 MB a file). A day not yet analysed takes the newest GFS cycle's
  forecast, and past its last hour (16 days) holds that hour; the case counts each kind.
- `run` and `real` take `--air standin` for the slab of 0.1.1. A run longer than its case's air, or of a case
  built without it (by 0.1.1), is refused by name with the command that fixes it.
- `adjoint-test` and `sensitivity` run the stand-in air, as before (`--air analysed` is refused by name there):
  their runs restart from saved states, and the stand-in has no clock.
- With the analysed air a model has a clock: `run` moves it on, `initial_state()` sets it to the start, and
  `set_time(seconds)` sets it for a run continued in another process.
- The tangent-linear and adjoint kernels of the ice thermodynamics are regenerated from the fixed kernels.
- `run` and `real` name their forward in one line on stderr in every mode: the default, `GPUWM_OCEAN_FAST=0`,
  `GPUWM_OCEAN_FAST=1`, `--strict` and `--smooth-forward`.
- Maps print one line on stderr for each batch (each state's five maps, each gradient's globe and box). The
  renderer's own lines (a JSON record on stdout and a device line on stderr for each map) are shown with
  `--verbose`, or when the renderer fails.
- The first fast run on a card says in one line that it compiled its kernels and captured its graphs, and how
  long that took. The compiled kernels stay in CuPy's kernel cache for later runs. `run.json` and `real.json`
  give that time as `setup_s`; `wall_s` and `run_wall_s` now time the steps alone.
- `fetch` writes each line as it happens, also when its output goes to a file or a pipe. It names each file as
  it starts it, and while it retries it names the server it is waiting on, why the last try failed and when it
  tries again. It ends with its totals. It fetches the day's files first: for a day NOAA has not posted yet it
  stops before the large fixed files and says when that day's files normally appear (OISST v2.1: the next day at
  about 14:30 UTC; GFS: about 03:45 UTC the same day).
- `run --save` writes `end_state.npz` under the names of a case's `start.npz` (`ocean_T`, ..., and
  `q_frazil`), not `ocean/T`.
- The README's real-Earth month starts on 2025-11-08, so the observed analysis of every one of its days is
  out. The README links the documents at this release's tag in the public repository, so the links work from
  the package index.
- GFS GRIB2 files are read by gpuwm's own GRIB2 reader (Rust, a dependency already), for the analysed air
  and the stand-in slab of a real case; the `[real]` extra is netCDF4 alone and pygrib is no longer used.

Fixed
- A real month no longer warms by 2.6 K: a real case runs on the analysed air through its run. Through 0.1.1 a
  real case ran on the stand-in air slab, relaxed to its start day's air; the slab kept the heat and water the
  sea gave it and lost half its wind to the surface drag, so the sea's latent heat loss fell from about 105 to
  45 W/m2, the ocean took in 79 W/m2, and the 1 degree month from 2025-11-08 ended 2.60 K warmer than NOAA's
  OISST analysis. A real case now holds NOAA GFS near-surface air every 6 hours for the days of its run
  (`air.npz`: 2 m temperature and humidity, 10 m wind and surface pressure, linear in time; 6-hour mean
  downward short and long wave and precipitation), each day from its own 00 UTC cycle, prescribed. On three 30-day 1 degree months the area-mean SST bias against OISST is now
  +0.11 K at day 30 from 2025-11-08 (it was +2.60 K), -0.12 K from 2025-07-15 (+1.59 K) and -0.11 K at day 26
  from 2026-11-08 (+2.12 K); no region is beyond 0.8 K away from the western-boundary and upwelling zones (the
  largest inside them: California +1.67 K in July), and the ocean takes in 14 W/m2 over a November month (79
  before).
  docs/ocean.md ("The air") has the budget, the one-switch experiments and the three months.
- Sea ice no longer loses area every step for nothing. Two smooth switches of the ice thermodynamics took area
  each step whatever the ice did (about 2 % a day of a loose pack 0.4 m thick); both now hold to 1e-8. The Antarctic pack from 2025-11-08 holds 8.0
  million km2 at day 30 (observed 10.0; 0.1.1 5.8), and from 2025-07-15, in winter, 13.8 (observed 13.9;
  0.1.1 lost area in winter, to 9.4).
- The documented route for supplying a different start ("A different start" in docs/grids-and-start.md) did
  not say that a start is not a restart. It now says what a start carries and what it does not (no frazil heat,
  the air's start doubling as its targets, the clock starting at the case's date), and points to restarts for
  continuing a run.

## 0.1.1

Changed
- The default forward is the fast forward path: `run` and `real` (and a Python model's unrecorded runs) step with
  fused float64 ocean and sea-ice kernels launched from fixed buffers as CUDA graphs. The equations are unchanged;
  the order of the float64 operations changed, so values differ from 0.1.0's at round-off, as far as a one-ulp
  change of the starting temperature moves them (docs/options.md gives the measured size at each lead). On the
  real 1 degree case of 2026-11-08 (wet cells, the default against `GPUWM_OCEAN_FAST=0`): after one step the
  ocean temperature differs by at most 5.4e-13 K, and 3.6 million of the state's 9.0 million float64 values
  differ, none by more than 2.5e-13 of its field's largest value; after 30 days by 3.0e-3 K rms and 0.51 K at
  most, where a one-ulp change of the starting temperature gives 3.2e-3 K and 0.56 K.
  On a 16 GB sm_120 card held alone (real cases of 2026-11-08, best of three timed runs): 1 degree, 22.1 to
  6.5 ms a step (3.4 times); 0.25 degree, 240 to 75 ms a step (3.2 times).
  `GPUWM_OCEAN_FAST=0` (Python `fast=False`) runs the reference kernels, the forward of 0.1.0. `--strict` and
  `--smooth-forward` take the reference kernels by themselves and say so in one line on stderr; asking for the
  fast path with either (`GPUWM_OCEAN_FAST=1`) is refused by name. Recorded runs, the tangent-linear, the adjoint
  and their checks always run the reference kernels, so a gradient is theirs. A run's record names its forward
  (`config.forward`).
- The coupled step's sums of several arrays (the mean ice-ocean stress over the EVP subcycles, the mean barotropic
  transports over the substeps, the rivers joining the freshwater flux, the ocean's basal heat correction, and the
  coupling interface's sums) each take one launch instead of one per term, bit for bit as before: with the
  reference kernels, on the real 1 degree case the end state of a 2-day run equals 0.1.0's in default and strict
  numerics. On a 16 GB sm_120 card held alone, a step of the reference kernels went from 22.28 to 22.09 ms at
  1 degree and from 241.7 to 240.4 ms at 0.25 degree (real cases of 2026-11-08; the middle of three interleaved
  best-of-three timings).
- `tools/release_gate.py`: given `--case`, the cards stage also runs the fast kernels' tests on that case.

Fixed
- The refusal of `--res 0.5` said 0.5 degree would come in 0.1.1. It does not: 0.5 degree stays refused by name
  (the Sumatra slope current, docs/grids-and-start.md), and the line no longer names a release.

## 0.1.0

First release: an experimental, differentiable ocean and sea-ice model that runs on one CUDA card in float64,
with its tangent-linear and adjoint.

The model
- A hydrostatic, Boussinesq ocean on terrain-following levels; the tracers move on z* levels, which keep the
  heat, salt and volume books closed.
- K-profile (KPP) vertical mixing, second-order vertical tracer advection, and a pressure gradient from each
  column's integrated density.
- Elastic-viscous-plastic sea ice with a layered thermodynamic column.
- Bulk air-sea and air-ice fluxes with sampled conservative remapping; fresh water enters and leaves the ocean as
  a volume flux.
- A stand-in atmosphere, a single-level air slab relaxed to fixed targets, drives the model when no outside
  atmosphere is coupled.
- A step limit for each grid (a longer step is refused with the step that fits) and a conservative polar filter
  where a high-latitude row is too narrow for the step.

Grids and starts
- Idealized test grids at 5 and 1 degrees; real-Earth grids at 1 and 0.25 degrees built from ETOPO 2022.
- Real grids join enclosed seas to the ocean through their straits, open each strait only down to its sill and
  across its own cross-section, and limit the smoothing of the sea floor on the shelves, so shallow seas stay near
  their surveyed depth.
- A table of surveyed straits (`gpuwm_ocean/data/straits.tsv`) sets sill depths and widths where the gridded
  bathymetry is known to be wrong.
- Each grid file names the grid program that built it; a case from an older grid program is refused with the
  command that rebuilds it.
- Starts from WOA23 (the default) or from the day's RTOFS nowcast (`init --start rtofs`), with the day's OISST at
  the surface. Model cells the source has no water for are filled through the model's own water, never across
  land.

Derivatives
- Tangent-linear and adjoint kernels for every forward kernel, generated by gpuwm's `cuda-ad-gen`; whole-model
  tangent-linear, adjoint and checkpointed adjoint.
- `gpuwm-ocean adjoint-test`: dot-product and Taylor tests of the derivative against the forward model, with KPP
  and frazil switches counted on both sides of each perturbation size.
- `gpuwm-ocean sensitivity`: the gradient of a response with respect to the starting state, drawn as a map and
  checked by finite differences of the forward model. A map the check refutes is refused; the output states the
  perturbation size below which the linear map holds. `--slots N` uses the checkpointed adjoint.

Commands and outputs
- `gpuwm-ocean run`, `fetch`, `init`, `real` (fetch, build, run and draw maps in one command) and `params`;
  `fetch --ocean-only` and `init --ocean-only` for a caller that brings its own atmosphere.
- Maps of sea-surface temperature, surface current speed, sea-ice concentration and thickness and sea level, drawn
  by gpuwm's Rust renderer from a CF NetCDF file; `gpuwm render --cf` draws them again.
- Programs `gpuwm-ocean-bathy` (grids), `gpuwm-ocean-remap` (remapping) and `gpuwm-ocean-zbins` (the RTOFS
  conversion), written in Rust.
- `run`, `adjoint-test`, `sensitivity` and `real` stop with one line when CuPy is missing or no CUDA card can be
  used; float32 is refused by name.

Options
- River runoff (experimental, opt-in): a shipped river table placed on the grid as fresh water at the river
  mouths (`init --runoff dai2017`, `run --runoff`).
- Named model parameters (experimental, opt-in): sea-ice, mixing and viscosity settings and the stand-in
  atmosphere's relaxation (`--param`, `--tuned`, `gpuwm-ocean params`).
- Smoothed kernel copies for the derivative (experimental, opt-in), with their own tangent-linear and adjoint
  (`--regularise`; `--smooth-forward` runs them in the forecast too).
- Held linearization (experimental, opt-in): KPP mixing and frazil heat held at the run's values in the
  derivative (`--mixing held`, `--frazil held`).
- Coupling interface `gpuwm_ocean.coupling` (experimental, opt-in): fluxes in, surface state out, one
  conservative remap; recorded coupled steps with their tangent-linear and adjoint; a state as named arrays for a
  host model's checkpoint.

Packaging
- Wheels for Linux x86-64 (`manylinux_2_28`) and Windows x86-64 that carry the three programs; the source
  distribution builds them with Rust's cargo. Requires Python 3.11 or newer and gpuwm 3.0.8 or a later
  3.0 release.
- Documentation in docs/: install, ocean, grids-and-start, adjoint-guide, adjoint, options and coupling.
