# gpuwm-ocean: the model

An experimental differentiable ocean and sea-ice model on the GPU. A real case is driven
by NOAA GFS analysed air through its run, prescribed (the idealized grids and the derivative tools by
a single-level air slab, the stand-in atmosphere); none is an atmosphere model. Its sea-surface
temperature and sea ice have been compared with NOAA's OISST analyses over three 30-day months
(below); nothing else has been judged against observations. Use it to study gradients of a coupled
ocean and sea-ice system, not as a forecast.

## What is built

Everything runs in float64 on one CUDA card. The kernels are compiled at first use by NVRTC
through CuPy, so no compiler is needed. Each kernel cites the papers it was written from. None
is bitwise to MOM6, CICE or any other model.

**Ocean** (`gpuwm_ocean/kernels/ocean_*.cu`)
- Hydrostatic and Boussinesq, on a latitude-longitude C grid.
- Terrain-following levels: each layer is a fixed fraction of the local depth.
- Linear free surface: layer thickness does not include the sea-surface height.
- Fresh water is a volume flux: the surface freshwater flux (precipitation, melt and runoff less
  evaporation and freezing) moves the sea level by fw / rho0 and enters or leaves through the top of
  the column with no salt, at the surface temperature; the salt stays (no virtual salt flux). An
  evaporating sea falls and draws water through its strait: the Red Sea, which has no rivers, takes
  a net inflow through Bab-el-Mandeb.
- Split-explicit barotropic mode. The model sets the number of substeps so the gravity-wave
  Courant number stays below 0.65.
- Wright (1997) equation of state.
- Baroclinic momentum: pressure gradient, Coriolis, Laplacian viscosity (capped for stability),
  surface stress, quadratic bottom drag and implicit vertical viscosity. **There is no momentum
  advection.**
- The pressure gradient on the terrain-following levels: each column's pressure at the face's
  level depth, the exact integral from the surface of its density anomaly, linear between the
  level centres (the profile the hydrostatic integral already assumes); below the shallower
  column's last centre the horizontal density difference there is held (Haney, 1991, for the
  error; Shchepetkin and McWilliams, 2003, for taking both pressures at one depth from a
  reconstruction). Linear in the state, so the tangent-linear and adjoint are exact. A density
  that varies with depth only gives no gradient over a seamount for uniform stratification, to
  rounding (tests/test_pressure_gradient.py).
- K-profile vertical mixing after Large, McWilliams and Doney (1994), simplified:
  - `G(sigma) = sigma (1 - sigma)^2`, with no matching at the base of the boundary layer;
  - the boundary-layer depth is the first interpolated crossing of the critical bulk
    Richardson number 0.3, capped by the Ekman and Monin-Obukhov depths under stable forcing;
  - the convective term acts only where the column is unstable (N^2 < 0).
  - the interior shear mixing (0.005 m2/s at Ri <= 0, none from Ri = 0.7) takes the gradient
    Richardson number as N^2 / (S^2 + 1e-8 s^-2): where the resolved shear is near zero it ramps
    over 7e-9 s^-2 of N^2, not as a step, so the derivative holds across it.
- Horizontal tracer advection with a monotonized-central limiter (Sweby 1984), Laplacian
  diffusion, and two-band shortwave absorption.
- Vertical tracer advection, the KPP nonlocal flux, implicit vertical mixing, and frazil
  formation at `T_f = -0.054 S`. The frazil heat is passed to the ice in the next step.

**Sea ice** (`seaice_*.cu`)
- Elastic-viscous-plastic dynamics after Hunke and Dukowicz (1997, 2002), solved on a
  **collocated** grid with central differences (the papers use a B grid). A Laplacian filter
  damps grid-scale noise.
- Elliptical yield curve; ice strength after Hibler (1979).
- 20 subcycles per step on idealized grids and 30 on real ones.
- Transport by a smoothed donor cell, `0.5 (U +- sqrt(U^2 + e^2))`. This diffuses ice even
  where the ice is at rest.
- An area cap: the identity up to a concentration of 0.995, then a tanh up to 1.
- Four ice layers and one snow layer after Bitz and Lipscomb (1999) and Semtner (1976).
  Surface energy balance, basal and lateral melt, frazil growth and area change all use
  smoothed switches and clamps, so energy is not conserved exactly.

**Coupler** (`coupler_*.cu`)
- Bulk air-sea and air-ice fluxes after Large and Yeager (2004, 2009), with five fixed
  stability iterations.
- The ice-ocean basal heat flux after McPhee (1992).
- A merge of the open-water and ice fluxes.
- Remapping between the ocean grid and the slab's mesh. The weights come from a **sampled**
  overlap: each wet ocean cell is cut into equal-area sub-samples, and each sub-sample goes to
  the nearest mesh cell centre. Constants and area integrals are kept. The overlap geometry is
  sampled; it is not the exact polygon overlap of Jones (1999).
- The weights are built once by the `gpuwm-ocean-remap` program and cached under a name made
  from the sha256 of the inputs.

**The air** lives on the package's own icosahedral mesh: level 4 (2,562 cells, about 480 km)
for the 5-degree grid, and level 5 (10,242 cells, about 240 km) for the 1-degree and real grids
(`--atm-mesh` reads an MPAS-format grid file instead). It comes two ways:

- **The analysed air** (`gpuwm_ocean/data/air.py`), the default of a real case since 0.1.2: NOAA
  GFS near-surface air every 6 hours through the run, prescribed. 2 m temperature and specific
  humidity, 10 m wind and surface pressure are instantaneous values every 6 hours, linear in time
  between them; downward short and long wave at the surface and precipitation are GFS's 6-hour
  means, held over their 6 hours. Each day's 6 hours come from the hours 6 to 24 of that day's
  own 00 UTC cycle, the start from the 00 UTC analysis. The ocean takes its fluxes from this air
  through the bulk formulae and does not change it: the forced ocean and sea-ice protocol of
  Large and Yeager (2004, 2009) and Griffies et al. (2009). See "The air" below.
- **The stand-in slab** (`slab_atm.cu`), a test forcing, not an atmosphere model: air
  temperature, humidity and wind take the surface fluxes, mix with neighbouring cells, and relax
  to fixed target fields over 2.5, 2.0 and 1.5 days; pressure, radiation and precipitation are
  fixed for the whole run. It is the air of the idealized grids, of `adjoint-test` and
  `sensitivity`, and of a real case run with `--air standin`.

**Grids**
- `idealized-5deg` (36 x 72 x 12) and `idealized-1deg` (180 x 360 x 20):
  - 82 S to 82 N, with walls at both ends;
  - rectangular continents and an analytic sea floor, 300 to 4,500 m deep;
  - an analytic start: ocean at rest, zonal temperature and salinity, and polar ice;
  - a perpetual 15 January.
- Real-Earth cases (`gpuwm-ocean init`), at 1 or 0.25 degrees with 30 levels (0.25 degree with its sea floor smoothed
  further; 0.5 degree is refused by name in 0.1.0 to 0.1.2; docs/grids-and-start.md says why):
  - bathymetry from ETOPO 2022, with the polar caps closed beyond 82 degrees;
  - temperature and salinity from WOA23, with the OISST anomaly added near the surface;
  - ice concentration from OISST;
  - the analysed air from GFS for the days of the run (`init --days`, default 30), and the
    stand-in slab's air from GFS f006 to f024 of the start day.
  - **Explicit cold-start / climatological assumptions (recorded in `case.json`):**
    - **Ocean interior T and S:** WOA23 monthly climatology (0 to 1,500 m) and annual mean below
      — not a date-specific 3-D ocean analysis; only the daily OISST v2.1 SST anomaly is blended
      into the upper 30 m (`exp(-z / 30 m)`).
    - **Ocean currents and SSH:** started **from rest** (`u = v = ubt = vbt = eta = 0`,
      `hbl = 20 m`), so geostrophic currents spin up during the first several forecast days.
    - **Sea-ice thickness, snow and temperatures:** OISST v2.1 supplies concentration (`>= 0.15`
      mask) only; thickness (`1.5 m` NH, `0.8 m` SH), snow depth (`0.15 m` NH, `0.05 m` SH),
      surface temperature and linear internal ice temperatures are assumed.
  - **Coupled-atmosphere mode (`--ocean-only`):** `gpuwm-ocean fetch --date YYYY-MM-DD --ocean-only`
    and `gpuwm-ocean init --date YYYY-MM-DD --res 1 --ocean-only --out case1` omit the GFS slab
    files so an external atmosphere model drives the ocean directly. The fetch then also brings the
    WOA23 salinity of all twelve months (about 53 MB each, since 0.1.3), which gpuwm-global's
    tripolar ocean start (`gpuwm-global ocean build-init --woa-dir DATA/fixed`) reads;
    `--woa-months start|salinity|all` chooses (`all` adds every month's temperature, which
    gpuwm-global's 1 degree start reads).
    Replacing this climatological cold start with a public date-specific 3-D ocean and sea-ice
    analysis (such as NOAA/NCEP Global RTOFS) is the natural next step.

## How it behaves (read this before using the output)

### The air

**0.1.1 warmed the sea by 2.6 K in a month, and the air slab was the cause.** Through 0.1.1 a real
case ran on the stand-in slab, relaxed to its start day's air. On the 1 degree case of 2025-11-08
the area-mean sea-surface temperature against NOAA OISST v2.1 (each 1 degree cell the mean of the
16 analysis cells in it, where all 16 are ocean; cos-latitude weights) was -0.02 K at the start,
+1.37 K at day 10, +2.11 K at day 20 and +2.60 K at day 30, and still growing; the ocean took in
78.8 W/m2 over the month. Measured day by day from that run (`flux` terms, daily means over the
wet cells):

- The slab's air took the heat and water the sea gave it: over the ocean its 2 m air was 1.0 K
  warmer and 1.5 g/kg moister than the analysed air of the same time after one day, and 3.1 K and
  3.3 g/kg after 30 days. Its wind lost to the surface drag: 4.1 m/s after one day and 3.7 m/s
  after 30, where the analysed wind was 7.0 and 6.7 m/s.
- So the turbulent heat loss collapsed: latent heat -45 W/m2 and sensible -4 W/m2 over the month,
  where the same bulk formula on the analysed air gives -106 and -15, and the
  November climatology of OAFlux (turbulent fluxes, Yu and Weller 2007) with ISCCP-FD radiation
  (Zhang et al. 2004), 1984-2009 over the ice-free ocean, has -93 and -12. Evaporation fell from
  3.6 to 1.3-2.1 mm a day, and the mean sea level rose 1.0-1.9 mm a day (5.4 cm in the month).
- The radiation was not the cause: shortwave absorbed 196 W/m2 (the climatology: 188), net
  longwave -66 W/m2 (-47; the warmer sea loses more). The bulk formula was not either: with the
  slab's air pinned to its targets it gives the climatology's latent heat loss (-102 W/m2).
- One switch at a time (the slab's relaxation time set to one step, so that part of the air is
  held at the start day's): the wind held, +1.61 K at day 30; temperature and humidity held,
  +1.03 K; all three held, +0.12 K. The two halves add up to the drift.

The slab double-counts the surface: its targets, GFS's 2 m air and 10 m wind, are already the
real atmosphere's answer to the real sea, and the slab adds the model's own fluxes on top of
them with nothing above it to carry the heat and water away.

**Since 0.1.2 a real case runs on the analysed air** (above, "What is built"): NOAA GFS near-surface
air every 6 hours through the run, prescribed, the way forced ocean and sea-ice models are run
(Large and Yeager 2004, 2009, whose bulk formulae these are; Griffies et al. 2009). The air does
not feel the ocean, so the sea is held near what the real atmosphere allows on mixed-layer time
scales; the price is that a sea-surface temperature error does not change the air either.

Three 30-day months at 1 degree, the default model (`gpuwm-ocean real`), against OISST of each
day (2026-11-08 has OISST to day 26 as measured):

| Case | 0.1.1: day 10 | day 20 | day 30 | 0.1.2: day 10 | day 20 | day 30 |
|---|---|---|---|---|---|---|
| 2025-11-08 | +1.37 K | +2.11 K | +2.60 K (RMSE 3.12) | -0.04 K | +0.01 K | **+0.11 K** (RMSE 0.80) |
| 2026-11-08 (day 26 for 30) | +1.11 K | +1.86 K | +2.12 K (RMSE 2.66) | -0.17 K | -0.13 K | **-0.11 K** (RMSE 0.79) |
| 2025-07-15 | +0.82 K | +1.36 K | +1.59 K (RMSE 2.42) | -0.10 K | -0.08 K | **-0.12 K** (RMSE 0.75) |

Both forwards carry it: with the reference kernels (`GPUWM_OCEAN_FAST=0`) the 2025-11-08 month
scores the same to 0.01 K on every day.

By latitude band on the last day scored, 0.1.2 (K):

| Case | 90-60 S | 60-30 S | 30-10 S | 10 S-10 N | 10-30 N | 30-60 N | 60-90 N |
|---|---|---|---|---|---|---|---|
| 2025-11-08, day 30 | +0.79 | +0.33 | +0.31 | +0.26 | -0.24 | -0.56 | -0.55 |
| (0.1.1, the same day) | +1.57 | +3.25 | +3.35 | +2.97 | +2.45 | +1.08 | -0.25 |
| 2026-11-08, day 26 | +0.25 | +0.21 | +0.13 | -0.12 | -0.39 | -0.74 | -0.52 |
| 2025-07-15, day 30 | -0.18 | -0.47 | -0.29 | -0.06 | +0.27 | +0.22 | +0.03 |

Over 16 regions (each band split into its ocean basins), away from the western-boundary,
upwelling and Indonesian zones a 1 degree model without momentum advection does not resolve,
no region is beyond 0.8 K in any of the three months (0.1.1: 13, 12 and 9 regions beyond
1.5 K). Inside those zones the largest are the Agulhas (-1.22 K), the Gulf Stream (-1.33 K) and
the Kuroshio (-1.19 K) running cold, and the California upwelling (+1.67 K in July) warm.

Sea ice against OISST's concentration (million km2, area = concentration times cell area; the
model has no ocean north of 82 N, about 2 of the Arctic's area):

| Case, day | North: 0.1.1 | 0.1.2 | OISST | South: 0.1.1 | 0.1.2 | OISST |
|---|---|---|---|---|---|---|
| 2025-11-08, start | 4.33 | 4.33 | 6.46 | 13.30 | 13.30 | 13.35 |
| 2025-11-08, day 30 | 4.74 | 6.40 | 8.57 | 5.81 | 8.04 | 10.00 |
| 2026-11-08, start | 5.04 | 5.04 | 7.40 | 14.25 | 14.25 | 14.26 |
| 2026-11-08, day 26 | 5.12 | 6.34 | 8.90 | 6.74 | 9.97 | 10.66 |
| 2025-07-15, start | 3.63 | 3.63 | 5.66 | 12.66 | 12.66 | 12.68 |
| 2025-07-15, day 30 | 1.49 | 2.40 | 3.66 | 9.36 | 13.81 | 13.91 |

The Arctic now grows through November about as observed (2025: +2.07 against +2.11 million
km2). The analysed air alone made the Antarctic spring worse (4.28 at day 30 of 2025-11-08): the
area leak below was the larger part, and with both fixes the Antarctic winter of 2025 holds its
area as observed.

The surface heat flux into the ocean, 30-day global mean over the wet cells (W/m2):

| Case | | net | latent | sensible | shortwave absorbed | net longwave |
|---|---|---|---|---|---|---|
| 2025-11-08 | 0.1.1 | +78.8 | -45.2 | -3.9 | +195.5 | -66.4 |
| | 0.1.2 | +13.6 | -105.7 | -15.4 | +193.8 | -57.6 |
| 2026-11-08 | 0.1.1 | +75.9 | -45.7 | -3.9 | +191.2 | -64.4 |
| | 0.1.2 | +13.9 | -107.0 | -15.0 | +193.9 | -56.3 |
| OAFlux + ISCCP-FD, November | | +35.6 | -92.6 | -11.8 | +187.5 | -47.2 |
| 2025-07-15 | 0.1.1 | +51.0 | -42.3 | -2.7 | +158.5 | -61.7 |
| | 0.1.2 | -12.4 | -103.8 | -14.3 | +160.3 | -53.7 |
| OAFlux + ISCCP-FD, July | | +13.4 | -90.0 | -9.0 | +159.6 | -47.0 |

Zonally the November net flux of 0.1.2 follows the climatology's pattern: -140 W/m2 at 30-60 N
(climatology -134), -128 north of 60 N (-153), +100 at 60-30 S (+124).

OAFlux and ISCCP-FD's 1984-2009 mean over all months is +28 W/m2 into the ice-free ocean, where
the long-term truth is near zero (the ocean's warming is under 1 W/m2; von Schuckmann et al. 2023): the product's November
and July excess over its own annual mean (+7 and -15 W/m2) is the seasonal part to compare.

Sources: Large, W. G. and Yeager, S. G. (2004), NCAR/TN-460+STR; Large and Yeager (2009), Clim.
Dyn. 33, 341-364; Griffies, S. M. et al. (2009), Coordinated Ocean-ice Reference Experiments
(COREs), Ocean Modelling 26, 1-46; Yu, L. and Weller, R. A. (2007), Objectively analyzed air-sea
heat fluxes for the global ice-free oceans (1981-2005), Bull. Amer. Meteor. Soc. 88, 527-539;
Zhang, Y. et al. (2004), J. Geophys. Res. 109, D19105 (ISCCP-FD); Huang, B. et al. (2021), J.
Climate 34, 2923-2939 (OISST v2.1); von Schuckmann, K. et al. (2023), Earth Syst. Sci. Data 15,
1675-1709. The climatology is read from WHOI's OAFlux monthly files (`oaflux.whoi.edu`).

**What a user gets for a forecast.** A run that goes past today has no analyses for its last days:
each such day takes the newest complete GFS cycle's forecast at its lead (to 16 days), then holds
its last hour. `case.json` (`air`) and `run.json` (`config.air_table`) count the records of each
kind and name the first one that is not analysed. The 2026-11-08 case above, built on 6 Dec
2026, had 4 forecast records of 121.

**Also fixed in 0.1.2: the sea ice leaked area every step.** Two smooth switches of the ice
thermodynamics took area each step whatever the ice did (`seaice_thermo_multilayer.cu`): the
factor that lets snow, area and layer temperatures go with the last of the ice, v / (v + 1e-4 m),
took 1e-4 m / v of the area every step, and the melt-only switch counted 5e-5 m of melt every step
even where the ice grew. On the Antarctic pack of 2025-11-08 (0.8 m thick, loose) the first alone
took 0.21 million km2 a day, three quarters of its first day's loss. Both are now 1 to within
1e-8 of their meaning (tests/test_ice_area_keep.py); the derivative kernels are regenerated.

**What remains.** The Antarctic pack still loses area in its melt season faster than
observed: 5.3 million km2 in 30 days from 2025-11-08 against 3.3 observed (0.1.1: 7.5), the
open water it leaves warming the sea at 55-65 S by 1 to 3 K at day 30 (the map). The Arctic is
short of the observed by about 2 million km2 from the start, the ocean north of 82 N the grid
closes, and in July it melted 1.2 million km2 against 2.0 observed. The error grows from 0.07 K
rms at the start to 0.75-0.80 K at day 30, most of it the western-boundary currents and the
eddies a 1 degree ocean started from rest places differently.

- Fresh water is a volume flux, and the volume changes by exactly the fresh water the ocean took,
  the experimental river runoff included when it is on (tests/test_tracer_conservation.py,
  tests/test_river_runoff.py).

**Not yet true, and needed before this may be called a forecast model:**
- the Antarctic ice keeping its observed area through its melt season (above);
- closed salt and freshwater budgets measured in the shipped precision (heat now closes to
  round-off, below; salt shares the same tracer step, but its book has not been measured);
- an air that feels the ocean (coupling to an atmosphere model through docs/coupling.md);
- 10-day SST and ice-concentration forecasts that beat persistence over several cases against
  held-out OISST, with the maps looked at.

**Float32 is refused.** In float32 the vertical tracer solve gains salt, so its salt budget does
not close. In float64 the vertical solve closes heat to 1e-8 W/m2 on the real 1 degree case
(96 steps, measured on 26 Nov 2026).

**Heat closes to round-off.** The levels are z* levels: a level's thickness is
`dz_frac (H + eta)`. The tracer step moves volume with the barotropic transports the sea level
took over the step's substeps, so each column's volume changes exactly as its sea level does,
and heat and salt move only between neighbours. Measured on the 2026-11-08 cases with the stand-in
slab (the ocean's heat content against the heat it took through its surface, the frazil heat it
gave back and the fresh water's heat): at 1 degree over 10 days the gap is -3.6e-11 W/m2
(commit 7c85cea); at 0.25 degree over 2 days it is 6.4e-11 W/m2 (commit 3c78748, before fresh
water became a volume flux).

## The front door

`--maps` draws the run's maps with the project's Rust renderer, the one gpuwm ships
(`rw_wrfbatch`, through its CF door): the fields are written to a CF NetCDF file on the grid's
latitude and longitude axes with a products table beside it, and drawn from there. Any of them
can be drawn again, or cropped, with `gpuwm render --cf run5/end.nc --variable SST --cf-table
run5/end/cf-products.json --bounds W,E,S,N`. Without the renderer the maps are refused by name;
no other plotting library is used. The coupled runs are drawn by the same renderer through
`gpuwm-global render` (the coupled commands, 1 and 0.25 degree, are in docs/coupling.md and in
gpuwm-global's docs/ARWEN_GLOBAL_COUPLED_OCEAN.md).

```
pip install "recast-woof-ocean[gpu-cu13,maps]"            # add [real] for real-Earth cases
gpuwm-ocean run --grid idealized-5deg --days 2 --out run5 --maps
```

That is the worked example. It takes a few seconds on a recent card, plus compiling at first use.
It prints, on stderr, one line naming the forward it takes, one line for each batch of maps
(`--verbose` shows the renderer's own record of each map instead), and, on the first fast run
on a card, one line saying it compiled its kernels; on stdout, its summary and end budgets as
JSON. It writes:
- `run5/run.json`: the configuration (`config.forward` names the forward), the heat, salt, ice
  and sea-level budgets at the start and end, the time the steps took (`wall_s`) and the time
  the fast forward path took to compile its kernels and capture its graphs before them
  (`setup_s`), and the sha256 of the end state;
- `run5/restart.npz`: everything the next step reads; `gpuwm-ocean run --restart
  run5/restart.npz --days 2 --out run5b` continues the run, to the byte (docs/grids-and-start.md,
  "Restarts");
- with `--maps`: `run5/start.nc` and `run5/end.nc` (the fields), and under `run5/start/` and
  `run5/end/` one map each of sea-surface temperature, surface current speed, sea-ice
  concentration, sea-ice thickness and sea level, stamped with the valid time (a real case's
  date plus the simulated time; the idealized grids, which have no date, from 2000-01-15).

`gpuwm-ocean doctor` says before any of this whether a run can start: the card, its driver and
compute capability, the CuPy and gpuwm versions, a kernel compiled on the card, the card memory
free against what each grid's commands are measured to need, the data folder, the map renderer
and the forward a run would take. It exits 1 and names the reason when a run could not start.

A real-Earth case. It needs the `[real]` extra (netCDF4; GRIB2 is read by gpuwm's own reader) and under
1 GB of downloads:

```
gpuwm-ocean fetch --date 2025-11-08                  # ETOPO 2022, WOA23, OISST v2.1, GFS (NOAA)
gpuwm-ocean init --date 2025-11-08 --res 1 --out case1
gpuwm-ocean run --case case1 --days 10 --every 96 --maps --out real1
```

Or all of it in one command, with maps at the start and every 10 days:

```
gpuwm-ocean real --date 2025-11-08 --res 1 --days 30 --out month1
```

It writes `month1/case/` (the case), the maps of each map day (`month1/day000.nc` and
`month1/day000/`, ... `month1/day030/`), `month1/restart.npz` and
`month1/real.json` (daily budgets, timings, the end-state sha256). The fetched files are kept
in `~/.cache/gpuwm-ocean/data` (or `--data`) and are not downloaded again. `fetch` prints each
file as it starts and ends it, names the server it is waiting on while it retries, and ends
with its totals; a day NOAA has not posted yet is refused before anything is downloaded, with
the time its files normally appear (OISST v2.1: the next day at about 14:30 UTC; GFS: about
03:45 UTC the same day). A start whose 30th day is past can be checked against that day's
observed analysis; the month above has the final analysis of every day.

Experimental opt-ins (named parameters, smoothed kernels) are in docs/options.md; driving the
ocean from an outside atmosphere is in docs/coupling.md.

From Python:

```python
from gpuwm_ocean import CoupledOceanIce
m = CoupledOceanIce.idealized("idealized-5deg")
s0 = m.initial_state()
s1, _ = m.run(s0, 96)                 # two days (96 steps of 1,800 s)
```

Data files are never bundled. `fetch` writes them under `~/.cache/gpuwm-ocean/data`, or under
`--data`. It checks the fixed files against the sha256 values in `gpuwm_ocean/data/pins.json`,
and records the sha256 of the dated files in `manifest.json`. The sources and citations are in
NOTICE.
