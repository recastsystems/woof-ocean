# gpuwm-ocean: the model

An experimental differentiable ocean and sea-ice model on the GPU. It is driven by a
single-level air slab (the stand-in atmosphere), not by an atmosphere model, and it has not been judged against
observations. Use it to study gradients of a coupled ocean and sea-ice system, not as a
forecast.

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

**Air slab** (`slab_atm.cu`): a test forcing, not an atmosphere model.
- It lives on the package's own icosahedral mesh: level 4 (2,562 cells, about 480 km) for the
  5-degree grid, and level 5 (10,242 cells, about 240 km) for the 1-degree and real grids.
  `--atm-mesh` reads an MPAS-format grid file instead.
- Air temperature, humidity and wind take the surface fluxes, mix with neighbouring cells, and
  relax to fixed target fields over 2.5, 2.0 and 1.5 days.
- Pressure, radiation and precipitation are fixed for the whole run.

**Grids**
- `idealized-5deg` (36 x 72 x 12) and `idealized-1deg` (180 x 360 x 20):
  - 82 S to 82 N, with walls at both ends;
  - rectangular continents and an analytic sea floor, 300 to 4,500 m deep;
  - an analytic start: ocean at rest, zonal temperature and salinity, and polar ice;
  - a perpetual 15 January.
- Real-Earth cases (`gpuwm-ocean init`), at 1 or 0.25 degrees with 30 levels (0.25 degree with its sea floor smoothed
  further; 0.5 degree is refused by name in 0.1.0 and 0.1.1; docs/grids-and-start.md says why):
  - bathymetry from ETOPO 2022, with the polar caps closed beyond 82 degrees;
  - temperature and salinity from WOA23, with the OISST anomaly added near the surface;
  - ice concentration from OISST;
  - the air slab from GFS f006 to f024 of the start day. The slab relaxes to that one day for
    the whole run.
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
    files and `pygrib` dependency so an external atmosphere model drives the ocean directly.
    Replacing this climatological cold start with a public date-specific 3-D ocean and sea-ice
    analysis (such as NOAA/NCEP Global RTOFS) is the natural next step.

## How it behaves (read this before using the output)

These runs are from the stand-alone model with the stand-in atmosphere, in float64 with default
numerics, at the commits of 25-27 Nov 2026 named in each row; the real grids have changed since
(docs/grids-and-start.md).

| Run | Card | Wall time | Result |
|---|---|---|---|
| idealized-5deg, 2 days (the README's `run`) | a 24 GB sm_89 card | 1.3 s | finite |
| real case 2026-11-08, 1 degree, 30 days (`real`), 2,880 steps | a 96 GB sm_120 card | 27.1 s | mean SST 18.88 to 20.99 C; ice area 19.3 to 11.8 million km2 |
| real case 2026-11-08, 1 degree, 10 days, commit 7c85cea | a 24 GB sm_89 card | 36 s | heat taken through the surface 85.42 W/m2 |
| real case 2026-11-08, 0.25 degree, 2 days, dt 600 s, commit 3c78748 | a 96 GB sm_120 card | | heat taken through the surface 78.36 W/m2 |

- The ocean takes up about 85 W/m2 under the slab forcing (the 1-degree 10 days above), far more
  than the real ocean takes up. The cause has not been found: it may be the bulk formula, the
  albedo, the slab's relaxation, the fixed forcing, or something else.
- Fresh water is a volume flux, and the volume changes by exactly the fresh water the ocean took,
  the experimental river runoff included when it is on (tests/test_tracer_conservation.py,
  tests/test_river_runoff.py).

**Not yet true, and needed before this may be called a forecast model:**
- a forcing year whose net ocean heat uptake is near balance;
- plausible ice, without thick pile-ups and with the Antarctic ice surviving its season;
- closed salt and freshwater budgets measured in the shipped precision (heat now closes to
  round-off, below; salt shares the same tracer step, but its book has not been measured);
- coupling to a real atmosphere in place of the slab;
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
It writes:
- `run5/run.json`: the configuration, the heat, salt, ice and sea-level budgets at the start
  and end, the wall time, and the sha256 of the end state;
- with `--maps`: `run5/start.nc` and `run5/end.nc` (the fields), and under `run5/start/` and
  `run5/end/` one map each of sea-surface temperature, surface current speed, sea-ice
  concentration, sea-ice thickness and sea level, stamped with the valid time (a real case's
  date plus the simulated time; the idealized grids, which have no date, from 2000-01-15).

A real-Earth case. It needs the `[real]` extra (netCDF4, pygrib) and under 1 GB of downloads:

```
gpuwm-ocean fetch --date 2026-11-08                  # ETOPO 2022, WOA23, OISST v2.1, GFS (NOAA)
gpuwm-ocean init --date 2026-11-08 --res 1 --out case1
gpuwm-ocean run --case case1 --days 10 --every 96 --maps --out real1
```

Or all of it in one command, with maps at the start and every 10 days:

```
gpuwm-ocean real --date 2026-11-08 --res 1 --days 30 --out month1
```

It writes `month1/case/` (the case), the maps of each map day (`month1/day000.nc` and
`month1/day000/`, ... `month1/day030/`) and
`month1/real.json` (daily budgets, timings, the end-state sha256). The fetched files are kept
in `~/.cache/gpuwm-ocean/data` (or `--data`) and are not downloaded again.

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
