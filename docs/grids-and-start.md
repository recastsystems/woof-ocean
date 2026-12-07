# gpuwm-ocean: grids, and the real-Earth start

What the model's grids are, how a real-Earth case is made from public data, what is in the
case's two files, restarts, and how to put a different start in their place.

## The ocean grid

A regular latitude-longitude C grid: tracers, sea-surface height and ice at cell centres,
eastward velocity on east faces, northward velocity on north faces. Rows run south to north
and columns from 0 to 360 E. The grid is periodic in longitude and has walls at its southern
and northern rows. There is no ocean poleward of the walls: **the Arctic north of about 82 N
is land in this model.**

Levels are terrain-following: layer `k` is the fraction `dz_frac[k]` of the local depth `H`,
the same fractions everywhere. For the tracers (temperature and salinity) the thickness moves with
the sea surface, `dz_frac[k] (H + eta)` (z*), so heat and salt are conserved; the momentum and
pressure steps use `dz_frac[k] H` (a linear free surface).

| Grid | Cells (rows x columns x levels) | Step | Notes |
|---|---|---|---|
| `idealized-5deg` | 36 x 72 x 12 | 1,800 s | 82 S to 82 N, rectangular continents, analytic sea floor 300 to 4,500 m, analytic start, perpetual 15 January. A test grid. |
| `idealized-1deg` | 180 x 360 x 20 | 1,800 s | the same at 1 degree |
| real, `--res 1` | 180 x 360 x 30 | 900 s | 40,283 wet cells on 2026-11-08 (the Mediterranean, Black and Red Seas in) |
| real, `--res 0.5` | 360 x 720 x 30 | | **refused by name in 0.1.0 to 0.1.2** (the Sumatra slope current, below) |
| real, `--res 0.25` | 720 x 1440 x 30 | 600 s (the step limit, below) | 640,948 wet cells on 2026-11-08 (the Mediterranean and the Black Sea in); sea floor smoothed to rx0 0.10 (below) |

**0.25 degree and the slope limit; 0.5 degree refused.** With the 30 stretched levels the deepest levels of a
steep slope are hydrostatically inconsistent at a slope limit of rx0 0.20: at 0.25 degree a near-bottom current on
the steep Sumatra slope off Simeulue grew day by day into a fast current. So off the shelves the slope limit is by
resolution, 0.10 at 0.25 degree and 0.20 at 1 and 0.5 degree, and on the shelves it is 0.35 at every resolution
(step 7). At 0.5 degree, at 0.20, the same current grows along the Sumatra margin, and both cures tried (rx0 0.10,
or a deeper-water limit) cost the deep basins or the slopes elsewhere, so **0.5 degree is refused by name in
0.1.0 to 0.1.2.**

**The step limit.** Each grid has a step limit: a Courant number of 0.5 for a 2.5 m/s current
across its narrowest wet cell (`gpuwm_ocean.model.step_limit`). At 0.25 degree it is 786 s
(narrowest wet cell 3,929 m). A real case runs at 900 s where that is under the limit and
otherwise at the largest offered step under it (600 s at 0.25 degree). A `dt` over the limit is
refused by name, with the step that fits. Where a step makes the high-latitude polar filter act
(rows narrower than `min(2.5 dt / 0.45, 12 km)`, so at 0.25 degree only at 900 s or more; never
at 1 or 5 degrees), the limit is taken over the filter's width.

The model sets the number of barotropic substeps so the gravity-wave Courant number stays
under 0.65; `run.json` records it (`config.n_bt_sub`). The sea ice takes 20
elastic-viscous-plastic subcycles a step on the idealized grids and 30 on real ones. On real
grids the horizontal viscosity is 400 m2/s and the tracer diffusivity 120 m2/s (5,000 and 500
on the idealized grids), with the viscosity capped for stability where cells are narrow
(`visc_cfl`, docs/options.md).

### How a real grid is made (`gpuwm-ocean-bathy`)

`gpuwm-ocean init` gives the program the 60 arc-second bed elevation of ETOPO 2022 and the
OISST wet mask of the day. It:

1. averages the 60 arc-second cells onto the model grid, area-weighted, and takes a cell as
   wet from the wet fraction of ETOPO, intersected with the OISST mask;
2. closes the polar caps beyond 82 degrees (`--polar-cap-lat`);
3. keeps Bering Strait open where ETOPO has wet sub-cells, and burns into the 60 arc-second
   depths the surveyed straits ETOPO gets wrong (`gpuwm_ocean/data/straits.tsv`, `--straits`;
   each row a sill depth, a narrowest width, a path from one sea to the other and its published
   source): along the path a channel of that width at least that deep (deeper water kept), and
   the grid faces the path crosses where the grid sees a constriction take the surveyed
   cross-section (width x sill). The rows: the Bosporus (35 m at the South Sill, 0.75 km at the
   contraction), the Dardanelles (70 m, 1.2 km at the Nara Pass), Bab-el-Mandeb (137 m at the
   Hanish Sill, 25 km at the Perim Narrows), and the Dover Strait (a `faces` row, below). In each
   the sill and the narrowest section are different sections, so width x sill is not the area of
   either; each row's note gives the range across its sources;
4. joins back every sea that the grid's own wet mask cuts off from the central Pacific where
   ETOPO joins it below sea level. A strait narrower than a grid cell is under half wet, so
   the mask closes it (Gibraltar at 1 and 0.25 degree). For each cut-off sea of at least
   10,000 km2 (`--min-sea-km2`), a priority flood over the 60 arc-second cells below sea level,
   from the sea, finds the deepest passage to the deepest open water it reaches; the passage's
   shallowest point is the sea's sill. Every grid cell the passage crosses is made wet, at least
   as deep as the sill, and while the grid's own sill of the sea is deeper than the source's, the
   grid's saddle on the way is set to the source's sill (a cell across a strait averages water
   from both sides of the real sill). Seas joined only through another joined sea (the Sea of
   Marmara through the Mediterranean) are found in a later pass;
5. removes every sea still not joined to the central Pacific (a flood fill: the Caspian, lakes,
   and water with no passage below sea level at 60 arc-seconds) and one-cell coastal spikes;
6. limits the depth to 10 to 5,500 m (`--h-min`, `--h-max`; `init --h-min` sets the floor).
   **Why 10 m:** the model has no wetting and drying, so each column's z* thickness `H + eta` must
   stay positive, and the floor keeps it well above the sea level's swings. Nothing else in the
   model sets a floor: the vertical mixing, advection and bottom drag are implicit in the vertical,
   so the thin levels of a shallow column set no step limit; the barotropic substeps follow the
   deepest column; the shortwave that reaches the floor is absorbed in the bottom level;
7. smooths the depth only where the slope ratio `rx0 = |dH| / (2 H_mean)` between
   neighbours exceeds its limit (Beckmann and Haidvogel 1993), because steep terrain-following
   levels give a pressure-gradient error and, on the deepest levels, a hydrostatic inconsistency
   (the Sumatra slope above). The limit is by resolution off the shelves and shelf-aware:
   **0.10 at 0.25 degree and 0.20 at 1 and 0.5 degree** (`--rx0-max`), and **on the shelves, where the
   shallower of the two neighbours is under 200 m, 0.35 at every resolution** (`--shelf-depth`,
   `--rx0-shelf`; `--shelf-depth 0` gives one limit everywhere). Why the shelf limit: with one limit
   everywhere, a shallow sea a few cells from deep water takes the ladder of steps the limit needs on
   its own side (the Persian Gulf beside the Gulf of Oman came out deeper than ETOPO and stayed warm
   against OISST in a coupled run). The smoothing runs to convergence. The deep-water limit
   `--deep-depth` / `--rx0-deep` (a pair whose shallower column is at least that deep takes that limit)
   is off by default at every resolution. The smoothing does not deepen the sill of a joined sea, nor
   of a basin of at least 50,000 km2 that the grid and ETOPO both enclose, whichever sill is the
   shallower (`--keep-sills source`, the default): where it would take a cell of the basin's best
   passage past the grid's sill, the cell is held there and its neighbours are made shallower to meet
   rx0 instead, each at its pair's own limit (a sill held on the shelf lets its neighbour reach rx0
   0.35). The cost: a basin behind a shallow sill (the Sea of Japan) is shallower than in ETOPO, and
   the open ocean beside the held sill comes up toward it. Why the sill keeping at all: plain smoothing
   deepens a sill made of single shallow cells among deep ones, so deep water of two basins meets at
   the same depth (the Sulu and Celebes Seas) and drives a fast near-bottom current in the first days.
   The basin is not set to ETOPO's sill, which in one coarse cell would make the basins behind it a few
   hundred metres deep. `--keep-sills all` keeps every enclosed basin's sill on the grid's own cell
   means (island-arc ridges are then held shallow and the trenches beside them shoal); `--keep-sills
   joined` keeps the joined seas' only.
   **A shallow sea behind its only connection:** the slope limit moves both cells of a pair that
   breaks it, so where a shallow sea's only way out is one face into deep water the ladder from the
   deep side would climb up into the whole sea, which has no other neighbour to hold it (the Sea of
   Azov at 1 degree, pulled down across Kerch). So before the smoothing the faces the grid will open
   are found (water joining the two cells, or a surveyed strait's path), and where the only open face
   into water of mean depth under 200 m (`SHALLOW_SEA_M`, the shelf depth) steps down into it beyond
   the pair's limit, the limit is not held across any face between that sea and the wet cells around
   it. That face is open level by level only as deep as its shallower column, so the deep side's water
   below the sea's floor neither flows in nor drives the current there;
8. gives each face the open share of its width where a strait is narrower than the face (a
   porous face): over the 60 arc-second columns between the two cell centres, the water in
   each column (each 60 s cell's depth, at most the face's depth) over the face's full width at
   the face's depth; the face takes the smallest when under half of that column is wet (a coast
   the cell masks already draw is left alone). Only water that joins the two cells counts. A face
   with a dry column is closed, an isthmus narrower than a cell (the Isthmus of Panama at 1
   degree), unless a joined sea's passage crosses the face itself: then it keeps one 60 s cell of
   its width, open down to that sea's sill and no deeper (`passage` faces in the log). The sea level
   and the tracers move water through a face in proportion to its share; its current is the
   strait's own, slowed by the head lost where the strait opens out again ((1 - share)^2 u |u| / 2
   over the face's length, Borda-Carnot) and by friction along the strait at its own depth (cd_bot
   u |u| x the strait's share of the face's length / the mean depth of its narrowest section; the
   grid's FDEP0001 block), on every level, and its Coriolis force on the faces around it is weighted
   by its share. A narrowed face is open level by level (the grid's FLEV0001 block): at a depth z,
   the 60 s water deeper than z that joins the two cells, and the narrowest section of it, averaged
   over the level; zero below the deepest water that joins them (the sill; the table's straits are a
   channel of their width to their sill). The face's share is its levels' depth mean, the layers
   move water through each level's share, the barotropic transport and its forcing are over the open
   section only, a closed level's velocity is 0, and the strait's friction uses the joined section's
   own depth. A joined section is open at least 10 m deep, its area kept (the surface stress, applied
   explicitly, needs water under it); a face no deeper than 10 m (between two columns on the depth
   floor) is open over its whole depth.
   **A strait's only passage over a sill:** a face that is the only open face between two waters of
   at least 50,000 km2 each (a bridge of the wet cells' graph, `strait_bridges`) and that the rule
   above leaves open across its width, but whose two cells' 60 s water does not join below the
   shallower cell's depth (a sill under the face), takes its joined water's width level by level as a
   narrowed face does, closed below the sill (`sill_faces` in bathy.json; `sill face` in the log): at
   0.25 degree Gibraltar's face over the Camarinal Sill, at 1 degree the Strait of Hormuz. Over the
   open ocean's ridges and slopes the faces keep their cells' depths.
   **The Dover Strait at 0.25 degree** (the strait table's `faces` row): the strait crosses a cell
   corner aslant and Cap Gris-Nez stands in the corner cell, so the narrowest 60 s column between
   the centres took the cape as a strait on both of that cell's open faces. The 60 s source is right
   there, so the row burns nothing: only the two constricted faces its path crosses take the strait's
   width, with the table's friction along it.
   Wet cells no open face joins to the ocean are made land (`cut_off_removed` in bathy.json);
9. writes `grid.bin` and `bathy.json`. The report counts the wet cells of Drake Passage,
   Bering Strait, the Indonesian passages and Gibraltar, and lists the joined seas with their
   sills (`seas_joined`) and what the sill keeping held (`sills`). **Read it**: a closed strait
   is a different ocean.

   Sills shallower than 10 m are 10 m in the grid (`--h-min`; the face's share keeps the
   surveyed cross-section). The Black Sea is in at 0.25 degree through the strait table's
   Bosporus (land in ETOPO's 60 arc-second cells); at 1 degree the Bosporus lies inside a Black
   Sea cell. The Caspian and the lakes stay out at every resolution.

`gpuwm-ocean-bathy --help` (the program is in the installed package's `libexec` folder) lists
the options.

## The air mesh

The air (analysed or the stand-in slab) lives on the package's own icosahedral Voronoi mesh
(`gpuwm_ocean.mesh.icosahedral(level)`, `10 * 4**level + 2` cells): level 4 (2,562 cells,
about 480 km) with the 5-degree grid, level 5 (10,242 cells, about 240 km) with the
1-degree and real grids. `--atm-mesh FILE` reads an MPAS-format grid file instead
(`latCell`, `lonCell`, `areaCell`, `cellsOnCell`, `nEdgesOnCell`; needs netCDF4). An outside
atmosphere brings its own cells through the coupling interface (docs/coupling.md): any list
of cell centres and areas.

Fields pass between the ocean grid and the air cells through one set of remapping weights,
built by `gpuwm-ocean-remap` and cached under the sha256 of the grid, mask and mesh, so a
changed mask never reads old weights. The overlap is sampled (docs/ocean.md); constants and
area integrals are kept to rounding.

## The real-Earth start

```
gpuwm-ocean fetch --date 2026-11-08                     # about 1 GB from NOAA, kept; the air for 30 days
gpuwm-ocean init --date 2026-11-08 --res 1 --out case1  # --days N: the days of air the case holds (30)
gpuwm-ocean run --case case1 --days 10 --maps --out r1
```

(`gpuwm-ocean real` does the three in one.)

**The start is a climatological ocean with the observed surface of the day, at rest. It is
not an ocean analysis.**

| Field | Source | How |
|---|---|---|
| Ocean temperature and salinity | World Ocean Atlas 2023, 1 degree, 1991-2020: the month of the start down to 1,500 m, the annual mean below | Each model cell takes the 1-degree value holding it (at 0.5 and 0.25 degrees repeated, not interpolated). A wet cell WOA has no water for at a depth takes WOA's water at that depth nearest it through the model's own water (open faces between wet cells: from the same sea, or through the straits the grid opens, never across land), or, where none is reached, the value above it in its column; then the profile is interpolated in depth to the model's levels. |
| Sea-surface temperature of the day | NOAA OISST v2.1 daily, 0.25 degree | The difference between OISST and the WOA surface value is added to the temperature with an e-folding depth of 30 m. Floor -1.85 C. `case.json` records the root-mean-square difference. |
| Currents and sea-surface height | none | **At rest.** The currents spin up during the run; the first days show that adjustment. |
| Boundary-layer depth | none | 20 m everywhere; diagnosed from the first step on. |
| Ice concentration | OISST v2.1 of the day | Cells under 0.15 are set to no ice. |
| Ice thickness, snow, ice temperatures | **assumed: no source gives them** | 1.5 m of ice and 0.15 m of snow in the north, 0.8 m and 0.05 m in the south; surface temperature `min(GFS 2 m temperature, 271 K)`; layer temperatures linear from the surface to -1.8 C. |
| The analysed air (the default air of a run) | NOAA GFS 1 degree, the 00 UTC cycle of each day of the run (`air.npz`) | Every 6 hours: 2 m temperature and specific humidity, 10 m wind and surface pressure (instantaneous, linear in time between them), and the 6-hour means of downward shortwave, longwave and precipitation (held over their 6 hours), from the hours 6 to 24 of the day's own cycle; the start from the 00 UTC analysis. A day with no cycle yet (the run goes past today: a forecast) takes the newest complete cycle's forecast at its lead, and past its last hour (384 h) holds that hour; `case.json` (`air`) counts each kind. Only these eight records are downloaded from each file (by byte range from NOAA's `.idx` inventory, about 0.6 MB a file). |
| The stand-in atmosphere (`--air standin`) | NOAA GFS 1 degree, 00 UTC cycle of the day | 2 m temperature and humidity, 10 m wind and surface pressure at f006; downward shortwave, longwave and precipitation as the mean of the 6-hourly averages f006 to f024. The stand-in relaxes to this one day for the whole run: no diurnal or seasonal cycle. |

What follows from each air is measured in docs/ocean.md ("The air"). Under the stand-in the sea
warms by about 2.6 K against NOAA's analysis in 30 days; under the analysed air it stays within a
few tenths of a kelvin of it.

`case.json` records every source file with its sha256, the assumed values, the wet-cell
count and the ranges of the starting fields.

### A start from the ocean analysis of the day (`--start rtofs`)

```
gpuwm-ocean fetch --date 2026-11-08 --analysis rtofs     # add --ocean-only for a coupled atmosphere
gpuwm-ocean init  --date 2026-11-08 --res 1 --start rtofs --out case1
```

This start takes the ocean from NOAA's global Real-Time Ocean Forecast System (RTOFS), its
00 UTC nowcast of the start day. The source is the NOAA Open Data Dissemination bucket
`noaa-nws-rtofs-pds`: public, no login. NOAA data are US government works; cite the source and
imply no endorsement.

| Field | From RTOFS | How |
|---|---|---|
| Temperature, salinity | the nowcast's 41 hybrid layers at 1/12 degree | Each RTOFS cell's layers are remapped conservatively onto fixed depth bins (5 m to 100 m, then 25, 50, 100 and 250 m), and each cell goes to the 0.25 degree cell holding its centre, weighted by its area times its water in the bin: every 0.25 degree cell is the average of the water at the same depth, and its heat and salt content are kept. The result is summed to 0.5 or 1 degree the same way, and taken to the model's levels linearly in depth between bin middles. Where the model's sea floor is deeper than the analysis's water (coastal cells, ice-shelf cavities), each depth takes the analysis's water at that depth nearest it through the model's own water, never across land, as the WOA start does; sea level and the OISST surface at cells it has no water for (straits the grid opens) are filled the same way. |
| Surface temperature | **the day's OISST, by default** (`--surface oisst`) | The OISST of the start day minus the start's top-level temperature, added to the profile decaying as exp(-z / 30 m), the same rule as the WOA start: day 0 reads OISST by construction (to the 1 degree cell mean). `--surface rtofs` keeps RTOFS's own surface, an independent check of day 0 against OISST. |
| Currents | layer velocity plus the barotropic velocity | Turned from RTOFS's grid directions to east and north, binned the same way, and put on the model's cell faces. The barotropic transports follow from them. |
| Sea level | the nowcast's sea-surface height | Binned by area; its area mean over the model's ocean is set to zero, the model's mean sea level. |
| Ice concentration | the NOAA/NSIDC Climate Data Record of passive-microwave sea-ice concentration, version 6 (G02202), of the day: public, no login; cite Meier et al. (2026), doi:10.7265/b18j-z797 | Mean of the 25 km cells in each 0.25 degree cell; RTOFS's own cover where NSIDC has none. Cells under 0.15 are set to no ice. |
| Ice thickness | the nowcast's sea ice | Over the ice; snow is still assumed (RTOFS gives none): 0.15 m north and 0.05 m south. |

Coastal columns that are ocean in the model but land in RTOFS take their neighbours' values;
`case.json` counts them. The archive is large: `fetch` converts it to the 0.25 degree grid
(`dated/YYYYMMDD/rtofs/rtofs_0p25/`) and removes the archive. The bucket holds a few weeks of
days.

**The enclosed seas adjust over the first days.** RTOFS holds its marginal seas at levels its
own 1/12 degree flow keeps up (momentum advection, the straits' own hydraulics); the 1 degree
model, with no momentum advection and its straits a fraction of one face, cannot hold them, and
each sea moves to its own balance against the water beside its strait: the Red Sea and the
Persian Gulf settle first, the Black Sea rises slowly, and the Mediterranean falls for longer
while its outflow fills the bottom of the Gulf of Cadiz cells beside
Gibraltar, which the 1 degree RTOFS start lacks. Strait flows over these first days carry this
adjustment as well as the real exchange.

**The same date can give a different start later.** NOAA publishes a preliminary OISST file
for a day and replaces it by a final one about two weeks later; `fetch` takes the final file
when there is one and records which it took (`oisst_kind`). The GFS and OISST files are not
pinned. To rerun a case exactly, keep its folder (`grid.bin`, `start.npz`), or the data
folder it was built from.

## The case folder

A case is a folder with three files the model reads, and two reports.

**`grid.bin`** (little-endian): 8 bytes naming the grid program that built it, `RGRD` and its
number in four digits (`RGRD0010` in 0.1.0; a grid of an older program is refused by name, with
the command that rebuilds it); three unsigned 32-bit integers `ny`, `nx`, `nz`; then float64
arrays in this order:

| Array | Length | |
|---|---|---|
| `lat_t`, `lon_t` | `ny`, `nx` | cell-centre latitude and longitude, degrees |
| `lat_edges`, `lon_edges` | `ny + 1`, `nx + 1` | cell edges, degrees |
| `dx_t`, `dy_t`, `dx_v`, `f_cor` | `ny` each | zonal and meridional cell size at the centre (m), zonal size at the north face (m), Coriolis parameter (1/s) |
| `area_t`, `mask_t`, `mask_u`, `mask_v`, `H`, raw depth, elevation | `ny * nx` each, row by row | cell area (m2), wet masks at centres and at east and north faces (1 or 0), the model depth (m), and two fields kept for reference |
| `dz_frac`, reference thickness, `z_center`, `z_edges` | `nz`, `nz`, `nz`, `nz + 1` | layer fractions of the depth (they sum to 1), and reference depths |
| the 8 bytes `FACE0001`, then `face_u`, `face_v` | `ny * nx` each, row by row | the open share of the east and north face of each cell (0 to 1; below 1 at straits narrower than the face, 0 across an isthmus) |
| the 8 bytes `FDEP0001`, then `strait_kf_u`, `strait_kf_v` | `ny * nx` each, row by row | a narrowed face's strait: its share of the face's length over its narrowest section's mean depth (1/m), for the friction along it; 0 elsewhere |
| the 8 bytes `FLEV0001`, two unsigned 32-bit counts `n_u`, `n_v`, the cell indices (`j * nx + i`, unsigned 32-bit) of the `n_u` narrowed east faces and of the `n_v` narrowed north faces, then their shares on each level | `nz` float64 a face, face by face, east faces first | a narrowed face's open share on each level (0 below its sill); its depth mean is the face's `face_u` / `face_v`; a face not listed is open at its share on every level |

**`start.npz`** (NumPy, float64). Ocean and ice arrays are `(ny, nx)` or `(levels, ny, nx)`;
air arrays hold one value per air cell.

| Name | Shape | Unit |
|---|---|---|
| `ocean_T`, `ocean_S` | `(nz, ny, nx)` | degrees C, psu; 0 on land |
| `ocean_u`, `ocean_v` | `(nz, ny, nx)` | m/s, on east and north faces |
| `ocean_eta`, `ocean_ubt`, `ocean_vbt` | `(ny, nx)` | sea-surface height (m), depth-mean velocity (m/s) |
| `ocean_hbl` | `(ny, nx)` | boundary-layer depth (m); its starting value is not used |
| `ice_ice_conc` | `(ny, nx)` | ice concentration, 0 to 1 |
| `ice_ice_vol`, `ice_snow_vol` | `(ny, nx)` | ice and snow volume per unit cell area (m): concentration times thickness |
| `ice_tsfc` | `(ny, nx)` | ice surface temperature (K) |
| `ice_T_ice` | `(4, ny, nx)` | ice layer temperatures (degrees C), top to bottom |
| `ice_u_ice`, `ice_v_ice`, `ice_sig11`, `ice_sig22`, `ice_sig12` | `(ny, nx)` | ice velocity (m/s) and internal stress |
| `air_T_atm`, `air_q_atm`, `air_u_atm`, `air_v_atm` | `(n_air,)` | K, kg/kg, m/s: the start of the stand-in and the targets it relaxes to |
| `air_p_atm`, `air_swdn_atm`, `air_lwdn_atm`, `air_precip_atm` | `(n_air,)` | Pa, W/m2, W/m2, kg/m2/s: held for the whole run |
| `mesh_level` | scalar | the icosahedral level of the air mesh (5) |

**`air.npz`** (NumPy, float64): the analysed air, one record every 6 hours from the start.

| Name | Shape | Unit |
|---|---|---|
| `t_s` | `(n_records,)` | seconds from the start: 0, 21,600, ... |
| `T_atm`, `q_atm`, `u_atm`, `v_atm`, `p_atm` | `(n_records, n_air)` | K, kg/kg, m/s, Pa: instantaneous at each record, linear in time between them |
| `swdn_atm`, `lwdn_atm`, `precip_atm` | `(n_records, n_air)` | W/m2, W/m2, kg/m2/s: the mean of the 6 hours that end at the record (record 0 holds record 1's) |
| `source` | `(n_records,)` | text: `analysis`, `analysed`, `forecast` or `held`, the cycle and the forecast hour |

A run may be as long as its case's air; a longer one is refused by name (build the case with
more `--days`, or run `--air standin`). A case built by 0.1.1 has no `air.npz`: a run of it is
refused by name too (run `init` again, or `--air standin`).

**`case.json`** and **`bathy.json`** are the reports of `init` and of the grid program.
`remap/` appears beside them at the first run (the cached weights).

## Restarts

`run` and `real` write `restart.npz` beside their record (`--no-restart` skips it), and
`run --restart FILE` continues from it for `--days` or `--steps` more:

```
gpuwm-ocean real --date 2025-11-08 --res 1 --days 15 --air-days 30 --out first
gpuwm-ocean run --restart first/restart.npz --days 15 --out second
```

**A run continued from its restart is the run that was never stopped, to the byte**, in a new
process, on either forward. Measured on the real 1 degree case of 2026-11-08 (0.1.2, gpuwm
3.0.11, a 32 GB sm_120 card): 15 days and then 15 days from the restart gave the end state of
30 days straight, the same sha256, with the fast forward path (the default) and with
`GPUWM_OCEAN_FAST=0`, through `run --case` and through `real` (the stand-in air). On the analysed
air, the default of a real case: on the real 1 degree case of 2025-11-08 (gpuwm 3.0.12, a 32 GB
sm_120 card), the two lines above gave the end state of `real --days 30 --air-days 30`, the same
sha256, with the fast forward path and with `GPUWM_OCEAN_FAST=0`.

On the analysed air the restart carries the clock: the continued run reads the air of its own
days, so the case must hold the air of both parts (`real --air-days N`, or `init --days N`). A
continued run that would end past the case's air is refused by name before any step.

A restart file holds everything the next step reads:

| In `restart.npz` | |
|---|---|
| `ocean_T` to `ocean_hbl`, `ice_ice_conc` to `ice_sig12`, `air_T_atm` to `air_precip_atm` | every array of the state, under the names of `start.npz` (the table above) |
| `q_frazil` | the frazil heat the last ocean step formed, which the next ice step takes in (a `start.npz` has no place for it: a start begins with none) |
| `target_T`, `target_q`, `target_u`, `target_v` | the air slab's relaxation targets, apart from the air's state (in a `start.npz` the air fields are both; after a step they differ) |
| `meta` | the clock (steps since the start, the step length, the start date, the valid time), the river runoff's date, the forward that wrote it, the air it ran on (analysed or stand-in), the model's settings, the sha256 of the grid, the air mesh, the remapping weights and the state, and the release that wrote it |

The continued run counts its steps and days from the start of the first part: its maps carry
the valid time, `--every` prints at the same steps as one run would, and the river runoff takes
the same days. The case or grid is the restart's own unless `--case` or `--grid` names it (a
case folder that moved).

Refused by name, before any step, because the continued run would not be the uninterrupted
one: a restart written by another release; one of another grid (another shape, or the same
shape with other depths, masks or faces), another air mesh, or other remapping weights; one
written by the other forward (the fast forward path and the reference kernels differ at
round-off; `--strict` continues only a strict restart, and only `--strict` continues one); one
written with another step length, named parameter, smoothed variant or river runoff; one written
on the other air (analysed or stand-in; a real case run on the stand-in air is continued on it
without `--air`); and a copy whose arrays do not match the sha256 written beside them. A `start.npz` or an `end_state.npz`
given to `--restart` is refused too: they are starts (below), not restarts.

From Python:

```python
from gpuwm_ocean import CoupledOceanIce, restart
m = CoupledOceanIce.real("case1")
end, _ = m.run(m.initial_state(), 1440)                 # 15 days
restart.write("r.npz", m, end, step=1440, start="2026-11-08")
m2 = CoupledOceanIce.real("case1")                      # in this process or another
s, meta = restart.load("r.npz", m2)                     # sets m2's air targets (and clock) from the file
end2, _ = m2.run(s, 1440)                               # = 2,880 steps straight, to the byte
```

## A different start

To start from an ocean analysis, from the state of another model, or from different ice: build
the case with `init` (for the grid, the mask and the air fields), then write the new fields over
the arrays of `start.npz` under the names, shapes and units above, on the grid of `grid.bin`,
with land cells at 0. `run --save` writes a run's end state as `end_state.npz` under these same
names, so it can be written over a case's `start.npz` as it is. Keep to the model's
conventions:

- temperature is in degrees C;
- velocities belong on the faces of the C grid and must be 0 on closed faces (`mask_u`,
  `mask_v`);
- ice volume is per unit cell area, not thickness;
- an ocean that is not at rest should bring a sea-surface height consistent with its flow,
  or the first hours are an adjustment.

**A start is not a restart.** A run from a `start.npz` begins with no frazil heat
(`q_frazil` 0), relaxes its air to the air it starts from (the `air_*` arrays are both the
air's start and its targets), and counts its days from the case's date. So a state written over
`start.npz` starts a new run from that state; it does not continue the run that made it. Over
15 days on the real 1 degree case, starting again from day 15's state this way moved the day-30
sea-surface temperature by 0.12 K rms (1.6 K at most) with the case's own air kept, and 1.2 K
rms (3.3 K at most) with the day-15 air written over the targets as well, against the run never
stopped. To continue a run, use its `restart.npz`.

From Python the same state is a dict: `model.initial_state()` returns it, and
`model.run(state, steps)` takes any state of that layout, so a start can also be built in
memory:

```python
from gpuwm_ocean import CoupledOceanIce
m = CoupledOceanIce.real("case1")
s = m.initial_state()                    # {"ocean": {...}, "ice": {...}, "air": {...}, "q_frazil": ...}
s["ocean"]["T"] = m.cp.asarray(my_T)     # (30, 180, 360) float64, degrees C
end, _ = m.run(s, 96)                    # one day
```

A run continued in memory this way (`m.run(end, ...)` on the same model) is exact too: the
model's air targets and clock are those of the run that made `end`. With the analysed air the
model has a clock: `initial_state()` sets it to the start, and each `run` reads the air at its own
time and moves the clock on, so `m.run(end, 96)` is the second day. A run continued in another
process sets the clock to the time its state is from first: `m.set_time(86400.0)` before
`m.run(saved_state, 96)` (a restart file does this itself, see Restarts). The stand-in air has no
clock.
