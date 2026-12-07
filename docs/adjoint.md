# gpuwm-ocean: tangent-linear and adjoint

## What is differentiated

- **All 16 forward kernels** have a tangent-linear and an adjoint kernel:
  - ocean: equation of state, KPP, baroclinic momentum, the barotropic eta and velocity
    substeps, the barotropic reconciliation, horizontal and vertical tracer transport;
  - sea ice: EVP stress, EVP momentum, transport with the area cap, thermodynamics;
  - coupler: bulk fluxes, the ice-ocean merge, the remapping;
  - the air slab.
- The derivative kernels are **generated** from the forward source by gpuwm's `cuda-ad-gen`
  (operator overloading in `gpuwm/ad/headers/ad_dual_rev.cuh`). They are committed in
  `gpuwm_ocean/kernels/generated/`. Each file names its forward file and that file's sha256;
  a test fails if a forward kernel changes under them, and `tools/regen.py --check` rebuilds
  them byte for byte.
- **By default nothing is frozen and nothing is replaced** (`--mixing exact`, the default;
  `--mixing held` is the approximate opt-in described under "Held mixing" below). The few
  operations the coupling does in Python (taking the top level of a field, a sign flip, a unit scale, the mean of the EVP
  subcycles' ice-ocean stress) have exact linear adjoints.
- **The forward model is the forecast model**, with no smoothed copy: the reference kernels,
  which every recorded run and every forward run of the derivative tools take. Since 0.1.1 a
  plain `run` or `real` takes the fast forward path instead: the same equations in fused
  float64 kernels with the operations in another order, which matches the reference kernels'
  forecast to round-off and has no derivative of its own (`GPUWM_OCEAN_FAST=0` runs the
  reference kernels; docs/options.md). The kernels contain
  smoothed switches (tanh, `sqrt(x^2 + e^2)`, softplus), and the derivatives are exact for
  them. They also contain **hard switches**, differentiated on the branch the forward takes:
  - the KPP boundary-layer depth: the first crossing of the critical Richardson number, and
    the Ekman and Monin-Obukhov caps;
  - the monotonized-central tracer limiter;
  - `fmax(0, q_frazil)` where the ice takes the frazil heat;
  - `fmax(0, x)` on the incoming shortwave, longwave, snowfall and humidity in the ice
    thermodynamics;
  - clamps on salinity, ice temperature, ice amount and specific humidity.

  Across a switch the derivative is one-sided. A perturbation that crosses one sees a
  different model from the one the gradient describes, so the gradient holds only for
  perturbations small enough to cross no switch. The Taylor windows below measure that size.
- The boundary-layer depth `hbl` is diagnosed in every step, and its input value is never
  read, so its gradient is exactly zero.

## How it runs

- A run with `record=True` keeps every operation and the arrays it used. No array is written
  after it is made, so no snapshots are needed.
- `model.adjoint(...)` walks the record backwards and calls the generated adjoint kernels
  through `gpuwm.ad.kernels.DerivativeKernels`. Each GPU thread keeps a tape. Row kernels are
  launched in row tiles, so a tape stays under 1 GiB per launch.
- `model.tangent(...)` walks the record forwards.
- `model.adjoint_checkpointed(...)` keeps at most `slots` states and recomputes the rest by
  `gpuwm.ad.revolve`, which runs the fewest forward steps for the number of slots.
- **Scatter modes.** In `atomic` mode, the default for `sensitivity`, leaf adjoints are added
  with atomics; it is fast, but two runs are not bit-repeatable. In `deterministic` mode, used
  by `adjoint-test` for G4 and for the checkpoint check, the bytes repeat; it is much slower.
- **Precision.** Float64 only. Float32 is refused (docs/ocean.md says why).
- **Numerics.** The default is NVRTC's default arithmetic, with contraction on. `--strict`
  compiles every kernel with `--fmad=false --prec-div=true --prec-sqrt=true` and sets
  `GPUWM_NUMERICS=strict`. Strict is a proof mode; the checks below use the default.
- Nothing of `gpuwm.ad` is imported by a forward run. A CPU test checks this.

## The checks

These are the four checks every gpuwm adjoint is judged by (`gpuwm.ad.gates`). G1 is adapted,
because this model has no earlier released version to compare with. Run them with:

```
gpuwm-ocean adjoint-test --grid idealized-5deg --spinup-steps 1440 --windows 1,6 --release --json r.json
gpuwm-ocean adjoint-test --case case1 --spinup-steps 96 --windows 1,6 --release --json r1.json
```

- **G1** has three parts:
  - a run that records equals the same run without recording, byte for byte;
  - the window's end state equals one computed in a separate process that never imports
    `gpuwm` (equal sha256 over every array), so the compiled forward does not depend on the
    derivative code;
  - per kernel, the primal that the tangent-linear kernel computes is compared with the forward
    kernel on the same inputs. The rule is a relative difference of at most 1e-4.
- **G2** compares the tangent-linear with the adjoint by a dot product:
  - per kernel, on inputs captured from a model-evolved step;
  - for the whole coupled model, over every window;
  - the rule is 1e-12 in float64.
  - It is judged in the sum-of-squares form `<TL dx, W TL dx>` against `<dx, AD(W TL dx)>`,
    with `W` positive (1/scale^2 per field for the whole model, 1/mean^2 per output for a
    kernel). Every term of the left side is positive, so the comparison holds no cancellation.
  - The verdict judges the whole model over one step (the whole step). Longer windows are
    recorded with their **ordering spread**: how far the adjoint side moves when only the order
    of its float64 additions changes (atomic against fixed-order scatter). A longer window
    holds at 1e-12 or within its ordering spread (`holds`; `holds_at_1e-12` keeps the strict
    reading): a difference smaller than what reordering the sums alone makes cannot tell a
    wrong derivative from rounding, and a wrong one misses by orders of magnitude more. The
    receipt's `all` uses that reading; `release_rule` does not look at longer windows.
  - The random-weight form `<TL dx, w>` against `<dx, AD w>` is recorded beside it, with the
    difference also measured against the summed magnitude of its terms. Its terms have both
    signs: on the real 1-degree grid a sum of about a million of them cancels by about three
    orders of magnitude, and its relative difference then shows that cancellation as much as
    the derivative.
- **G3** compares finite differences of the forward model with the adjoint's directional
  derivative.
  - The finite differences are computed in the separate clean process.
  - 15 sizes over 7 decades are fixed before the run.
  - Each of the 26 fields is tested alone, and also the ocean, ice, air and all groups.
  - Both random (white-noise) and smooth (large-scale) directions are used.
  - Ice fields are perturbed where the concentration exceeds 0.05.
  - Amounts the model clamps at zero (`q_frazil`, ice and snow volume, incoming shortwave and
    longwave, precipitation, humidity) are perturbed only where they are positive, and by at
    most half their value, so no tested size carries one across its clamp. The concentration
    also stays at least half its distance from 1. Without this rule a real case tests the
    clamps and not the derivative: the polar night has exactly zero shortwave, and a frazil
    flux of 1e-7 W/m2 crosses zero under a perturbation of 1e-6 of its 0.1 W/m2 scale.
  - The derivative uses the perturbation the inputs really took after rounding.
  - Each result is classified by `gpuwm.ad.gates.taylor_test`: taylor, first-order,
    not-judgeable, held, or fail. The count of KPP level changes and frazil switches is
    recorded for every size, on both sides: the end states of `x + e d` and `x - e d` are each
    compared with the base's (`switch_counts_both`), and a size counts as switched when either side
    switched (a switch on the - side alone moves the central difference as much as one on the + side;
    each side's counts are kept in the receipt).
  - One rule is added on top: a fail where a counted switch changed at **every** tested size
    is recorded as not-judgeable, with the classifier's own outcome kept beside it. Finite
    differences of a function that is not differentiable at any tested size cannot judge a
    derivative.
  - The ladder goes below 1e-7 when it must (release size): a direction the fixed 15 sizes fail
    while its one-sided remainder at 1e-7 is still above 100 x the noise floor is run again in the
    clean process at 10^-7.5, 1e-8, 10^-8.5 and 1e-9, and each of those sizes joins the ladder, in
    order, while its own remainder stays above 100 x the floor (`extension_kept`); the extended
    ladder is classified by the same `taylor_test` with the same slope, window and 2 % rules, and the
    fixed ladder's outcome is kept beside it (`ladder_extension`). A switch counted down to 1e-6 and
    no further leaves only two clean sizes on the fixed ladder, one short of a first-order window;
    below 1e-7 the switch is gone and the derivative is judged there. A wrong derivative fails on the
    extended ladder as on the fixed one (`tests/test_ladder_extension.py`).
  - The noise floor is measured, not only computed. The clean process also runs every direction
    at +-1e-9 and +-2e-9; `J(2h) - 2 J(h) + J(0)` has no linear and no second-order part there, so
    it is the forward's own run-to-run rounding difference, pooled over the window's directions
    into one standard deviation `sigma` (`measured_floor`), recorded for every window. Over the
    longer windows the remainders are judged against the computed floor or `8 sigma`, whichever is
    higher; the one-step window, which the release rule judges, keeps the computed floor. On the real
    1-degree case `sigma` is 6.1e-10 over one step and 9.2e-9 over 6 steps (a 24 GB sm_89 card, 67f39cf; the
    computed floor is 1.9e-11). The
    forward is deterministic (a repeat gives the same bytes), but any change of its input bits, 1e-14
    of a direction included, moves the rounding of every later operation: the barotropic
    transports' forcing is a small difference of large vertical sums, and the frazil flux moves by
    4.5e4 W/m2 per kelvin of temperature at the freezing point, both under large weights in J.
  - Over a longer window, a fail along which neither the derivative nor the finite differences change J by
    100 x `sigma` at 3 sizes over a decade is recorded as not-judgeable ("below the forward's own
    floor"; `below_floor`), with the classifier's outcome kept: at no size can finite differences
    judge the derivative to the classifier's 2 % band. A wrong derivative of a direction the forward
    moves still fails, because its finite differences resolve the sizes.
  - The release rule: every direction over one step is a taylor or first-order pass, held,
    or not-judgeable with its switches counted. A fail over a longer window does not block a
    release, but it must be named in the scoped-out section below; `tools/release_gate.py`
    refuses a cut that finds an unnamed one.
- **G4**: two adjoint runs in deterministic mode give the same bytes, and a zero seed gives
  exactly zero.
- **Checkpoints**: the gradient over the 6-step window, reversed with 3 slots and with 6 slots,
  equals the gradient of the whole recording byte for byte, and uses the optimal number of
  forward steps.

## Results

The scope of every number in this section:
- 5 degrees and 1 degree: the release gate's run of commit b5a13ed (1 Dec 2026), installed
  from its Linux wheel (sha256 6534bd7a...), on a 32 GB sm_120 card (compute capability 12.0)
  on a workstation (`tools/release_gate.py`: the card tests, then the 5 degree and the real
  1 degree stages, each in its own lease). The gates' code is that commit's: the Taylor ladder
  below 1e-7 (G3), switches counted on both sides, and the measured floor for the longer
  windows;
- CuPy 14.2.0, NVRTC 13.5, NumPy 2.5, Python 3.12;
- gpuwm 3.0.8 from a release build made before the final one. The parts of gpuwm the ocean
  uses (in `gpuwm.ad`: the gates, the checkpoint schedule, the kernel launcher and the tape;
  and `cuda-ad-gen`, whose output for these kernels is byte for byte the same) did not change
  in the published 3.0.8;
- float64, default numerics;
- windows of 1 and 6 steps.

### Idealized 5 degrees

36 x 72 x 12, dt 1,800 s, a 2,562-cell slab mesh. The checks start after a 30-day spin-up
(1,440 steps) from the analytic start. The release gate's 5 degree stage took 175 s and held
5,664 MiB of card memory at its peak.

| Check | Result |
|---|---|
| G1 record against no record | 0 bytes differ (1 and 6 steps) |
| G1 clean process | equal sha256 (1 and 6 steps); no `gpuwm` module was loaded there |
| G1 per kernel | worst 7.3e-15 relative (EVP momentum); 9 of 16 kernels 0 |
| G2 whole model | 2.7e-16 (1 step), 1.2e-15 (6 steps; ordering spread 8.8e-16). Random weights: 4.0e-14 and 3.1e-15 |
| G2 per kernel | all 16 at or under 4.5e-14. Random weights: 15 at or under 3.0e-15, sea-ice transport 5.5e-11 (see below) |
| G3, 1 step | 47 taylor, 13 first-order, 0 fail |
| G3, 6 steps | 40 taylor, 20 first-order, 0 fail |
| G4 | 0 bytes differ; zero seed, 0 non-zero words |
| Checkpoints | 3 slots (7 forward steps) and 6 slots (5), both byte-equal to the full recording, both optimal |

**How far the gradient holds.** The largest size in each field's Taylor window bounds the
perturbations for which the remainder still falls as size squared. Sizes are in units of the
field scale: 0.1 K for T, 0.05 psu for S, 0.01 m/s for currents, 0.2 K for air temperature.
- Ocean temperature, random direction: up to 1e-2 (1e-3 K) over 1 step, and only up to 3e-4
  (3e-5 K) over 6 steps. With a smooth direction: 0.1 (0.01 K) and 1e-3 (1e-4 K).
- The ocean group: up to 3e-3 over 1 step, and 1e-3 over 6 steps.
- The ice group holds up to 0.3 over 1 step and 0.1 over 6 steps; the air group up to 1 and 3e-2.
- Fields the model treats nearly linearly show **first-order** agreement over most of the 15
  sizes, with no curvature to measure: the barotropic velocities, the EVP stresses (damped
  within the 20 subcycles), sea-surface height and pressure with smooth directions.

**A G3 failure found and repaired.** An earlier receipt failed the ice group, random
direction, over 1 step: the central difference agreed with the adjoint to 2e-5, but the
remainder fell only as size to the first power. It was located by comparing the one-sided
responses cell by cell. Two cells near 77 N held a frazil flux of 9.3e-8 W/m2, and the
direction moved it by -0.21 times the size, so from a size of about 5e-7 up the perturbed run
clamped it at zero. The test was measuring `fmax(0, q_frazil)`, not the derivative. The
direction rule above (at most half of each amount) repairs it, and the same rule repairs the
real-Earth shortwave fails (below).

**The per-kernel G2 for sea-ice transport, random-weight form.** TL and AD agree to 5.5e-11
relative in that form, and to 4.5e-14 in the gated sum-of-squares form. Measured
against the summed magnitude of the terms the difference is 3.6e-13, against 7e-17 or less
for every other kernel. The cause is the conditioning of the forward arithmetic, not a wrong derivative:
- the layer-temperature update divides the advected enthalpy by (volume + 1e-6 m);
- the smoothed donor cell spreads ice volume to every wet cell of the 5-degree grid, down to
  1e-100 m, so that division sits next to a near-cancellation in almost every cell;
- the tangent-linear and the adjoint evaluate those terms in different orders, and in float64
  they then disagree in about the 12th digit.

A diagnosis at the same state, input by input with random weights on all outputs, put the
difference on the ice-volume input; with weights on the layer temperatures only and tangents on
ice volume only, it sat in the cells holding the least ice.

In the sum-of-squares form no such cancellation enters, and the kernel meets the 1e-12 rule
with the others; the GPU test and the release gate judge every kernel by that form, with no
exception. A change to the forward model that keeps ice out of open water would remove the
cause of the cancellation; that is a physics change, and it is not made in 0.1.0.

### Real Earth, 1 degree, 2026-11-08

180 x 360 x 30, 40,283 wet cells (grid program 10), dt 900 s, 17 barotropic substeps, 30 EVP
subcycles, an icosahedral level-5 slab (10,242 cells). Built by `gpuwm-ocean init --date
2026-11-08 --res 1` from ETOPO 2022, WOA23, OISST v2.1 and GFS. The checks start after 96 steps
(1 day) from the built start. The release gate's real stage took 7,609 s (2 h 7 min) of card
time and held 23,392 MiB of card memory at its peak.

| Check | Result |
|---|---|
| G1 record against no record | 0 bytes differ (1 and 6 steps) |
| G1 clean process | equal sha256 (1 and 6 steps); no `gpuwm` module was loaded there |
| G1 per kernel | worst 1.4e-13 relative (EVP momentum); 9 of 16 kernels 0 |
| G2 per kernel | all 16 at or under 1.4e-16. Random weights: all at or under 4.2e-14 (7.1e-16 of the summed magnitude of the terms) |
| G2 whole model, 1 step | 1.2e-16. Random weights: 1.6e-14, which is 4.4e-16 of the summed magnitude of its terms |
| G2 whole model, 6 steps | 1.2e-13, under the 1e-12 rule; ordering spread 6.4e-14. Random weights: 7.7e-13 (9.4e-15 of the terms). Earlier candidates missed it here (below) |
| G3, 1 step | 43 taylor, 16 first-order, 1 not-judgeable (the whole state, random), 0 fail |
| G3, 6 steps | 10 taylor, 47 first-order, 3 not-judgeable (ocean salinity, the ocean group and the whole state, random), 0 fail |
| G4 | 0 bytes differ; zero seed, 0 non-zero words |
| Checkpoints | 3 slots (7 forward steps) and 6 slots (5), both byte-equal to the full recording, both optimal |

**The 6-step whole-model G2, as it was missed before 0.1.0's fix.** Over 6 steps (1.5 hours) the tangent-linear of a white-noise
direction grows enormously in a few cells: from a white-noise direction over the whole state
(0.1 K in ocean temperature), the largest tangent reaches about 1,400 K in temperature and
1.5e5 in the EVP stresses, and the
sum-of-squares left side reaches 6.5e14, against 1e12 after one step. The model's steep smoothed
switches make this: KPP's `tanh(bfl / 1e-8)` has a slope of 1e8 per unit of buoyancy flux,
and the sea-ice transport divides by (volume + 1e-6 m). An earlier gate receipt (commit
d4ee46c425) measured a difference of 1.7e-10, over the 1e-12 rule and of the size of the
ordering spread: on the same state, the same adjoint with atomic and with fixed-order scatter
differed by 1.0e-10. Split by groups of the
direction and of the weights, every combination lay between 2.6e-12 and 1.3e-10. The 5-degree grid, which has the same machinery over the same 6 steps,
meets the rule (1.2e-15 in this receipt), and every kernel launch of a real step meets it. This points to
float64 rounding on a badly conditioned linearisation, not to a wrong derivative, and it was
reported as a measured miss of the rule until it was found and fixed (next paragraph).

**Where the 6-step miss was, and its fix (0.1.0).** Taken apart operation by operation (each
operation's `<lambda_out, TL(delta_in)>` against `<AD(lambda_out), delta_in>` along the gate's own
direction and seed; real 1-degree case, the 0.1.0 candidate 67f39cf, a 24 GB sm_89 card), the whole miss was in
one kernel, `ocean_tracer_vert_mix`: its six launches carried -6,496 of the window's -6,497 (5.8e-10 of
the left side with fixed-order scatter, 3.6e-10 with atomic); every other launch met its own terms to
9e-14 or better, and the Python glue added nothing. It was the same at acda364 (on its own grid program
3 case: 1.4e-9), 0c5ece4 (1.5e-10), c5c2128 (1.3e-9) and 7c85cea (5.2e-10): its size moved with the
state, not with a change since acda364 (that commit's receipt, 1.3e-12 on a 32 GB sm_120 card, was its state's).
It was rounding, not a wrong transpose: built column by column for every wet column (186 input and 61
output words), the kernel's tangent-linear and adjoint are the same Jacobian to 4.8e-13 of each column's
largest entry (median 3e-16, no entry on another branch); the tangent-linear is exactly linear under a
power-of-two scaling of the direction but drifted by 7.6e-10 under a factor of 3, first in this kernel;
and the whole-model miss was 3.6e-10 along the direction, 7.7e-12 along 3 times it and 4.1e-10 along 7
times it (a wrong transpose keeps one relative miss at every scale). The cause was the implicit vertical
step solved as `A x = x_mid + rhs`: its derivative carried Kt's tangent (KPP's steep mixing gives it
1e2 to 1e3) times the levels' whole values, 10 C and 35 psu, which cancel between levels of a well-mixed
column. The step is now solved for its increment, `A (x - x_mid) = rhs - (A - I) x_mid`, with
`(A - I) x_mid` formed from level differences: the same solution (the forecast moves by rounding only),
and the same 6-step test meets the rule, 1.0e-13 and 1.2e-13 (atomic), the kernel's share 0.7 of
1.1e13. `tests/test_vert_mix_increment.py` holds a well-mixed column with steep mixing to it.

**The not-judgeable directions** are white-noise directions that move the ocean in every wet
cell: over one step, the whole state; over 6 steps, ocean salinity, the ocean group and the
whole state. KPP level changes and frazil switches are counted, on one side or the other, at
every size from 1 down to 3e-7 over 6 steps (down to 1e-6 for the whole state over one step),
and at the one or two smallest sizes left without a counted switch the central difference still
varies by more than 5 %, so finite differences cannot judge the derivative there.

**How far the gradient holds over 1 degree.** Largest size of the agreeing window, in units of
the field scale (a Taylor pass unless marked first-order):
- ocean temperature, smooth direction: 0.1 (0.01 K) over 1 step; 1e-3 over 6 steps;
- the ice group, random: 1e-3 over 1 step; 3e-4 over 6 steps (first-order);
- the air group, random: 3e-2 over 1 step; 3e-4 over 6 steps (first-order);
- `q_frazil`, random: 1 over 1 step; 3e-2 over 6 steps (first-order);
- incoming shortwave, random: first-order agreement only, from 1 down over 1 step and from 3e-4 down over 6.

### Scoped out: G3 fails over longer windows

These fails are named here so a release cut can see they are known. The model is not
differentiable along them at the sizes tested; the reason is in each line. **The release gate's
receipt of b5a13ed (1 Dec 2026) has no G3 fail, over one step or over 6** (`G3_fails` and
`G3_longer_window_fails` are empty): the rows below are the fails of earlier receipts on the way
to 0.1.0, kept with their measured causes, so that a later receipt showing one again can be read
against them.

- `real-1deg 6 field:ocean/T:random`, `real-1deg 6 field:ocean/u:random` and
  `real-1deg 6 field:ocean/u:smooth`: KPP level changes are counted at every size from 1 down
  to 1e-6, 1e-4 and 1e-3 respectively, and below that the remainder stops falling with the
  size (for the random current it stays at 1.1e-5 from 1e-5 to 3e-7). That is a jump in the forward, which the
  level counter does not see: KPP's switch between the stable and unstable regimes, with the
  Ekman and Monin-Obukhov caps on the depth, can move the boundary-layer depth within one
  level. The same fields pass over one step or with other directions (ocean T smooth is a
  Taylor pass over 6 steps).

- `real-1deg 6 field:ocean/S:random` (and `field:ocean/T:random` again), on the 0.1.0 grid (the seas
  joined at their sills; gate receipt of 7509447 on a 32 GB sm_120 card, and the same directions, seeds and
  classifier on a 16 GB sm_120 card, the two giving the same switch counts at every size): KPP level changes
  are counted at every size from 1 down to 1e-6 for the random salinity (18,661 columns at 1, 81 at
  1e-4, 6 at 3e-6, 1 at 1e-6, none below) and down to 3e-6 for the random temperature. Central finite
  differences over the adjoint's derivative: salinity 0.22 to 0.37 from 1 to 1e-2, 3.7, 4.7 and 3.1 at
  3e-4 to 3e-5 (where 198 to 33 columns still change level), then 1.005, 1.042, 0.972, 0.997 and
  0.9995 from 1e-5 to 1e-7; temperature 0.87 to 2.2 from 1e-3 to 3e-5, then 0.992, 1.009, 0.976,
  0.932 and 1.000. With the direction zeroed in every column whose boundary-layer depth left its
  tangent after any of the 6 steps, and two cells around (39,064 of 40,291 wet columns: a
  white-noise direction crosses a switch almost everywhere), the same derivative and finite
  differences agree on what is left: salinity first-order within 2 % at all 15 sizes (0.999 to
  1.0004), temperature a Taylor pass (1.0000 from 3e-2 down). The fails are the forward's KPP
  switches crossed by a white-noise perturbation over the whole ocean, not a wrong term
  (`g3six.py` in the release record).

- `real-1deg 6 field:ice/ice_vol:random` and `real-1deg 6 field:ice/sig12:smooth`, after the KPP shear
  floor of 1e-8 (gate receipt of 1bdb032 on a 32 GB sm_120 card): over 6 steps J carries a difference of 1e-8 to
  5e-8 that does not shrink with the size below about 1e-4, 500 to 2,500 times the computed noise floor
  (1.9e-11), with no counted switch at any size. These two directions' 6-step derivatives are small
  (4.3e-2 for the random ice volume, -9.7e-6 for the smooth shear stress), so their change at the small
  sizes does not rise above it: the ice volume's central differences over the derivative are 1.012,
  1.028 and 1.021 from 3e-2 to 3e-3 and 0.992, 0.997, 1.056, 1.028 from 3e-5 to 1e-6, then 2.1 and -0.6;
  the shear stress's are 0.95 to 1.03 from 1 to 3e-2 and wander from 1e-3 down. Over one step the same
  directions pass: the ice volume a Taylor pass over 4 decades, the shear stress first-order within 2 %
  at 14 sizes. The difference that does not shrink is the forward's own floor, not a wrong term or a
  switch: the forward repeats byte for byte, and moved by 1e-14 along either direction its 6-step J
  already differs by 1e-11 to 1e-8, with no word of any kernel output jumping; the same 6-step floor
  (1e-9 to 1.5e-8 at 1e-12 and 1e-14) is there at acda364, 0c5ece4, c5c2128, 7c85cea and 67f39cf, so no
  change since acda364 made it. It lives mostly in the barotropic transports and the frazil flux
  (G3 above, "The noise floor is measured"). What changed is the two derivatives: the shear stress's
  6-step derivative was 3.4e-4 to 9.8e-4 at acda364 and c5c2128 and is 9.7e-6 on this state, so only
  the sizes 1 to 0.1 rise 100 times above the floor, and there the central difference is 0.954 of it
  at 1 (the forward's curvature); it stays named (on a 24 GB sm_89 card at 67f39cf the same direction is a
  first-order pass, 1.0006, 0.9965, 0.9902 from 0.32 to 0.03). The
  random ice volume (derivative 4.3e-2) also crosses an uncounted switch: on the minus side from 1e-4 up
  J carries a constant jump of 5.7e-6 (5.8e-6 on a 24 GB sm_89 card at 67f39cf), which is KPP's boundary-layer
  depth in one column of the Weddell Sea shelf (70.5 S, 58.5 W, 356 m) jumping in the second step
  (12.75 m to 11.53 m between the sizes 3e-5 and 1e-4: a KPP switch inside the window, which the
  count of the end state's levels does not see); it stays named here.

- `real-1deg 6 field:ice/ice_vol:random`, `real-1deg 6 field:ice/sig12:smooth`,
  `real-1deg 6 field:ocean/v:smooth` and `real-1deg 6 group:ice:random`, with the vertical tracer step solved
  for its increment and G3 judged against the forward's measured floor (the six-step lane's 51f8986 and
  5d039fc): the measured-floor rule rescues none of them. The cause, measured: above about 1e-3 the
  directions cross the forward's switches; below about 1e-5 their 6-step change does not rise above the
  forward's own 6-step floor, a standard deviation of 9.2e-9 in J; and the random ice volume also carries
  the uncounted KPP depth jump in one Weddell Sea shelf column at step 2 (70.5 S, 58.5 W, above). Between
  the two the window of sizes is too narrow for a Taylor or first-order verdict. They are not a wrong term;
  a 6-step fail with any other cause is not covered by this line.

- `real-1deg 6 field:ocean/u:random` again, on the grids of programs 8 and 9 (gate receipt of 5008bce on a 32 GB sm_120 card; the same column, to three decimals, on a 16 GB sm_120 card): a KPP boundary-layer level change on
  the minus side only, in one column of the Bay of Campeche (20.5 N, 93.5 W, 1,159 m), at step 6. Its
  boundary-layer depth swings from step to step in the base run (3.49, 1.83, 4.12, 1.94, 1.94, 7.61 m),
  and at step 6 it is 7.61 m at every plus size and at -1e-6, but 4.40, 3.62 and 2.31 m at -3e-6, -1e-5
  and -3e-5. With switches counted on both sides it is counted at 3e-6, 1e-5 and 3e-5 (the count once read
  the plus side alone and saw none there). The clean sizes hold: central / derivative 0.998 at 1e-6 and
  1.003 at 3e-7. At 1e-7 (1.032) the change in J, 1.1e-7, is ten times the six-step forward floor (8
  sigma, 1.1e-8), too close to it to judge to 2 %. It is a switch, not a wrong term.

- `real-1deg 6 field:ocean/S:smooth`, the release gate of 0.1.2 on a 96 GB sm_120 card (the case of
  2026-11-08 built by 0.1.2, whose GRIB2 reader gives the stand-in air float32 values; the 6 Dec gate of
  the 0.1.2 forward work on a 32 GB sm_120 card, with the case built by the earlier reader, had no fail over
  6 steps): KPP level changes and frazil switches are counted at every size from 1 down to 1e-6 (8,410 at
  1, 15 at 1e-4, 1 at 1e-6) and at none of the two sizes below. Central differences over the adjoint's
  derivative (562.78) are 0.75 to 0.85 from 1 to 1e-2, swing between -11.9 and 1.04 from 3e-3 to 1e-6 as
  the switches thin out, and are 1.000008 at 3e-7 and 0.99999 at 1e-7, where nothing switches. It is the
  forward's switches crossed by the smooth salinity direction, not a wrong term; the same direction passes
  over one step.

These are the fails among the earlier receipts' own directions. Other white-noise ocean
directions (salinity, the ocean group, the whole state) and other responses cross the same
switches over 6 steps on the real grid, so this list is a sample of the directions that fail
there, not the complete set.

## What a gradient here is good for

The gradient is the derivative of this float64 model along the branches it took: the
tangent-linear and the adjoint agree with each other to round-off over every window tested.
Whether it describes the model's response to a perturbation is a separate question. It does
within a range a Taylor test can see, and that range is small: over 6 steps (3 hours at 5
degrees) the ocean temperature directions hold only for perturbations of about 1e-6 to
1e-4 K. Over longer windows the linearised model grows far faster than the model itself, and
the gradient stops describing the model at any size finite differences can resolve. Nothing
here was smoothed to widen that range.

**A measured case** (5 degrees, after the 30-day spin-up; response: the mean SST of the box
35-60 N, 300-350 E; direction: 1 K added to every level of the ocean column at 70.6 N,
292.5 E, which holds 37 % ice and is at -1.77 C at the top):

| Window | Adjoint and tangent-linear (K per K) | Finite differences (K per K) | Largest tangent of ocean T | Tangent of the boundary-layer depth |
|---|---|---|---|---|
| 1 step | 8.79e-13 | 8.7e-13 to 8.8e-13 (below rounding under 1e-4 K) | 1.0 K | 7.3 m |
| 6 steps | 1.827e-7 | 1.825e-7 to 1.862e-7 | 228 K | 9.2e3 m |
| 12 steps | 3.556e-6 | 3.48e-6 to 3.65e-6 | 264 K | 3.4e5 m |
| 24 steps | 1.098e-5 | 1.31e-5 to 1.60e-5 | 4.7e4 K | 2.3e8 m |
| 48 steps | -0.1285 (not repeatable: see below) | +6.1e-6 to +1.5e-5 | 2.6e9 K | 1.1e12 m |

Scope: the idealized 5-degree grid, float64, default numerics, one 16 GB sm_120 card;
gpuwm-ocean 0.1.0 installed from its wheel (the forward kernels are those of every commit);
the finite differences are one-sided, at sizes from 1e-2 to 1e-6 K, in a process that never
imports `gpuwm`. The tangent-linear, the atomic adjoint and the fixed-order adjoint give the same value in every window.

**The 48-step value is decided by rounding.** With a tangent of 2.6e9 K behind it, the
column's value changes with the card and with the build of gpuwm's derivative header: the same
command has given -0.1285 (the run above), -0.0073 (a 96 GB sm_120 card with the
gpuwm 3.0.7 release candidate) and -0.83 (a 24 GB sm_89 card, the same candidate), each time
against finite differences of about +7e-6. The shorter windows repeat: 1.83e-7 over 6 steps
on all three.

The growth stays in the perturbed column. There the friction velocity under the ice is only
0.002 m/s, the surface buoyancy flux is small (under 5e-7 m2/s3 in size), and a 3.3 K temperature inversion
(-1.77 C over +1.50 C) sits below the top level. Split by the inputs of the KPP kernel, the
tangent of the boundary-layer depth comes mostly through the surface freshwater and salt
fluxes, that is through the buoyancy flux; with so little friction KPP's velocity scales
and its nonlocal term (`tanh(bfl / 1e-8)`) depend on that flux steeply. The depth's tangent grows by about a factor of 2 a step (7.3 m per
K after one step, 2.3e8 after 24). The likely loop, which this split does not prove step by
step: the depth sets the mixing of the inversion, the mixing sets the frazil heat, and the
frazil ice sets the next step's salt and freshwater fluxes. It is in the forward model's
physics; 0.1.0 does not change it.

**So the sensitivity door checks every map.** After the adjoint it runs the forward model
again with central differences at four sizes (1e-2 to 1e-5 of the field's scale), at the
three largest values of the map, at the largest values outside the response box that can be
seen on the map (1 % of its largest value or more), and along the whole gradient of the mapped field. A checked
value holds when the difference is within 5 % of the adjoint's value at two consecutive
sizes whose change in the response is above 1e-13 of the response. The report
(`sensitivity.json`, `check`) says "confirmed", "refuted", or "not judged" (every change
under that floor). A refuted map is not drawn and the command exits 3; the gradient is still
written to `gradient.npz` for study. A run longer than 6 steps is told so before it starts.
The check follows the release gate's rules (G3 above). At every size the KPP level changes and frazil
switches of both end states are counted against the base run, and a size that crossed a counted switch is
not judged; a value holds on two consecutive clean sizes within the band: **2 % for an exact map** (the
gate's own first-order band, `gpuwm.ad.gates.FIRST_ORDER_BAND`), **5 % for a map with the mixing or frazil
held**, which stays labelled approximate (it misses the forecast by about 3.5 % by design). When the four sizes do not hold a
value, the check goes on at 1e-6, 1e-7, 1e-8 and 1e-9, each size joining in order while the change it
makes in J (by the adjoint or by the finite difference) stays above 100 times the floor (`gates.resolves`,
the criterion of `gates.below_floor`); the four sizes' verdict is kept beside it (`ladder_extension`). This
is not G3's Taylor rule: the Taylor ladder admits sizes by their remainder, because it measures curvature,
and a right gradient's remainder is only the second-order term, which would refuse every small size. A value
whose every size crossed a switch, or that no smaller size can resolve, is "not judgeable": no map is drawn
and the command exits 3. **The door states, in plain words, the perturbation
size below which the linear map holds** (`linear_map_holds` and `check.linear_below` in sensitivity.json,
the map's title, and the last line the command prints, with the range of sizes judged, e.g. "linear within
2 % for perturbations up to 1e-06 K (judged at perturbations of 1e-09 to 1e-03 K)"): the largest checked
size at and below which every
size is clean and within the band, for every checked value, in the field's unit; the band is stated with it. Above that size the forecast
itself switches, and the map does not describe its change. On the real 1 degree case, since the 1 m KPP
gradient, the 3-step map crosses KPP switches at 1e-2 to 1e-4 of 0.1 K along its gradient (misses of
9.5 %, 2.8 % and 21 % on the program 8 grid), while the adjoint and the finite differences agree to 2e-6
at 1e-5 (4.2e-8 and 2.7e-8 at 1e-6 and 1e-7): on the program 9 case the exact door now confirms it, linear
up to 1e-6 K. One kernel's adjoint scaled by 1.05 moves this gradient by 4.8 %: the exact door refutes it at
its clean sizes, and the per-kernel dot test (G2, 1e-12) fails it too (`tests/test_sensitivity_ladder.py`).
The check covers the map's largest values, its visible values outside the box and the gradient
as a whole; smaller values are not checked one by one (`--check-cells` checks more of them).
On the example above the check refutes the 48-step map at that column whenever its value can
be seen on the map, and confirms the maps of 6, 12 and 24 steps, whose largest values lie
elsewhere. docs/adjoint-guide.md has the table of windows.

## Held mixing: the approximate linearization (`--mixing held`, off by default)

`sensitivity` and `adjoint-test` take `--mixing exact|held` and `--frazil exact|held`
(`mixing=`, `frazil=` on `model.tangent`, `model.adjoint`, `model.adjoint_checkpointed` and the
coupler's `tangent`, `adjoint` and `adjoint_checkpointed`). The default is `exact`, and with it
every result above is unchanged byte for byte.

- `--mixing held`: the outputs of the KPP kernel (the viscosity and diffusivity profiles, the
  boundary-layer depth and the nonlocal transport terms) are held at their values along the
  recorded run. In the tangent-linear no perturbation passes through them; in the adjoint they
  take no gradient. Every other kernel keeps its exact derivative, and the forecast is not
  touched.
- `--frazil held`: the frazil heat that the vertical tracer step hands to the ice next step is
  held the same way.
- The adjoint is the exact transpose of the held tangent-linear: the dot test, the repeat, the
  zero seed and the checkpointed adjoint are judged as they are for the exact linearization.
  G3 (finite differences of the forecast) then measures how close the held derivative is to
  the forecast's response, and does not fail the test.
- It is **approximate**: it is the derivative of the model with its mixing frozen, not of the
  model. Receipts say `"linearization": {"mixing": "held", ..., "approximate": true}` and maps
  are titled "[approximate: mixing=held ...]".

Why it exists: the growth measured above is the exact derivative of the KPP kernel's switches
and steep regularisers (the boundary-layer depth's Richardson crossing, the convective and
shear terms, the buoyancy-flux velocity scales) feeding back through the frazil heat and the
ice's brine. Holding the mixing cuts that loop; linearised ocean models used for gradients
over long windows commonly hold their vertical mixing coefficients the same way.

**Exact against held, against the forecast** (`python tools/held_fd.py --grid idealized-5deg --spinup 1440 --steps 6,12,24,48 --out fd5.json`; the README's response,
the mean SST of the box 35-60 N, 300-350 E; directions in the starting ocean temperature at a
scale of 0.1 K; central differences of the unchanged forecast at 1e-2 to 1e-5 of that scale;
"agrees" is the sensitivity door's rule: within 5 % at two consecutive sizes above the float64
floor). Each cell gives the windows, in steps, at which that linearization agrees.

| Direction (5 degrees, after the 1,440-step spin-up) | exact agrees at | held agrees at | values at 48 steps (per 0.1 K): FD / exact / held |
|---|---|---|---|
| the README's column, 70.6 N 292.5 E (cell [33, 58]) | 6, 12 | 6, 12, 24, 48 | 6.7e-7 to 1.07e-6 / -1.285e-2 / 7.10e-7 |
| smooth, the whole ocean | 6, 12, 24 | 6, 12, 24, 48 | 8.409e-3 / 1.213e-2 / 8.468e-3 |
| the maps' two largest cells other than that column (at 48 steps the exact map's largest is the column) | 6, 12, 24, 48 | 6, 12, 24, 48 | 2.541e-3 / 2.541e-3 / 2.539e-3 |
| along the exact gradient | 6, 12, 24 | 12 | 2.18e-2 / 3.27e-2 / 1.74e-2 |
| along the held gradient | 6, 12, 24, 48 | 6, 12, 24, 48 | 7.790e-2 / 7.790e-2 / 7.802e-2 |

| Direction (real 1 degree, 2026-11-08, after 96 steps) | exact agrees at | held agrees at | values at 48 steps (per 0.1 K): FD / exact / held |
|---|---|---|---|
| the README's column, nearest wet cell 70.5 N 292.5 E | none: no response at 6 and 12; at 24 only the largest size is above the float64 floor (exact within 0.1 % there, held 5 %); at 48 the forecast's differences do not settle | none, the same | FD -4.5e-9, -1.8e-9, -1.5e-8, +2.5e-9 at the four sizes / -5.5e-9 / -4.8e-9 |
| smooth, the whole ocean | 6, 12, 24, 48 | 6, 12, 24, 48 | 9.59e-3 to 9.69e-3 / 9.67e-3 / 9.58e-3 |
| the exact map's two largest cells | 6, 12, 24, 48 | 6, 12, 24 (at 48 it is 4 times low) | 2.796e-4 / 2.796e-4 / 7.04e-5 |
| the held map's two largest cells | 6, 12, 24, 48 | 6, 12, 24, 48 | 1.726e-4 / 1.726e-4 / 1.716e-4 |
| along the exact gradient | 6 | none | FD does not settle (-2.4e-3 to 2.7e-2) |
| along the held gradient | 6, 12, 24 | 6, 12 | FD does not settle (2.8e-2 to 3.5e-2) / 3.28e-2 / 3.30e-2 |

On the 5-degree case held is what makes the long windows usable: the README's column and the
whole-ocean direction agree at 48 steps only with held, and the door confirms the held 48-step
map where it refutes the exact one. On the real 1-degree case held is not better than exact for
this response: both agree with the whole-ocean direction and with the held map's largest values
over 48 steps, the exact map's largest values (cells at 52.5 N 349.5 E, where the held
value is 4 times low, so the mixing carries most of that sensitivity) agree only with exact at
48 steps, and along either gradient the forecast's own central differences do not
settle at 48 steps, so the door refutes both 48-step maps there (`sensitivity --case ...
--steps 48 --slots 6`, with and without `--mixing held`: for each, the map's three largest
values hold and the direction along the whole gradient fails).
Held is an opt-in to try where the exact tangent grows (an ice-edge column, a long window); it
is checked by the same door, and the door decides.

Scope: float64, default numerics, one 16 GB sm_120 card shared with other work; atomic
scatter for these adjoints; the 24 and 48-step real-grid adjoints through
`adjoint_checkpointed` with 6 slots (`tools/held_fd.py --slots 6`).

## Coupled steps through the coupler (docs/coupling.md, "Derivatives")

`gpuwm_ocean.ad.coupled_checks.coupled_check`, the function `tests/test_coupling.py` runs,
measured on the real oceans with imports made up on the atmosphere's cells (open-water fluxes
on every other step; step 1's imports passed reshaped to the atmosphere's grid shape where it
has one, and `p_atm` as a NumPy array). Directions over the starting ocean and ice and every
step's imports and open-water fluxes; weights over the end state and every step's exports.

| Ocean, atmosphere | steps | forward recorded vs not | dot, squared form, 1 step: exact / held | dot over the window (recorded): exact / held | Taylor ratio at 1e-7, 1e-8, 1e-9 | repeat (deterministic), zero in | checkpointed vs stored | by the caller's array |
|---|---|---|---|---|---|---|---|---|
| real 1 deg, 0.9375 x 1.25 deg (55,296 cells; imports passed as 192 x 288) | 3 | 0 B | 1.20e-14 / 1.79e-16 | 5.70e-11 / 1.37e-16 | 1.0000186, 1.0000035, 0.9999928 | 0 B, 0 words | 0 B over 57 arrays at 2 slots (exact), 2 forward steps, optimal | 8 of 8; the 192 x 288 shape and NumPy kept |
| real 1 deg, icosahedral level 6 (40,962 cells) | 3 | 0 B | 3.13e-14 / 0 | 1.95e-10 / 0 | 1.0000214, 0.9999952, 0.9999807 | 0 B, 0 words | 0 B over 57 arrays at 2 slots (exact), 2 forward steps, optimal | 8 of 8; NumPy kept |
| real 0.25 deg (720 x 1440 x 30), 0.9375 x 1.25 deg | 1 | 0 B | 1.58e-16 / not run | | 9.7396402, 0.9999839, 1.0000686 | not run, 0 words | (1 step) | 8 of 8; the 192 x 288 shape and NumPy kept |
| real 0.25 deg, icosahedral level 6 | 1 | 0 B | 4.75e-16 / not run | | 12.4848731, 1.0001188, 0.9999324 | not run, 0 words | (1 step) | 8 of 8; NumPy kept |
| idealized 5 deg, 3 x 3.75 deg and icosahedral level 3 (tests) | 3 | 0 B | under 1e-12, both sides non-zero | under 1e-12 | within 1e-4 of 1 | 0 B, 0 words | 0 B at 2 and 3 slots, exact and held, optimal forward steps | 8 of 8 |


- The squared form (every left-side term positive) is the gated one, judged over one step, as for
  the stand-alone model; the random-weight form and the longer window are recorded in the receipts.
  Over 3 steps the exact linearization on the real grid loses float64 conditioning (5.7e-11 and
  1.95e-10, as the stand-alone 6-step window's 1.7e-10 above); the held one does not (1.4e-16 and 0).
- At 0.25 degrees the repeated deterministic adjoint was not run: one deterministic adjoint of one
  step there takes longer than the run allowed. Held was not run at 0.25 degrees.
- The 0.25-degree check holds 42 GB of card memory at its peak (one step, both forms of the dot test).
- The Taylor ratio on the real grids converges only at the smallest sizes (1e-7 and below of the
  direction at 1 degree, 1e-8 and below at 0.25 degree): KPP switches at every larger size, as
  for the stand-alone model above.
- Scope: float64, default numerics; one 96 GB sm_120 card shared with other
  work, Python 3.14, CuPy 14.2.0, gpuwm 3.0.7 test build; 96 spin-up steps at 1 degree, 4 at
  0.25 degree; the dot tests with the atomic scatter, the repeat and the checkpoint comparison
  with the deterministic one; the idealized row is the test suite's assertions.
- float32 does not exist in this package (refused by name), so there is no single-precision
  dot test; "1 step" and the window are the two lengths every dot test is run over.
