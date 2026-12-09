# Tenstorrent Physics Lab

The user now prioritizes a **MuJoCo-based NPU accelerated simulator**. An Isaac
compatibility compiler is later work; a general Isaac-source compiler does not
exist here. The deliverable is the accelerated MuJoCo physics simulator. Keep
the complete original two-robot task as an application validation case; engine
correctness and CPU-relative latency/throughput are the acceleration criteria. The cloned `mujoco/` checkout is3.16.1 at revision
`8d3416eb2245eceb390e436e87492fb7aaf98101`; existing native graphs/runtime are
pinned to3.3.2. Do not mix the new source with those compiled ABIs silently.

The user paused work after the CAD accuracy correction on2026-10-17, then
explicitly resumed it on2026-10-18. That resume revokes the earlier stopping
condition. Current work measures and improves full-scene NPU physics while
retaining the independent original MuJoCo C accuracy gate. The larger
simulator/task objective is still incomplete.

The split-Newton candidate (`newton-split-connected-v1`) now passes all362
native steps and its independent original-C replay. Maximum position error is
1.03466904595e-5 and velocity error is4.68129220695e-4, within the unchanged
1e-4/1e-3bounds. Its54x54direction solve uses software FP64 on a device RISC
core; linearization and search remain generated NPU graphs. The component
passes33inputs and160trace replays per graph. Matched CPU/NPU timing and independent audit complete12trials
under `newton-split-timing-v1`: CAD252.70ms versus original NPU1864.03ms
(7.38x), while original CPU is82.45microseconds. CPU acceleration is not achieved. The web
exposes component, connected accuracy and timing separately. A subsequent
single-kernel broadphase candidate passes430complete chip inputs and an
independent audit of all2402pair and185group flags. Three nonfinite-input
cases and recovery using the same trace also pass. Its `broadphase-fused-connected-v1` path also passes362native steps and the
independent original-C audit with the same maximum errors as split Newton.
All362steps replay the fused broadphase with exact original pair/group flags.
Six CPU/candidate latency trials and their independent audit now pass under
`broadphase-fused-timing-v1`: ground155.71ms and CAD226.52ms per NPU step,
versus CPU72.15 and82.68microseconds respectively. No CPU acceleration is
established. Separate synchronized profiling passes both8-step windows:
ground Newton costs59.92ms/step; selected CAD constraint assembly60.29ms,
Newton search33.41ms, direction29.18ms and linearization16.91ms. These include
extra synchronization and are diagnostic, not the CPU/NPU latency metric. These compare the candidate directly to
CPU, rather than repeating the historical full-Newton NPU baseline.

The ground split-Newton candidate preserves all246rows/70contacts and passes
8component cases and32device direction solves, but fails the connected third
CAD continuation at index63: velocity0.00120649896 exceeds0.001. It passes
26saved states,64initial steps and191CAD steps; no switching or timing credit.
The first baseline difference occurs at index6in the ground path. Local C replay
from the failed candidate's preceding private state has velocity error4.68486e-5,
so accumulated trajectory divergence remains unresolved. The verified runtime
is still the preceding fused-broadphase path. A separate selected-contact-input
constraint candidate matches the original full equations exactly on33CPU cases;
its device gather and graph execution remain under development.

Precision components now retain the original complete model: device FP64 state
integration passes88inputs and64persistent updates with independent C error0;
original C forward kinematics passes145inputs covering54bodies/39joints/
118geometries/2sites, with independent maximum error8.88e-16. The v5 full
candidate still fails its third64-step CAD path at index63: velocity
error0.0015944425 exceeds the unchanged0.001bound (position7.0621e-6 passes).
It passes25saved states,64initial steps and191CAD steps; later steps remain
unexecuted. Four sequential reset/observation cases also exposed and now verify
a private-state reset ordering correction, independently audited against C.

The isolated v6 candidate replaces only the implicit-fast linear solve with
device FP64 Cholesky, including all36actuators' original velocity bias and
all54generalized damping entries. Its92actual chip inputs match unmodified C
with zero raw error. Forces, contact Newton iterations and acceptance bounds
remain unchanged. v6 retains the25prior regressions and adds the observed v5
failure input, then checks64initial steps, four64-step CAD continuations and
16storage switches (362total). Full trajectory credit requires its own native
result and independent audit; the component result grants no such credit.
These FP64 kernels execute on device RISC cores, and establish neither Tensix
FP64 hardware support nor CPU-relative acceleration.

Actual v6 completes all362native steps and its independent unmodified MuJoCo C
audit. Maximum position error is1.6116257844e-5 and maximum velocity error is
0.0007704678962, below the unchanged1e-4/1e-3bounds. All2402broadphase pairs,
185group flags,12495contact observers and37521force rows remain checked, along
with private FP64 state continuity, original C kinematics and implicit
acceleration continuity. The previous v5 failure at the third continuation's
index63 is preserved; that same point now passes. The device worker has exited
and the shared chip0lock is free. This resolves the current connected-accuracy
failure, not the broader policy/task-success or acceleration objective. Per the
user's earlier instruction, the goal was paused; the user has since resumed it.

The source-current v6 benchmark (`cad-timing-v1`) now completes12matched native
trials and independent C replay, using two original32-step windows after4warmup
steps. Ground median is71.83microseconds on CPU versus180.37milliseconds on the
adaptive NPU path (955.87milliseconds with all37521Newton rows). The CADg26
window is82.29microseconds on CPU versus1863.33milliseconds on NPU. This is no
CPU acceleration. Each trial's durations, declared storage and final full
observers remain source-closed; only measured scopes receive timing credit.

The new `active-rows-v1` candidate keeps every36limit row and omits a contact
triple from Newton storage only when its entire Jacobian and target are exactly
zero. Inactive impedance is nonzero and cannot select the contact by itself.
The original37521force addresses and12495contact slots remain;64contact capacity
gives228calculation rows. Overflow or nonfinite input requests the original full
NPU solve. CPU33cases, actual device37packing/force-address/boundary cases and
independent audit pass. This includes65contact overflow and the smallest FP32
nonzero value. The packed Newton passes33actual inputs and independent original
full-row comparison, with allocation tracking enabled and persistent public
packing buffers. Two earlier failed native attempts are preserved separately.

`active-rows-connected-v1` then passes the full362original-scene steps and
independent C/row audit, including267actual packed steps and forced original
full-solver switches. Maximum position/velocity errors2.2573e-5/0.000813343 are
below the unchanged1e-4/1e-3bounds. Every packed step stores its actual full and
packed J/D/target/materials/map/force; the audit checks omitted rows exactlyzero
and every original force address. Its paired `active-rows-timing-v1` compares
original/packed Newton in the same physical world, retaining identical outer
ground/full dispatch. All12native timing trials and independent C audit now
pass. CAD median is1864.124ms with original Newton versus407.389ms packed,
4.57579times faster within NPU; CPU is82.521microseconds, so CPU acceleration
remains absent. Ground is the same246-row path in both modes;181.355ms versus
177.417ms represents the observed trial spread, not a claimed packing gain.

An additional two-window profile retains original numerical/observer bounds.
Its extra per-program synchronization makes it diagnostic, not the primary
latency comparison or utilization. The CAD8-step window attributes152.06ms/step
to packed Newton,107.93ms to still-full constraint generation,33.34ms to
broadphase and33.17ms to exact row packing. These measured remaining costs
identify further work; batching, CPU-relative acceleration, original-policy
lift/move success and learning remain unverified or incomplete.

`mujoco_performance` now measures the same full adapted54-DoF/118-geom model,
initial conditions, held controls, timestep, solver objective and integrator on
CPU and NPU. Policy, observations, rendering, I/O, reset, warmup and startup are
excluded; final NPU synchronization is included. FP64 CPU/FP32 NPU precision and
the NPU Newton backtracking/initialization differences are explicit. Each of
three16-step trials starts fresh with four warmup steps; outputs are sealed and
checked against the CPU state at the original1e-4 position/1e-3 velocity bounds.
All185 broadphase groups remain and missing active compiled groups fail rather
than being dropped. These short held-control tests are not task-success or
multi-environment throughput evidence.

Actual first measurement (`mujoco-performance/fullscene-mujoco-01`): CPU54.32µs
per step; existing program traces398.24ms; fused smooth-position/velocity phase
traces396.95ms. All three outputs per method agree with CPU and are bit-for-bit
identical between the two NPU submission methods. **No CPU speedup is achieved.**
Grouping eight smooth stage submissions into two is insufficient; it leaves the
mathematical graphs and full constraint storage unchanged. Actual four-step
instrumented profiling attributes208.70ms/step (51.9% of its loop) to the Newton
contact solve,51.55ms to broadphase and32.03ms to constraint preparation. The
instrumented state also agrees with CPU; extra synchronizations make these
diagnostic timings separate from the primary speed comparison and utilization.
FastAPI exposes the actual measurements/handles and reserves chip0 for them.

An isolated adaptive contact-storage candidate now retains all15 plane/box
pairs in`g0` (60 contact slots) and all36 joint-limit rows, giving216 rows instead
of the existing9,690. All54 generalized velocities,118 geoms and185 broadphase
groups remain. It selects that storage only when the actual full native
broadphase has no active group outside`g0`; otherwise it selects the existing
full compiled constraint set on NPU. Previously unsupported active collision
groups still raise an error; no contact or shape is silently omitted.

The CPU reference matches selected full-model constraint rows and proves
omitted Jacobian/target rows exactly zero. Three Newton fixtures, real contact
row preparation and sentinel force expansion pass on physical chip0. These
proofs are isolated in`mujoco-adaptive/g0-v1/`; old graphs remain unchanged.
`mujoco_adaptive_bench` prepares a matching full-scene timing, a separate32-step
own-state trajectory that reaches actual foot/ground contacts, and an8-step
forced switching test. Numeric specialization proof alone grants no speedup or
continuous transition credit; those must pass in the actual benchmark.

Actual`fullscene-adaptive-01` now passes all three matched timing trials and both
transition checks. Median16-step time is3.49923s (218.702ms/step),1.8209times
faster than the preceding NPU implementation; its timed outputs have the same
SHA as all original NPU trials. CPU is54.51µs/step, so CPU acceleration remains
unachieved. The independent32-step natural trajectory selects small storage for
23steps, then returns to the full compiled NPU solver for9steps when foot/ground
group`g5` activates. Maximum position/velocity errors are5.44e-7/5.76e-5.
An additional8-step forced alternating check passes with both storage paths.
No contact filtering, tolerance, model, control or physical fallback changed.
These results establish a useful NPU optimization, not task success, a complete
MuJoCo feature port or batched-NPU throughput. Further kernel/submission and
batching work is needed to approach CPU performance.

The new adaptive diagnostic profile independently checks32 own-state steps after
four warmups, including19 small-storage and13 full-storage steps. Both paths and
all states pass the original CPU comparison. With extra program synchronization,
small-path Newton costs59.20ms/step and broadphase47.77ms; the foot-contact full
path costs288.29ms for Newton and47.60ms for broadphase. These are diagnostic
costs from different contact states, not an uninstrumented speed comparison.

An isolated packed broadphase-gather candidate in`mujoco-broadphase/dense-v1/`
preserves every2,402 pair,185 groups, bounds and original margin. All68 poses
(original full-scene steps, seeded full-model configurations and saved geometry)
agree exactly with the independent double-precision oracle on CPU and physical0.
Its logical one-hot matrix products still use the pinned exact FP32
product/pairwise-sum lowering; this is not a switch to lower-precision tensor
matmul. Post-first-call isolated native median is11.12ms. Full-step measurements
and every-pair checks during own-state contact transitions are separate gates;
isolated timing does not establish integrated acceleration.

Actual`fullscene-adaptive-dense-01` passes three matched16-step timing trials,
the natural32-step trajectory and8 forced storage switches. Every original
pair/group bit is also checked against independent AABBs on the actual native
geometry in all40 validation steps; raw geometry/flags are retained. Median
physics latency is211.117ms, versus218.702ms for the preceding adaptive path
(1.0359times, about3.6% improvement in these measurements). The original398.235ms
NPU baseline is1.8863times slower. CPU is54.29microseconds: CPU-relative speedup
is still absent. All timed native state files remain bit-for-bit identical to
the earlier NPU implementations. Isolated broadphase timing therefore did not
translate into an equivalent full-step reduction. Matched interleaved comparisons
and new integrated profiling should resolve the remaining dispatch/assembly cost;
contact-rich storage and batched full-scene physics remain further priorities.

The isolated`mujoco_ground_variant` adds all10 plane/sphere candidate slots to
the60 plane/box slots, preserving36 joint-limit rows:70 contacts/246 rows.
CPU and physical0 proofs cover six Newton fixtures, including three real32-step
states with eight loaded feet; both ground-contact constraint fixtures and full
force expansion pass. A new explicit C-contact-to-static-slot fixture mapping
checks material identity; the old initial-payload-only helper is unchanged.
Every old model, collision filter, graph and tolerance remains unchanged.

`MujocoGroundWorld` selects216 rows for`g0`,246 for groups contained in`g0,g5`,
and the existing9,690-row NPU path for other supported groups. Missing active
compiled groups still fail. All three storage tiers are prepared before trace
capture; the verified broadphase remains eager with allocation tracking enabled.
`mujoco_ground_bench` measures baseline/optimized/optimized/baseline/baseline/
optimized in one physical world, with independent resets, the same held controls,
four warmups and32 timed steps per trial. This includes actual foot contacts in
both paths. It additionally requires32 natural steps and32 forced three-way
switches, including loaded feet on the full fallback, with every pair/group bit
checked on actual native geometry outside timing. These checks do not establish
original-policy task success or multi-environment throughput.

Actual`fullscene-ground-interleaved-01` completes all six interleaved trials and
both32-step trajectory checks. Same-world median baseline315.979ms/step versus
optimized222.109ms/step gives1.4226times throughput, about29.7% less time. Baseline
trial loops are9.208/10.161/10.111s and optimized7.107/7.108/7.100s; report this
observed spread rather than a guaranteed speedup. Each timed trial uses19 small
and13 loaded-foot steps; baseline selects full storage for those13, optimized
selects246 rows. All six final native NPZ files have identical SHA, and each
uses74 Newton iterations across32 steps. Independent CPU is71.15microseconds
per step for this same longer contact-rich trajectory, so CPU acceleration remains
absent. The earlier211ms timing used a different initial16-step interval.

Natural validation uses23 small/9 ground steps; forced validation exercises
8 small/14 ground/10 full, including actual loaded feet on full storage. Every
pair/group bit matches on all64 native-geometry checks. Max position/velocity
errors are5.44e-7/5.76e-5 at unchanged tolerances. Total280 native physics steps,
selection counts169small/62ground/49full. FastAPI displays this matched comparison
separately from initial-scene timing and original policy/task execution.

The new`MujocoTaskEnv` connects that world to the original task's observation,
reward, contact-sensor reduction and control methods. The published upper/lower
policies remain on NPU. It records every physical input/output, native geometry
and pair flags, plus every policy input/output. New checkpoints carry explicit
backend/source identity and cannot resume through the old checkpoint loader.
FastAPI offers the nominal original-policy preset; the current adapter supports
one scene and a fresh episode. Rendering and observation transforms remain CPU.

Actual750-control attempt`mujoco-policy-ground-01` runs under a supervisor that
audits the committed trajectory after the worker stops, including partial failures.
Independent CPU prefix checks pass the first100controls/400physics steps: native
policies within4.77e-7, motor controls exact, dynamics within the original1e-4
position/1e-3 velocity bounds and all2402pair/185group flags exact. The150-control
prefix reveals48 physical steps outside those bounds (first at physical462,
box-box contact), while policy/control/broadphase checks still pass. Thus full
MuJoCo trajectory fidelity and task success are not established. The native
episode remains intact for diagnosis; no CPU output drives it. A separate CPU
observer stops auditing on the failing prefix without changing the NPU worker.
Read-only contact/solver ablations use actual recorded motor inputs and native
geometry, plus pinned MuJoCo3.3.2 C source from the cloned repository, to diagnose
that difference. Old runtime/graphs and the live source contract remain unchanged.

That uncorrected evaluation was deliberately stopped at a complete control
boundary,422/750 controls (1,688 physical steps), to validate the corrected
detector on the only authorized device. The requested750 and transition reason
are retained; this is a cancelled partial episode. Final independent geometry
audit passes, but918 same-input physical steps fail the original bounds. Both
policies, motor control and all broadphase flags pass. Pinch is recorded; lift
and move remain false. No source, model or tolerance was changed during it.

`kernels/mujoco_cbox_port.hpp` preserves the COMPLETE pinned C3.3.2 face and edge
algorithm; support/API code also reproduces driver outside filtering, retention
of the last exact duplicate and full contact frames. CPU FP64 port is bit-exact
on2,073 cases (15 actual native geometry frames ×103 original box pairs plus
boundary/random cases). FP32 conversion fails5cases, so it is not used. Cases
with9contacts prove the existing four-slot scene representation is insufficient.
The port retains the source's50-contact buffer, without dropping points.

A workspace version moves27 temporary arrays out of the RISC stack, preserves
all2,073 CPU outputs exactly even with reused poisoned scratch, and cross-links
for Blackhole. Per-core workspace is8,992bytes; primary stack frames fall from
6,032+3,376 to176+288bytes. Actual physical0 validation then runs the complete
detector on120 device scalar RISC cores, using software FP64 arithmetic. ALL
2,073 cases match C exactly, including9-contact cases; no host physics callback.
This does not claim FP64 tensor-core support. Results/source/raw output proof:
`outputs/tt_isaac/cbox-port-v1/{reference,device-contract,native}.json`.

The standalone detector proof is collision-only. New isolated scene wiring
reads native FP32 geometry directly and preserves all50 box points per pair:
12,495 full contact slots /37,521 constraint rows, including all36 joint-limit
rows. All22 inputs ×103 box pairs match independently evaluated C outputs after
the final FP32 conversion, including8/9-point witnesses and five direct native
kinematics inputs. The expanded19-group native constraint/Newton solver uses
7,956 slots /23,904 rows; three actual contact states and a nonzero sentinel
across every expanded force row pass. No old graph or episode is overwritten.

The complete C plane-box corner selection is also ported:36 inputs ×15 original
pairs match C exactly on CPU and physical0. The old MJX1mm support-skin selection
can omit penetrating corners; replacing box-box alone fixes actual steps462/463
but leaves a large step476 ground-contact error. Both collision replacements are
tested by the separate `mujoco_cplane_connected` original-scene verification.
The candidate uniformly stores model parameters in FP32, as the existing native
articulated physics already does, while collision equations run in device scalar
software FP64. This prevents mixing FP32 positions with FP64 extents from
inventing a negative gap at the exactly touching initial face. No margin,
pose, solver tolerance or authored model parameter is adjusted for a fixture.
All failed attempts and the boundary diagnosis remain under `history/`.

Evidence is under `source_nominal/decplm/mujoco-adaptive/` in `cbox-scene-v1`,
`cbox-solver-v1`, `cbox-solver-device-v1`, `cplane-v1` and
`cbox-cplane-connected-v1`. Web status distinguishes collision/solver/connected
physics proofs from a complete corrected-policy episode. The unchanged older
four-slot policy preset is disabled after its independently verified physics
failure; a new corrected task adapter and full original-policy audit are needed.

The final connected attempt passes all five saved contact states and47 own-state
steps against the unchanged C3.3.2 reference bounds (qpos1e-4 /qvel1e-3).
Maximum own-state errors are8.4881e-7 /5.7558e-5. Step48 explicitly stops on
unsupported mesh/mesh group g29 (36pairs,128-vertex adapted-cylinder meshes16/18).
This is a verified partial physical prefix, not a completed64-step run or policy
episode. Its old native graph failed validation and must be replaced; include
its144contact slots /432rows in a new full native solver rather than omitting
the group or treating a CPU distance check as runtime physics.

New isolated `g29-v1`, `g30-v1`, `g31-v1` references and `*-rowmajor-v1`
native proofs now cover all144 original mesh/sphere pairs across11 inputs each.
All native arrays match current CPU SAT/cleanup within unchanged3e-5 absolute
component bounds. A huge tiled repeat previously requested21,069,103,104bytes;
the existing row-major repeat adapter and normal Python tensor lifetimes avoid
the padding explosion without omitting vertices, pairs or equations. Historical
failed graphs and the OOM attempt remain preserved.

The combined native solver in `g293031-solver-device-v1` has8,316selected contact
slots/24,984rows and passes6cases, including three separately loaded mesh-group
constraint witnesses and nonzero force propagation through every row. The full
scene remains12,495slots/37,521rows. `mesh-connected-v1` passes five saved physical
states and52own-state steps, then FAILS the original numerical bounds at step53
(qpos3.96157e-4/qvel7.93623e-2). This is a numerical manifold-fidelity gap, not a
completed64-step proof. Every original broadphase flag still matches.

Independent diagnosis at the actual failure finds one C GJK/EPA contact per
overlapping mesh pair versus multiple SAT contacts. Complete coplanar polygons
restore missing cap vertices but still give a different manifold; this CPU-only
experiment is not installed in the physical runtime. An unmodified pinned
2,396-line C GJK/EPA host core reproduces all8actual failing-pair contacts EXACTLY
with original CPU support callbacks. `outputs/tt_isaac/nativeccd-port-v1/` records
that host-only proof and dependency audit. This failure and its SAT runtime remain
immutable; the original C native-CCD replacement is verified separately below.

The corrected original-policy adapter/rollout/checkpoint/auditors are prepared
under `mujoco_g29_task_*`, preserving original observations/rewards/policies and
all expanded force sensors. It now uses `MujocoNativeCCDWorld` and requires the
complete current original-C connected proof, rather than the failed SAT proof.

The complete pinned GJK/EPA core and original mesh hillclimb/exhaustive support
callbacks now run without a CPU physics callback. Portable CPU verification
covers4,112 cases: actual native geometry, all three groups' boundary fixtures,
and seeded random poses. The original vertices, graph traversal/tie ordering,
50-iteration limit and1e-6 tolerance are retained. The original scene disables
multiccd, so its convex driver uses one contact. A separate generated device port
specializes this exact mode and replaces recursive horizon traversal with an
explicit DFS call stack in L1. CPU revalidation of all4,112 cases passes.

The first physical dispatch failed before execution because its74,592-byte
program exceeded the70,656-byte configuration buffer; the failure remains in
`nativeccd-v1/native.json`. Size optimization with contraction disabled fits.
`nativeccd-os-v1` runs all4,112 cases on120 physical chip0 scalar RISC cores:
maximum original-C error6.66134e-16, no warnings,112,864-byte explicit workspace
per core,256KiB CB. Cross-build emitted stack frames sum to4,272bytes with no
remaining recursion. This is software FP64 on RISC, not tensor-core FP64.
The1.0515s fixture batch includes JIT and is not simulation speedup evidence.

`nativeccd-scene-v1` directly connects native geometry to all144 original
g29/g30/g31 pairs. Independent original-C auditing passes69inputs /3,312pair
cases, including five native-kinematics cases per group. Unused original solver
slots reset to inactive every call. Model parameters use the same uniform FP32
representation as the existing articulated physics; internal CCD remains FP64.

`nativeccd-connected-v1` passes all five saved problem states AND all64own-state
steps, including the previous step53 failure. Maximum own-state position/velocity
errors are5.08079e-6 /1.77852e-4 within the unchanged1e-4 /1e-3 bounds. All2,402
pair flags and185group flags match;12,495contact slots /37,521force rows remain.
These results grant connected-physics parity for this interval, not full task,
complete MuJoCo feature coverage or acceleration versus CPU.

A new original-policy evaluation `mujoco-policy-g29-215592abadef428e` was launched
through FastAPI with750requested controls, fresh state and the original policies.
Every physical input/output and policy input/output is recorded. A read-only CPU
observer audits committed prefixes; the supervisor audits the stopped trajectory.
The first20controls /80physics steps independently pass physical state, both
policies, original controller and all broadphase flags (zero failed checks).
That evaluation was stopped at228/750 controls after a committed-prefix audit
found a new box/mesh error. Its final independent audit covers912physical steps:
7physics failures (776,853,854,855,859,864,865), zero policy/controller/broadphase
failures, geometry evidence consistent, pinch true/lift false/move false. Its
750request, cancellation boundary and source/raw evidence remain preserved.
The unchanged backend is disabled for new web launches after this verified error.

At actual step776, old g15 SAT reports about14.6mm penetration with a witness
roughly19cm above the original-C witness; C reports micrometers of penetration.
`mujoco_nativeccd_box_build` adds the verbatim pinned box support callback and
corner IDs to the already verified native CCD core. New isolated
`nativeccd-box-v1` CPU and physical120-core tests pass all3,020cases /132g15/g21
pairs, maximum C error5.55112e-16. Complete raw mesh vertices/graphs remain.
`nativeccd-box-scene-v1` independently passes44inputs /2,904pair cases directly
from native geometry, including every saved failing state. The full world in
`nativeccd-box-connected-v1` passes14saved inputs (ALL7observed failures plus
earlier regressions/neighbors) and64own-state steps. Step776velocity error falls
from2.56911 to1.57338e-5, within the unchanged1e-3bound.

An expanded ground-storage bridge reuses proven70contact /246row equations only
when all actual broadphase groups belong to g0/g5. Other active groups retain
the full8,316contact /24,984row solver on NPU. All2,402pairs /185groups,54DoF,
36joint-limit rows and12,495contact /37,521force-observation addresses remain.
Offline eight-case selected/full constraints agree and omitted J/targets are
exactly zero. The first physical attempt passed all eight constraints/Newton
cases but failed force concatenation due to mixed layouts; it remains in
`nativeccd-ground-v1`. The tile-constant correction in
`nativeccd-ground-tiled-v1` passes eight native cases and every force sentinel.
`nativeccd-ground-connected-v1` then passes14same-input cases,64own-state steps
and16forced alternating full/ground steps with every original pair/group bit exact.

Matched physics-only timing in `nativeccd-ground-timing-v2` uses the same world,
resets, initial held controls,4warmups,32steps and ABBAAB interleaving, three trials
per path. All six final states agree with independent C at unchanged bounds.
Median NPU full726ms/step versus ground219ms/step gives3.31955times throughput.
CPU is72.18microseconds/step, so **CPU-relative acceleration remains unachieved**.
These are single-scene, short-interval physics measurements, not policy, rendering,
batching or task-success measurements. The first timing attempt in
`nativeccd-ground-timing-v1` completed six numeric trials but failed final metadata
collection because contact_slots was absent. A metadata-only subclass (inheriting
all verified physical/trace/reset methods unchanged) provides that view; its
contract restoration is tested, and the complete timing was rerun in v2.

The new `mujoco_box_task_*` backend uses that verified exact-C/ground world with
the original two policies, controller, observations, rewards and force sensors.
`mujoco-policy-box-8bc17d02b0524731` starts a fresh750-control episode through
FastAPI; it cannot resume the cancelled/changed backend. Per-step/policy recording,
read-only CPU prefix checks and terminal whole-trajectory auditing are retained.
Full pinch/lift/move/retention and complete original-policy fidelity remain pending.
FastAPI8010 shows the earlier failures, corrected physical proofs, measured speed
and new episode separately. A shorter concurrent manual prefix audit exposed a
race in the original observer's mutable latest alias. The separate read-only
`mujoco_box_prefix_observer` selects the longest source/raw-closed immutable audit,
reuses completed work, and retains longer failed prefixes rather than hiding them.
It does not modify the ongoing episode or its169sealed physical/policy inputs.
The failed observer report remains intact; the v2 observer is shown separately.
The new original-policy episode now completes all750controls /3,000physics
steps. Its whole-trajectory independent audit passes with zero physical, policy,
controller or broadphase failures at the unchanged bounds. Source closure and
every raw record are checked. Pinch occurs, but sustained lift/move/retention
and overall task success remain unachieved, consistent with the separate CPU
behavior reference. Regression checks:272passed; browser QA passes with no
JavaScript errors. Completion of this evaluation is not completion of the goal.

`cpu-task-reference-v1` is a separate complete750-control /3,000-step original
policy evaluation on pinned MuJoCo C3.3.2. It independently owns its FP64 state,
using the same adapted full model, seed, command protocol, FP32 policy/controller
interfaces and filtered body-pair force aggregation. It never drives or replaces
the live NPU simulation. Independent corner enumeration recomputes every saved
CPU task predicate. The CPU episode pinches at2.32s but never meets the sustained
lift/move conditions. Initial20controls agree with the actual NPU trajectory
within9.64e-7 qpos /7.53e-5 qvel and7.54e-5 observation error. This establishes a
CPU behavior reference for investigating policy/environment compatibility; it
does not prove a particular cause, NPU whole-episode equivalence, or task success.
Its wall time includes policy and observation work and is not a physics benchmark.

`nativeccd-noc-v1` prepares original CAD groups g26/g27/g137 (all59pairs) whose
complete contiguous raw geometry can reach1,595,264bytes per pair, exceeding the
existing L1 staging budget. The original support traversal now obtains raw
coordinates through an explicit loader. A4KiB direct-mapped cache and32-byte
padded external vertex pages preserve all1,184,344original model vertices,
including non-hull vertices, original indices and full hillclimb graphs. CPU-only
tests compare original C, the sealed contiguous port, direct abstracted loads,
and cached transport on1,633actual/boundary/random cases, maximum error6.67e-16,
zero warnings. A separate auditor reconstructs every packet from original C
model arrays and replays allcases through the saved packet ABI.

The actual NoC fixture and geometry kernels now compile for Blackhole RISC using
the installed Metal headers. Summed static frames are4,688/4,832bytes, under the
6,144-byte limit; the separate cache is4KiB and the existing256KiB CB remains.
These are object builds with representative DRAM accessor arguments. Physical
JIT/linking and execution remain unverified. Logical vertex rows contain8words;
the device accessor supplies the actual hardware page alignment and addressing.
The complete1,184,344vertex table is uploaded once per detector execution. No
hull-only subset, index remapping, geometry tolerance or contact limit is used.

`mujoco_nativeccd_noc_device native --wait` waited behind the original policy
episode on the same exclusive physical chip0 lock. It then passed all1,633cases
on120physical RISC cores with6.67e-16 maximum error and zero warnings. The
followthrough subsequently passed66inputs /1,298pair cases across g26/g27/g137,
including15direct native kinematics inputs, plus an independent C3.3.2 audit.
The native runner requires the completed physical packed detector proof before
opening hardware. A confirmed-live waiter never counts as a chip owner or passed
proof. Sources/headers/fixtures are rechecked before opening only chip0. Failures
preserve logs and stop the chain; there is no CPU physical fallback or
observation-timeout restart. The1.12s packed additional-detector run (below),
and other fixture timings, include JIT and are not simulation-speed evidence.
Continuous new full-scene dynamics, task success and speed remain pending.
No existing live source-closed physical kernel is changed. FastAPI shows the
CPU reference, RISC build, actual queue/device state and prepared geometry proof
separately from measured speed and the original-policy episode.

`cad-coverage-v1` additionally continues four actual CAD-contact NPU states on
independent MuJoCo C for64steps each, holding their original controls. It retains
the complete54DoF/118geom model and all2,402pairs/185groups. A separate auditor
reexecutes every CPU state exactly and reconstructs every pair/group AABB bit.
These capability probes activate15groups outside the current22-group full solver:
g1/g4/g6, g33/g35/g43/g48/g51/g52/g91/g113, g54/g55/g82 and g81. This establishes
required additional support for those continuations. The probes are not the
original closed-loop policy episode and do not indicate a failed native policy
step. No native continuation or full-scene capability credit is granted.

`cplanemesh-v1` begins that extension with all46original plane/mesh pairs across
all12plane/mesh shape groups. It ports original C `mjc_PlaneConvex`, its libccd
mesh support traversal and the original first/neighbor contact selection. That
libccd search has different initial/tie behavior from native GJK's callback;
the existing GJK support cannot be substituted. Every raw vertex/index/graph
remains, and all3original contacts fit the existing4slots. CPU direct/cache tests
pass3,640actual, continuation, boundary and random cases with zero error against
the original public `mjCOLLISIONFUNC[plane][mesh]` dispatch. A separate auditor
reconstructs packets and replays allcases, including0/1/2/3contacts in every
original shape group. The original private `mjc_PlaneConvex` symbol is hidden in
the installed library; the initial failed symbol lookup log is retained.

The full3-contact NoC geometry kernel compiles against real Metal headers with
5,520bytes of summed static stack frames. Its312-byte contact buffer ends before
the relocated statistics buffer. This is an offline RISC object proof only;
adding all required collision groups to native dispatch, connected continuations
and speed remain pending. A separate packed NoC fixture kernel (5,376bytes static
frames) now passes all3,640cases on physical chip0 with zero error, preserving
all3contacts. Its512-byte output accommodates all39contact doubles and10stats
without overlapping the CCD workspace/cache. Existing policy and NoC inputs
remain unchanged. FastAPI
shows the15-group capability gap, plane/mesh CPU/build results and original
episode separately, with no CPU-only preparation counted as NPU support.

`cad-additional-v1` covers all12remaining non-plane groups required by the CAD
continuation probes, all379original pairs. It retains complete raw geometry and
adds the verbatim original analytic sphere/sphere callback, including coincident
center normals and inclusive exact-touch behavior. GJK is not substituted for
that primitive. Direct/cached CPU and physical120-core NoC tests pass18,780cases
with7.78e-16 maximum error and no warnings. Independent packet reconstruction
and C collision-dispatch replay include135coincident and135exact-touch sphere
cases. Packed/geometry RISC object frames total4,960/5,104bytes. These packed
detector proofs do not validate the new geometry bridges or a coupled world.

`allrows-solver-v1` expands constraints/Newton to ALL185groups/12,495contact
slots/37,521rows, with all36joint-limit rows. Its first3actual-state CPU cases
passed; the next case failed the unchanged1e-5/1e-6 constraint check because XLA
constant folding changed F32 reference-acceleration arithmetic. The failed
reference and diagnostic arrays remain intact. Disabling only CPU stage
constant folding reproduces the unchanged default full-MJX reference in the
diagnostic. The separate`allrows-solver-v2` retains the same equations, precision
and acceptance bounds and passes33CPU cases:18real saved/continued states and
15explicit constraint witnesses for newly required groups. Static witnesses are
not trajectories or C dynamics equivalence evidence.

`allrows-solver-device-v1` reconstructs every CPU case before exporting the two
full constraints/Newton graphs, then passes all33cases on physical chip0. Real
state comparisons conservatively include both CPU/C and native/CPU qacc errors
under the original one-step velocity bound; Newton stays within50iterations.
Force addressing is identity, and a native clone verifies every37,521observer
row with unique sentinels. No group is omitted from this solver. The old
24,984-row and ground246-row worlds/proofs remain intact.

`cad-extended-scene-v1` now passes actual chip0 execution and an independent
C audit for all24additional groups:1,008inputs /17,850pair cases. Inputs include
actual saved native geometry, independent CPU continuations, direct device FK,
and a clearly identified static loaded-contact fixture per group. Every original
slot remains; plane/mesh retains all3contacts. The audit uses the actual device
FP32 poses, original C collision dispatch and unchanged geometry tolerances.

`MujocoCADWorld` is an isolated candidate combining46collision providers, a
shared complete raw-vertex device table and the full37,521-row solver. Its
`cad-connected-v2` proof checks22saved physical states,64initial own-state steps,
four64-step actual CAD continuations and16full/ground storage switches. CPU
references start from the same FP32 reset inputs and never correct native state.
The unchanged1e-4qpos /1e-3qvel bounds, all2,402broadphase pair bits/185group bits
and complete force/contact observers are checked. Component passes do not imply
this connected proof passes; FastAPI reports its actual progress/failure and
exposes the JSON evidence. The first CLI preflight lacked the isolated MJX
source import path, failed before any physical attempt and remains logged;
the physical runner uses that path explicitly.

The first physical candidate failed during provider installation, before its
first physics step: historical generic graph registrations overlapped the new
CAD groups. Its source, contract and failure remain in`cad-connected-v1`.
The isolated v2 installer retains all22previously proven providers, replaces
the three large-CAD providers, and installs all24new audited providers explicitly.
Every original broadphase pair/group bit and constraint row remains; any active
group without a verified provider still fails before contact assembly.

The v2 candidate passes22saved states,64initial own-state steps and44steps of
the first CAD continuation, then fails at index44:position error1.70e-3 and
velocity error0.340 exceed the unchanged1e-4/1e-3bounds. Its raw inputs/outputs
and failure remain intact. Independent C replay of the actual preceding native
state reproduces the one-step discrepancy. Expanded-slot diagnostics find that
the legacy g20 SAT provider applies force to two slots per contacting pair where
original C native CCD produces one. Newly added g91/g113frames match original C.

`cad-legacy-scene-v1` replaces the ten remaining historical SAT mesh providers
with the already proven original-C raw-vertex NoC kernel. All458original pairs,
raw vertices, hillclimb graphs and four reserved slots remain. Physical chip0
execution and independent C audit pass450inputs /20,610pair cases, including
the actual failing geometry and a static loaded witness for every group.
`cad-connected-v3` incorporates these providers and adds the observed failure
as a23rd saved-state regression while retaining every64-step continuation.
That failure regression now passes:velocity error4.46e-5,position error3.97e-7.
The complete four-trajectory proof and independent C trajectory replay remain
separate requirements; a corrected one-step case does not establish them.

The v3 full run subsequently fails at index55 of the first CAD continuation:
position error1.30e-5 remains below its bound, but velocity error1.64e-3 exceeds
1e-3. It preserves23saved-state passes,64initial steps and55CAD continuation
passes; later continuations/switches were not executed. Replaying that same
preceding native state through independent C gives one-step velocity error
3.60e-5, so same-input accuracy and long-trajectory drift must be distinguished.
The actual failed output and reproducible CPU diagnostic remain in the v3
profile. The connected proof remains failed and timing preparation rejects it.

`cad-precision-reference-v1` independently replays all four64-step CPU references
exactly, then repeats each with state rounding after C integration, with/without
warmstart rounding. These12paths are separate sensitivity probes. For seed0 the
rounded-state maximum velocity discrepancy is4.71e-4; seed2 crosses the original
bound at index63 with7.15e-3. This experiment does not reproduce all native FP32
arithmetic, prove an accuracy lower bound or isolate the native failure cause.
It neither changes acceptance bounds nor supplies corrections to native state.

`precision-integrator-v1` adds device FP64 state accumulation while preserving
the verified FP32 implicit acceleration calculation. The acceleration program
is a mechanical prefix of the original emitted implicit graph, returning its
acceleration before timestep multiplication and velocity/position rounding.
The original C3.3.2 quaternion and joint integration functions are extracted
from the pinned clone revision, with the original normalization order. All
39joint rows and57position/54velocity coordinates remain. Private FP64 state
is112doubles in device DRAM; public physics tensors remain FP32.

The real-header RISC build uses464bytes of static stack and an8KiB CB. Physical
chip0 execution passes88actual full-model inputs and64persistent accumulation
updates. An independent unmodified MuJoCo C replay of the actual native
accelerations gives zero FP64 state discrepancy, with bit-exact FP32 public
outputs. These are component checks, not a full dynamics or speed result.

`cad-connected-v4` combines that integrator with the exact-C46-group world and
all37,521constraint rows. It retains the four64-step CAD continuations,64initial
steps and16storage switches, and adds both prior failures to24saved-state
regressions. Every physical output includes the private device FP64 state.
The independent full-run auditor requires original bounds, complete observer
rows, all broadphase flags, and C-verified continuity of the private pose/time
state before granting connected credit. Old source-closed policy and failed
candidate artifacts remain unchanged. Current progress/results are authoritative
in the v4 profile and FastAPI, separate from the already passed component.

`mujoco_cad_bench.py` defines an initial-ground and actual-CAD matched timing
protocol with32steps per trial and six full/adaptive trials per workload. Its
preparation is gated on complete continuous native physics plus an independent
C audit. Reset, startup, warmup, policies, rendering and readback are excluded;
the final device synchronization is included. No timing result is claimed from
this unexecuted protocol.

Continuous CAD verification, same-model timing, original learning/batching and
task success remain required. The new candidate is not substituted into an
existing policy episode. No CPU-relative acceleration is claimed.

The standalone detector's first dispatch took
1.224s including JIT for the whole fixture batch; this is not steady-state
simulation performance or CPU-relative acceleration evidence. Old whole-scene
benchmarks remain historical evidence for their stated contact intervals.

The prior TGS adaptive evaluation was deliberately stopped at the control
boundary after111/750 controls (444 physics steps) following this user priority
change. Its partial trajectory independently passes, with no pinch/lift/move
success. Both waiting PhysX parameter-validation supervisors were stopped before
any child/hardware stage, with waiting reports and cancellation reasons retained.
This was not a timeout, failed physics solve, completed750 episode or restart.
The original web/API on8000 remains untouched. The older work below remains
comparison evidence, not proof of original Isaac runtime or a faster MuJoCo port.

The current acceptance target is the existing `Decentralized-Pinch-Lift-Move`
project: two Go2+D1 robots, 36 actuators, floating bases, real payload contacts,
and the original upper/lower policies. Native TT-NN now executes both checkpoint
policies, the original motor controller, full-model articulated dynamics, contact
constraints, friction/Newton solve and implicit integration on chip0. The coupled
original-policy evaluation `policy-c20d28a06f59491a` completed all 750 controls /
3,000 physics steps (15 simulated seconds), with independent full-trajectory
validation. Pinch, sustained lift and 0.1 m of commanded transport were first
achieved at 2.58, 3.52 and 5.94 seconds. Maximum continuous lifted pinch was
7.18 seconds; contact was lost at 10.22 seconds and the payload returned to the
ground plane at 10.80 seconds. **Task predicates were achieved; holding was not
retained to the end.** CPU physics fallback is blocked. The full goal remains
open, including original randomized/batched training and Isaac/PhysX fidelity.

The source TGS port now records eight **consecutive** full original-scene
physics steps on chip0, following the earlier eight independent coupled numeric
systems (556 native calls). Native inverse mass, sampled materials, persistent
friction patches, all 36 joint constraints, four internal pose advances and
native contact sensor impulses are connected to actual native narrowphases.
Strict C++ frame replay passes all eight actual inputs. A separate C shadow owns
its state throughout the same eight steps: maximum position discrepancy is
3.16e-6 and generalized velocity discrepancy 2.57e-4; native impulse balance
residual is below 7.75e-7. Original numerical tolerances are unchanged. An initial
comparison incorrectly required intermediate force equality between two already
different poses and failed on a 0.0027 N component; that failure is preserved.
The current validation checks intermediate equations at identical inputs and
separately checks the independently evolving state trajectory.

Additional full-hull group `g33` (30 shape pairs) exposed excessive tile padding
and an incorrect expanded edge-coordinate lookup. Compact winning-edge selection
leaves all six full-group CPU fixtures bit-for-bit unchanged and now passes all
six actual native fixtures. Its explicit layout adapter is sealed separately
from legacy physics gates. FastAPI exposes this proof and the actual active run.
The adaptive original-policy episode `policy-tgs-c68af4b4841248a9` was stopped
at111/750 controls for the MuJoCo priority change described above. It used startup
mass/gains/materials and original interval events; it has no task-success or TGS
training credit. This profile cannot resume old physical checkpoints.
Strict speed bounds, SDK recursive scheduling, Isaac parameter binding,
separated-witness completeness and batching remain unverified. The goal is open.

FastAPI now offers the source TGS preset for a new episode with a selected learned
checkpoint. It checks the current continuous source proof in an isolated process
before launching, preserves child-owned status, rejects old-physics resumes, and
runs the independent episode audit after the native worker stops. Existing runs
keep exclusive chip0 ownership. The partial evaluation and its audit are retained.
A separate CPU observer audited each committed immutable control prefix, including source
state/action dimensions, SHA integrity and independent payload-corner geometry;
a passing prefix never grants full-episode credit.

Pinned Isaac Lab v2.1.1 authoring/traversal functions were also executed on the
actual USD assets through in-memory session layers and an attribute-access
facade. They overwrite the robot root's authored32/16 with the task's4/0 and
self-collisions, apply the robot depenetration cap to all26 bodies, and preserve
`None` collider properties. This is source authoring evidence, not an installed
Kit/PhysX parser test. The original payload leaves its solver counts unauthored.
Preserved [official schema documentation](https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/class_physx_schema_physx_rigid_body_a_p_i.html) declares16 position/1 velocity iteration,
whereas the current native prototype has4 position/0 final velocity sweeps. Its
payload damping/depenetration and automatic shape-offset inheritance also need
resolution. The current prototype must not be described as the full original
Isaac physics profile. A native-friendly contact-component iteration planner now
matches the pinned SDK count reduction over all8 graph patterns and all8 full
recorded scene states on CPU; its new scheduling is not yet NPU-verified.

The separate variable-frame implementation now accepts position/velocity counts,
sets the velocity phase's normal penetration clamp to zero, freezes force-drive
impulses in that phase, and advances poses only during position iterations.
An unchanged pinned SDK `iterativeSolveIsland` runs against recording-only body
facades: ten contact/no-contact count cases confirm phase ordering and timing.
Eight complete recorded 54-DoF scene systems with the explicit numeric16/1 batch
pass independent C++ row preparation, contact/joint updates, C pose advancement
and whole-frame impulse balance. Velocity sweeps change velocities while keeping
position, motion, clock and motor impulses unchanged. These systems are separate
initializations, not a continuous policy rollout or proof of SDK island batching.

At the smaller subDt, CPU XLA fusion fails the existing joint velocity gate by
2.27e-4; disabling fast math does not fix it. Separate float32 operations reproduce
all six outputs of that captured C++ fixture bit-for-bit. The failed compiled
comparisons, exact inputs and diagnosis are preserved. The numeric reference uses
explicit separate operations and keeps the original tolerances; native rounding
and the new iteration runtime still require hardware validation. Reports are in
`source_nominal/decplm/tgs-variable-frame/`. The active native4/0 task is unchanged.

`decplm_tgs_variable_native` now prepares the native16/1 validation path. It reuses
the sealed native mass, patch, contact and joint programs with runtime settings,
and exports three new programs for phase selection, penetration-clamp settings
and variable pose advancement. CPU/pruned-argument/StableHLO preflight passes
without opening a device. A separate supervisor waits for the exact current
task worker/controller to exit and for the shared physical0 lock to be free,
then runs export and all eight native full-scene numeric systems. Failed stages
are terminal and preserved. There is no automatic restart or takeover.

`VariableTgsWorld` connects the same graph chain to the continuous full original
scene, including next-state collision queries, material/patch persistence, all
36 joints and pair-filterable native body impulses. Construction rejects missing
or stale actual native16/1 evidence. It has not run yet; continuous own-state
validation must precede a new adaptive policy episode. The active web preset
continues using the4/0 prototype and displays the queued validation separately.

`decplm_tgs_sdk_bindings` now queries real native getters in the installed
CPU-only ovphysx0.6.3 SDK using that package's own PhysX5.11 headers. It loads
both complete original robot USD assets, the actual scaled payload USD and an
infinite ground plane, applies the source actor overrides, and uses the source
200Hz timestep, gravity and friction/bounce settings. All53 dynamic bodies,
two26-link/18-DoF articulations and all72 collision shapes are queried. They map
one-to-one to the full54-body/118-geom native model;46 geoms are visuals. The
loaded Python native library matches the SDK binary by SHA. Assets are unchanged.

That installed parser resolves payload16/1 iterations, angular damping0.05 and
maximum depenetration speed3m/s; robot4/0, CFM0.025 and depenetration1m/s also
reach the engine. At200Hz robot contact offsets range from0.0004905 to0.00188m,
compared with the current prototype's fixed0.02m. All70 robot shapes match the
published gravity/timestep/geometry-extent auto-offset equation to7.46e-11m.
The ground offset is0.02m and the authored payload offset remains1e-5m.
[Omni Physics documents](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/rigid_bodies_articulations/collision.html)
that automatic contact offsets depend on gravity, timestep and geometry extent.

The initial60Hz query is preserved separately and is not the source profile.
The200Hz probe first lacked support for SDK convex-core cylinder bounds in its
getter facade; that partial geometry-equation diagnostic is retained, and adding
the actual cylinder dimensions makes all70 equation checks pass without changing
any queried physics values or tolerance. Full reports and a mapped parameter
array are under `source_nominal/decplm/tgs-sdk-bindings/`; the dashboard exposes
their actual scope and downloads. These values have not been applied to native
stepping. This installed5.11 parser does not establish the original project's
unidentified Kit version or binary equivalence with the pinned5.4.2 row oracle;
original Isaac parameter binding and full task fidelity remain unverified.

The separate SDK-settings candidate now implements payload COM damping and norm
speed limits with the unchanged pinned5.4.2 `bodyCoreComputeUnconstrainedVelocity`
helper as an independent oracle. Its actual body Jacobian maps COM adjustments
back to the complete54-DoF state, including payload origin/COM offset. The full
mass factor maps the adjustment to a separately accounted generalized impulse;
robot velocities and sampled masses/gains/materials are preserved. The parameter
loader deliberately excludes SDK nominal masses and rejects a changed timestep,
actor/collider identities, source inputs or resolved arrays.

Eight complete numeric16/1 scene systems now use all mapped per-shape contact
offsets and body depenetration/CFM/slop settings. All2402 broadphase pair flags and
185 group flags per scene, C++ normal/friction preparation, coupled contact and
all36 joint updates, C pose advances, final velocity invariants and whole-frame
impulse accounting pass the original tolerances. A64-case source helper grid
also exercises enabled/disabled gravity, saturated damping and zero/nonzero
speed caps. These are independently initialized full-scene CPU systems, not a
continuous task or native result. Their reports are in`tgs-sdk-profile/`.

`SdkTgsWorld` connects the same candidate to the full native scene and requires
complete current actual native SDK-profile evidence before construction. It
replaces broadphase offsets, uses sampled native inertia/Jacobians for payload
damping, preserves native patch/material/joint/contact-sensor paths, and exposes
the damping/cap momentum adjustment separately from contacts and motors. It has
not been run or exported yet. Native profile validation and then own-state
continuous validation are still needed. Articulated root caps, recursive/gyro
dynamics, exact island scheduling and target Kit equivalence remain unverified.

`decplm_sdk_tgs_native` now provides the actual native export/check path. It
reuses the sealed original and variable-count graphs and exports two additional
programs: resolved-offset broadphase and full-state payload damping/caps. Its
CPU compiler preflight passes both pruned-input ABIs and64 full-state cap-edge
cases against the unchanged C++ helper and an independent6x6 solve. Adding those
cases found cancellation residue when a large angular speed was capped to zero.
The candidate now reconstructs final free-joint velocity directly and preserves
unchanged angular velocities exactly. Original failing arrays and the preceding
CPU proof are retained in`tgs-sdk-profile/edge-diagnostics/` and`history/`.
Final velocity/COM outputs keep the2e-6 comparison; delta must equal the exact
representable FP32 state difference and impulse must match its mass product.
The updated full eight-scene CPU proof also passes without tolerance changes.

The native checker is prepared to run those64 full-state branches plus all eight
complete scene systems, with actual native inertia, preparation, contact/joint
solves and16/1 advancement. It checks every2402/185 pair/group broadphase flag,
new-offset contact coverage, final velocity-phase invariants and impulse balance,
and preserves raw failure evidence. It has not run on hardware yet.
`decplm_sdk_tgs_followthrough` is actually queued behind the existing variable
supervisor and the physical0 lock. A predecessor merely exiting does not pass:
its successful child results and actual source-closed native proof are required.
The dashboard exposes this separate queue and preflight; the active4/0 task
and the earlier16/1 queue are unchanged. A new continuous own-state recording
and independent replay remain necessary before an SDK-settings policy preset.

The new `coupled-contact-implicit-drive-speed-v1` backend solves contacts,
bounded implicit endpoint arm drives and authored joint speed constraints
together. It corrects an observed legacy integration error: reconstructed
effective arm torque reached 47.53 Nm despite the 9.8 Nm authored limit.
Four recorded loaded contact systems pass CPU, native NPU and full-world
trace checks; an independent C reference also validates eight connected
initial-state steps. The dashboard selects this backend for new runs. Earlier
legacy integration runs failed before sustained lift. Old physical checkpoints
cannot resume under the new drive law. Full nominal evaluation validation took
about 4,066 wall-clock seconds; this is not a speedup claim.

A separate CPU PhysX reference completed the original nominal 15-second task
with the same policy weights, including 11.16 seconds of lifted pinch and
0.514 m of commanded transport. This establishes a useful physics reference,
not NPU success or complete Isaac Sim equivalence. The native backend still
uses MJX elliptic contacts; authored depenetration limits, contact offsets and
PhysX TGS/material equivalence remain incomplete.

The stopped coupled trajectory passes `decplm_trajectory_audit`: all 750 saved
poses, true payload corners, continuity timers and authored control-boundary
speed bounds agree. Maximum corner-record error is 7.64e-8 m. Recorded native
forces establish the contact predicates; this is not an independent force solve
or PhysX equivalence claim. The dashboard grants nominal evaluation credit while
keeping full NPU task readiness false.

`decplm_coupled_followthrough` observes that exact worker without restarting it.
Only a successful complete evaluation/audit allows it to launch the original
RSL-RL runner with the new native physics, normal startup sampling, and recorded
PPO mini-batches. Learner sampling/backpropagation remain explicitly Torch CPU
in that training run. Domain-randomized physical properties and batched scenes
are not implemented.

The first normal-startup training attempt stopped before its first physics step
because the randomized pose activated mesh contact group `g138`. That group now
passes native narrowphase checks, including the actual failed-training geometry.
The expanded 19-group solver passes 51 repeated native constraint comparisons,
exact assembly of all 7,757 original contact slots over 26 activation patterns,
eight independently checked connected steps and four loaded-world solver cases.
`decplm_g138_repair` preserved the failed runs and restarted the original training
as `runner-coupled-startup-02`. That run completed 24 controls / 96 NPU physics
steps and 20 original Torch CPU PPO updates, changed the policy parameters and
recorded its actual mini-batches. Independent CPU comparisons pass all 20.
This verifies one training iteration with native physics. The later full learned
evaluation verifies the task predicates described below; original physical
randomization and complete batched training remain unverified.

`--capture-learner-batches` records the original PPO's actual inputs, clipped
gradients and Adam moments without changing its updates or random stream.
`jax_ppo` implements dynamic actor/critic parameters, PPO loss/backpropagation,
gradient clipping and Adam for a native learner port. Twenty original PPO
updates on a saved-observation numerical fixture pass an independent CPU
comparison; that fixture is off-policy and supplies no training success credit.
Native export requires completed **actual native-physics training** captures
and their CPU reference gate. All 20 actual captured updates now pass native
combined and separate gradient/Adam execution, with CPU tensor readback blocked
inside the kernels. The first native attempt failed on a generated 9-to-54,547
tiled gradient pad; differentiating the original parameter tensors before
packing their gradients resolves it without changing loss or tolerances.
The connected native learner run `runner-native-learner-01` completed 24 controls /
96 NPU physics steps and 20 NPU updates. Independent post-run comparisons pass
every update and verify parameter/moment continuity. Torch backpropagation was
blocked, kernel host reads were zero, and physics state stayed unchanged during
the update and trace recapture. Saved checkpoint parameters and Adam state match
the final actual NPU outputs exactly. CPU sampling, rollout storage, GAE, adaptive
learning-rate decisions and checkpoint mirrors remain explicit.

`decplm_dynamic_policy` prepares an original upper actor with weights supplied
as an input. Its CPU comparisons pass for published and actual learned
checkpoints, plus a controlled final-bias change that checks live binding.
Native inference passes all three cases, including the actual NPU-trained
checkpoint on observations from its own rollout and a controlled bias change.
The web policy selector or CLI `--policy-training-run TRAINING_ID` evaluates a completed
original-runner checkpoint in the same full physical task. The frozen original
locomotion policy and motor controller remain in use. The selected actor also
passes a one-time native-versus-Torch inference check before physical stepping.

Learned-policy checkpoints record the training ID, checkpoint/parameter hashes,
native actor graph and adapter hashes. Resume and direct restore reject policy
changes, including switching between published and learned actors. Physical
state must remain unchanged while the actor is attached and traces recaptured.
`decplm_learned_policy_followthrough` waits for verified native learning,
validates the dynamic actor, launches a fresh full-task learned-policy evaluation
through FastAPI, and independently audits its recorded trajectory. Every failed
gate stops the sequence. These prepared paths do not establish learned-policy
task success, sustained holding or complete Isaac compatibility.
The actual NPU-trained checkpoint evaluation `policy-a9aaf9433c6f4002` completed
through FastAPI: 750 controls, 3,000 native physics steps and 15 simulated seconds.
Its independent full-trajectory audit passes and verifies pinch at 2.58 s,
sustained lift at 3.50 s and commanded move at 5.88 s. Continuous lift lasts
4.50 s; support is lost at 7.52 s and the payload reaches the ground at 7.72 s.
It does not retain the lift to the episode end. Wall time was 2,672.32 s, so this
does not demonstrate acceleration. The selected checkpoint hash matches the
audited final native learner outputs. The expanded contact layout also differs
from the older published-policy run, preventing attribution solely to learning.

The separate `parameterized-core` path makes model mass/inertia and arm actuator
gains explicit tensor inputs. Its CPU gates retain the complete 54-body,
118-geometry scene and pass all eight articulated stages for four property
settings, including 0.1/2.0 kg payloads and robot mass/gain scale bounds. Serial
and four-scene batched mass matrices, forces and acceleration force balance
match independent C checks; each scene uses a different actual pinch/lift/move
configuration, and the maximum relative force residual is 3.67e-7.
The initial componentwise acceleration comparison exposed FP32 amplification
through the ill-conditioned mass matrix; the final checks isolate stages with
identical inputs and independently check both complete pipelines in force units.
Validated fixture hashes bind the CPU results to subsequent native tests.

`decplm_parameter_followthrough` completed after the full learned evaluation.
Native batch sizes 1 and 4 both pass all four property/pose cases across eight
articulated stages, with maximum independent C force residual 2.67e-7. An export
ABI mismatch from an eliminated zero-spring input was preserved and corrected
using explicit semantic input mapping and four-case CPU rewrite checks.
`decplm_parameter_operators` also passes 16 native contact-weight cases,
16 original controller cases and 16 coupled contact/drive cases with mutable
motor gains, preserving the original torque and speed limits.

`decplm_parameter_world` connects those validated graphs to the complete native
world. Model parameters are persistent inputs used by stepping, reset and state
synchronization; gain updates also update actuation and bounded drive inputs.
`decplm_parameter_connected record` runs the full geometry and contact pipeline
with changed startup mass/inertia and reset gains; its separate `compare` phase
checks independent C dynamics, Jacobians, constraint weights, signed distances,
position integration and a CPU coupled solve. Inspect its current report on the
dashboard. The connected eight-step native run and separate independent audit
now pass, including the mid-run gain change/reset with unchanged trace captures.
`decplm_train --physics-profile mass-gains` selects the new original-task adapter.
`runner-mutable-mass-gains-01` completed 24 controls / 96 native physics
steps and 20 native PPO updates on that partial profile (363.92 s wall time).
The independent 20-update and saved-checkpoint audit passes. Startup masses,
gains and RNG state are recorded; the sampled payload was 1.945906 kg.
The training profile above covers mass and gains. Full material randomization,
full randomized task evaluation and complete batched training remain outstanding;
the separate interval-force evaluation path is described below.

The `mass-gains-events` evaluation profile additionally implements the original
three interval wrench terms: payload plus each robot's base/contact pad.
`decplm_interval_events` extracts the finetuning ranges/body selection from the
original source. Its CPU timer/reset/force-buffer audit executes the actual
[pinned Isaac Lab event methods](https://github.com/isaac-sim/IsaacLab/blob/v2.1.1/source/isaaclab/isaaclab/managers/event_manager.py)
on an identical random tape: 1,200 controls, two resets, plus 800-control
serialized RNG/state continuation pass. This does not establish CUDA RNG or
complete Isaac environment equivalence.

Native force transport and forward acceleration pass 12 full-model cases
against independent C generalized forces and force balance. The connected
native eight-step test starts from a recorded lift pose with active contacts,
changes persistent forces after reset, and passes an independent C/CPU coupled
solve/integration audit. This is an integration fixture, not task success.
The runtime transforms forces using each current physics substep's body pose;
the host handles scheduling/sampling. Constant-free generated programs now
receive the same ownership/static-slice guards (runtime audit version 9).

The web's **물성·외력** selector can launch this profile with the coupled backend.
Actual learned-policy evaluation `policy-0e2d617e4e554a99` started through FastAPI
for 750 controls with the audited mutable-trained checkpoint. Its outcome and
actual interval triggers remain pending; do not infer task execution from the
component gates. Version 3 physical checkpoints preserve model/gain inputs,
property RNG, event timers, pending local forces and the last applied world
forces. Resume rejects changed profiles/sources/startup masses. A read-only
boundary recorder and full-evaluation controller audit the existing live run,
without reopening the NPU or replaying its completed prefix.

`decplm_materials` now maps all 70 robot collision shapes to original USD paths,
plus floor/payload, and resolves the task's terrain default and bound materials.
All current effective combine modes are multiply. The original sampler's four
64-bucket tables and final shape assignments match execution of its actual
pinned Isaac Lab class on an identical random tape; internal PhysX shape ordinal
and CUDA RNG equivalence remain unverified.

Five complete-scene material fixtures cover every one of the 7,757 contact slots
and the 3,218 compact slots. Four use source profiles; the fifth tests all 16
combine-mode priority pairings and nonzero restitution. CPU coefficients match
execution of the unchanged pinned PhysX material-combiner C++ source exactly.
The original TGS friction-pair projection also matches at all 3,218 entries,
including the static boundary and dynamic clipping. Its scalar C++ facade is an
equation oracle, not a complete PhysX/TGS engine.

`decplm_material_native` passed the actual chip-0 combination/projection gates
after the full interval evaluation and independent audits completed. These are
operator results; coupled dual-friction/TGS integration remains necessary before
enabling material-randomized training/evaluation. The completed evaluation used
the prior contact law and its existing materials.

`physx_friction_patches` now implements source patch correlation and persistent
COM-local anchors, including broken/disabled friction, normal separation,
stable contact ordering, the two-anchor rebuild rule, and the 32-patch limit.
`decplm_patch_reference` executes the unchanged pinned PhysX C++ routines over
scalar foundational facades and compares all 2,402 original shape-pair managers
(7,757 manifold slots) through eight recorded native full-scene physical steps,
plus 80 source-behavior cases. This is CPU reference evidence; the recorded lift
pose is a numeric fixture, and neither PhysX narrowphase nor complete TGS
equivalence is claimed. COM frames come from independent C kinematics.
`jax_friction_patches` expresses the same preparation with fixed tensor shapes,
all 32 cache slots and the original scene's maximum four manifold slots per
manager. All eight complete-scene steps and 31 applicable behavior/cache cases
pass the independent C++ comparison, including sparse cache compaction and full
cache overflow. `decplm_patch_native` passed all 153 actual native fixture batches,
including 114 recurrent calls feeding device cache outputs directly into
subsequent steps. Host readbacks are used for comparisons only. The initial two
export failures (backend registration order and unsupported static gather
lowering) are preserved under `tgs-contact/history`; equivalent contiguous
slices pass all CPU/C++ fixtures and actual native checks. Contact-solver
integration remains unverified. The
FastAPI dashboard reports these stages separately. Evidence is in
`source_nominal/decplm/tgs-contact/{reference,tensor-reference,native,followthrough}.json`.

The learned `mass-gains-events` evaluation completed 750 controls/3,000 native
physical steps (15 simulated seconds, 3,280.43 wall seconds). Independent geometry
and event audits pass: pinch/lift/move predicates were observed and all three
original wrench terms executed, with four total events. Continuous lifting lasted
at most 1.76 seconds; the box dropped before the first robot force event and was
unsupported at the end. This does not establish sustained holding or complete
original domain randomization. CPU processing still handles observation/reward,
event scheduling and rendering as reported by the runtime; no CPU physics fallback
was used in this evaluation.

`jax_tgs_rows` and `jax_tgs_scene_rows` now implement full-body COM Jacobians,
spatial impulse responses, inertia-dependent articulation CFM, extended TGS
normal/friction preparation and isolated row iterations. The pinned PhysX source
is cloned at `third_party/PhysX-5.4.2`, commit
`19542b61c4fee8e5aaa97f10455933488383d092`. `physx_tgs_row_oracle` executes
unchanged original normal setup/iteration and friction blocks with the original
SIMD math and row structs, using an explicit dense articulation-response facade.
All eight full-scene fixtures/7,757 normal slots and their real contact anchors
pass CPU and native comparisons. Fourteen generated programs pass 52 actual
native chain checks: device Jacobians/responses/velocities feed subsequent row
stages directly, with zero kernel host tensor reads. Original C whole-chain
impulse force-balance checks have maximum relative residual `6.61e-6` on the CPU
response fixtures. Raw native tensors and hashes are saved with the reports.
The inverse mass, contact geometry and anchor levers are supplied as sealed
numeric fixtures; this is not a complete native TGS physical step. SDK defaults
(CFM scale .025, zero offset slop, improved-patch material flag 4) are explicit
fixture settings, and their Isaac/Kit binding remains unverified. Sequentially
coupled contacts/drives/speed limits, TGS motion integration and original
material-randomized task training/evaluation still need implementation. Evidence:
`source_nominal/decplm/tgs-rows/{reference,native,followthrough}.json`.

The top dashboard panel at `http://localhost:8010` provides original-policy
launch/cancel controls, status, actual task frames, logs and recorded state downloads.
Stopped runs with a valid checkpoint can resume through the same panel. The
requested control count is the final absolute control index, including the
already completed portion.
The task frames rasterize NPU-derived geometry on CPU. This does not run the
complete Isaac Sim Kit/RTX application on an NPU. Earlier primitive experiments
remain available below this panel.

The current source-faithful nominal profile enables the task's self-collision
override and retains nominal body friction 0.5, with 2402 candidate pairs and
7757 contact slots. PhysX contact/material equivalence remains unverified. The
previous snapshot's component results are explicitly marked historical.

To run the prepared source profile directly (one two-robot environment):

```bash
TT_VISIBLE_DEVICES=0 TT_ISAAC_DATA="$PWD/outputs/tt_isaac/source_nominal" TT_ISAAC_BROADPHASE_VARIANT=flat2d TT_ISAAC_DYNAMICS_VARIANT=flat2d TT_ISAAC_GRAPH_TRACE=1 TT_ISAAC_COMPACT_CONTACTS=1 TT_ISAAC_COUPLED_DRIVES=1 TT_ISAAC_JOINT_SPEED_LIMITS=1 TT_ISAAC_AUDIT_BROADPHASE=1 TT_METAL_TRACE_ALLOC_TRACKING=1 .venv/bin/python -m tt_isaac.decplm_rollout --id my-policy-run --controls 750
```

Use a fresh ID for each run. A missing active collision program stops the run;
there is no CPU physics fallback. Results are under
`outputs/tt_isaac/source_nominal/decplm/rollouts/`. Runtime remains slower than real time. Safe graph trace replay and compact
constraint storage pass connected initial-state native checks. The web launcher uses both,
with allocation tracking, hidden tensor-index readback guards and view-safe
buffer ownership. Only chip 0 is used; distributed physics and compute-unit
utilization measurement are not implemented.

The dashboard launcher defaults to the validated `flat2d` dynamics/broadphase
graphs. These preserve the original equations while replacing legacy
`[N,K,1]` reductions with flat 2D operations. All eight dynamics stages passed
three connected CPU/C reference cases; implicit integration, 50 broadphase
fixture comparisons, eight connected physical steps and 100 all-program trace
replays also passed. Broadphase capture remains an explicit diagnostic: API
`broadphase_trace=true` requires `audit_broadphase=true`. The read-only CPU AABB
oracle rejects wrong native bits before contact assembly and never supplies
physics results. Ordinary launches keep broadphase uncaptured.

Task lift evidence uses the lowest world-space corner of the payload collision
box; transport uses its center. A body-origin height is insufficient when the
payload tips onto a side. Historical records used the root height, and retain
that label in the dashboard. Resuming such a checkpoint preserves physical
state and pinch evidence but discards old lift/move credit and the hold timer.
The current success contract is `payload-box-lowest-corner-and-center-v1`.
`task_success` records whether the lift/transport predicates were achieved at
any point. The full independent trajectory audit separately reports
`lift_retained_to_episode_end`, final support, and the first subsequent support
loss, return below the lift threshold and contact with the ground plane. A
successful earlier transport event does not imply sustained holding afterward.

The optional joint-speed path uses coupled impulses in the full articulated
mass matrix. CPU checks compare all 36 bounded joint rows against independent
bounded least-squares, test a recorded native arm-speed excess, and validate
position integration with independent MuJoCo integration. A changed speed
constraint policy invalidates physical checkpoint continuation. Native and
connected validation are required before API `joint_speed_limits=true` can
launch. With `coupled_drives=false` this is a projection after implicit
velocity prediction; equivalence to simultaneous PhysX contacts/drives is not
established. It must not be described as ordinary coordinatewise clipping.
The dashboard's new coupled backend enables speed limits and enforces them
inside the contact/drive solve. The API retains explicit flags; use both
`coupled_drives=true` and `joint_speed_limits=true` to select this backend.

Contact assembly now uses a fixed segment layout, preserving all 7757 original
slots while executing only broadphase-active narrowphase groups. Twenty-four native
pattern checks match every slot/default exactly and do not recapture traces.
Connected 8-step validation also passes. Trace storage defaults to 1 GiB after
the larger graphs exceeded 512 MiB; `TT_ISAAC_TRACE_REGION_MB` controls it.
`TT_ISAAC_FIXED_CONTACT_ASSEMBLY=0` selects the previous dynamic assembly for
diagnostics. Narrowphase still computes every pair in an active shape group:
actual recorded geometry had 31 positive pairs but invoked 710 pairs in total.
This remains a major performance issue; no speedup is inferred from the slot test.

`decplm_chunks` provides an experimental eight-pair narrowphase path. CPU checks
cover 88 fixtures across 16 supported groups, retaining every AABB-positive pair
and confirming that omitted slots lie outside the conservative contact margin.
The standalone native gate checks binary dispatch flags, changing pair-ID inputs,
and active contact manifolds against the same 1e-4 criterion as whole-group ports.
This path is **not connected to the task runtime yet**. Its isolated timings omit
contact assembly and do not establish an integrated speedup.

```bash
TT_ISAAC_DATA="$PWD/outputs/tt_isaac/source_nominal" .venv-mjx/bin/python -m tt_isaac.decplm_chunks reference --groups g15
TT_ISAAC_DATA="$PWD/outputs/tt_isaac/source_nominal" .venv-mjx/bin/python -m tt_isaac.decplm_chunks pair-ids --groups g15
TT_ISAAC_DATA="$PWD/outputs/tt_isaac/source_nominal" .venv-mjx/bin/python -m tt_isaac.decplm_chunks export --groups g15
TT_ISAAC_DATA="$PWD/outputs/tt_isaac/source_nominal" .venv/bin/python -m tt_isaac.decplm_chunks run
```

Export/native validation require the physical chip-0 lock to be free. Run these
when task workers have stopped. They preserve all original pair/slot indices.
The effective finetuning scene overrides the asset's arm limits: 9.8 Nm and
150 degrees/s, with stiffness 200 and damping 25. `decplm_actuator_audit` checks
the original source assignments against all 12 compiled arm actuators. Torque
and PD parameters match. The optional speed-limit profile now enforces the
authored arm and leg speed bounds with coupled native impulses; the default
profile keeps that option off until original-task behavior is verified.

The project's original `rsl_rl_demarl.runners.OnPolicyRunner` can now train with
this NPU physical environment via `decplm_rsl`. A nominal-reset diagnostic
completed 24 controls / 96 NPU physics steps, one timeout/reset without CPU FK,
20 original PPO optimizer updates, and a learned checkpoint with changed finite
parameters. **The learner and upper-policy sampling in this path explicitly use
Torch CPU; lower-policy inference and physics use TTNN.** Original randomized
training distribution, batched scenes, NPU backpropagation and task convergence
remain unverified. Ordinary evaluation still uses both original policies on NPU.

```bash
# Optional original-runner dependencies in the native runtime environment:
.venv/bin/pip install -r tt_isaac/requirements-rsl.txt
TT_VISIBLE_DEVICES=0 TT_ISAAC_DATA="$PWD/outputs/tt_isaac/source_nominal" TT_ISAAC_BROADPHASE_VARIANT=flat2d TT_ISAAC_DYNAMICS_VARIANT=flat2d TT_ISAAC_GRAPH_TRACE=1 TT_ISAAC_COMPACT_CONTACTS=1 TT_ISAAC_COUPLED_DRIVES=1 TT_ISAAC_JOINT_SPEED_LIMITS=1 TT_METAL_TRACE_ALLOC_TRACKING=1 .venv/bin/python -m tt_isaac.decplm_train --id my-training-run --iterations 1
```

Use a fresh training ID. `--nominal-init --no-random-episode-clock
--initial-episode-steps 748` reproduces the explicitly restricted runtime-reset
diagnostic, not the original randomized training distribution. The original
checkpoint's CUDA storage tags are materialized on CPU without changing its
model/optimizer values before the original runner loads it. Training shares the
physical chip-0 lock with evaluation. Optional arm speed caps require the
validated speed-limit profile; PhysX contact/drive equivalence remains
unverified. Each rollout reports its selected scope in
`physics_configuration`.

An optional `--learner-backend native-ttnn --native-learner-capture PATH`
connects the original runner/storage/GAE to native PPO gradient/clipping/Adam
kernels. This is currently gated and **has not run on hardware**: `PATH` must
contain actual original-training captures plus independent CPU and native
combined/split kernel gates. Offline observation fixtures cannot approve it.
The update loop preserves the original mini-batch order, adaptive learning-rate
schedule and discarded action-sample RNG consumption. Independent CPU tests
compare its full 20-update sequence to the original PPO.

The native adapter releases physics traces before allocating learner tensors
and recaptures around live parameters/moments, keeping allocation tracking on.
It rejects any physical-state change during an update and blocks Torch CPU
backpropagation. CPU sampling, storage/GAE, scalar scheduling and checkpoint
mirrors remain explicit. Every native update records its actual input/output
arrays; `decplm_native_learner_audit --training PATH` independently checks all
gradients/moments and update continuity after the run. This connected audit is
required for native learner execution credit.

Every completed control saves an atomic `checkpoint.npz` with actual NPU state,
policy histories, RNG state and model/policy/source hashes. Resume rejects a
changed contract, partial control or terminated episode. For example:

```bash
TT_ISAAC_DATA="$PWD/outputs/tt_isaac/source_nominal" TT_ISAAC_GRAPH_TRACE=1 TT_ISAAC_COMPACT_CONTACTS=1 .venv/bin/python -m tt_isaac.decplm_rollout --id resumed-policy-run --resume-from my-policy-run --controls 750
```

Resuming controls 4→8 was bit-for-bit identical to the corresponding uninterrupted
NPU trajectory. Longer combined traces previously produced a false distant-shape
broadphase flag. The dispatch-critical broadphase now executes the same NPU graph
with explicit three-axis AABB operations. Mixed-storage selection was also
incorrect: the adapter now matches each floating condition mask to the branch
storage type. Native logical/select regressions pass 72/12 cases respectively.
Keeping the broadphase graph's activations alive until return passed 50 actual
kinematic/all-program replay checks and a fresh 130-control rollout in the earlier
graph configuration. With the larger corrected mesh graphs, integrated run
`policy-9678e7ef7f43407a` still generated a false g107 candidate after control 53;
the same NPU inputs recomputed eagerly have no wrong pair/group bits.
`broadphase/integrated-mesh-trace-regression.json` records this failure.
The complete broadphase therefore executes uncaptured on NPU by default; only
its trace optimization is disabled. `TT_ISAAC_TRACE_BROADPHASE=1` opts into the
unresolved trace diagnostic. Runtime metadata records `broadphase_trace`
separately. No CPU collision computation replaces it.

Independent trajectory comparison still diverges after pad contact begins around
control116. A replay of the actual135th control reproduced its terminated state
bit-for-bit and exposed repeated endpoints differing only by FP32 roundoff.
`unique-fp32-points-v2` compares position, depth and the complete friction frame
within eight FP32 epsilons at their coordinate scale (about0.95µm here).
Resolvable distinct contacts survive. This changes the physical checkpoint
contract and requires a fresh trajectory after native revalidation. The two
problematic shape groups each passed nine native fixtures after the change.
Full group revalidation is tracked separately in FastAPI.

The solver also stopped at a relative force-balance residual5.6e-4. Its revised
line search measures objective changes using direct Jacobian row increments and
factored differences of squares, and requires force balance before accepting a
flat objective. Four actual contact systems pass CPU checks below3.1e-6.
Native and connected gates are still required before launching a new task.
These checks do not establish task success or PhysX equivalence.

Mesh preprocessing also had
non-supporting face planes: `convex_geometry` rebuilds closed hull triangles from
all unchanged original vertices. Its support-plane audit is visible in FastAPI.
Native overlap fixtures and connected-world integration are revalidated for each
new geometry/manifold contract. The brief payload motion does not meet lift/move criteria.
Standalone checks alone do not establish correctness of a combined rollout.

`decplm_trajectory_audit` independently recomputes all eight payload corners
from every saved control using C kinematics, checks uninterrupted hold and
commanded motion across resumes, and compares reported success flags. Its
native force observations are not an independent force solve. FastAPI provides
the audit JSON alongside the selected trajectory's artifacts.

```bash
TT_ISAAC_DATA="$PWD/outputs/tt_isaac/source_nominal" .venv/bin/python -m tt_isaac.decplm_trajectory_audit --run policy-130b6055916e4543
```

Checkpoint continuation requires matching box/mesh manifold and hull contracts;
old trajectories cannot silently resume with the corrected contact geometry.
The large edge-array concat adapter permutes device tensors to short rows,
avoiding an L1 page-size limit without a host compute/readback path.

The runtime adapter normalizes mixed FP32/BF16 logical operands on device. This
fixes the original box/mesh collision's erroneous zero-normal test. Native
logical regressions pass 72 truth-table cases, and box/mesh g27 passes five
separated/overlapping fixtures. These component checks do not prove task success.

The articulated frontend uses an isolated `.venv-mjx` (MuJoCo/MJX 3.3.2,
JAX/JAXLIB 0.7.1), the official TT JAX code generator from
`/opt/venvs/forge`, then installed TT-NN 0.79 in `.venv` for native execution.
Code generation and runtime validation are separate; export alone is not a pass.
Runtime validation blocks dynamic host readback and CPU-hoisted computation.
The model adapter changes 34 collision cylinders into inscribed 64-sided convex
meshes (maximum radial surface error 0.0603 mm); it checks unchanged body
inertias, joints, actuator parameters, filtering, friction, feet, pads and payload.

```bash
.venv/bin/python -m tt_isaac.decplm_model
.venv-mjx/bin/python -m tt_isaac.decplm_pipeline prepare
.venv-mjx/bin/python -m tt_isaac.decplm_pipeline export
.venv/bin/python -m tt_isaac.decplm_pipeline run
.venv-mjx/bin/python -m tt_isaac.decplm_pipeline prepare --case 1
.venv/bin/python -m tt_isaac.decplm_pipeline run --case 1
.venv-mjx/bin/python -m tt_isaac.decplm_pipeline prepare --case 2
.venv/bin/python -m tt_isaac.decplm_pipeline run --case 2
.venv/bin/python -m tt_isaac.decplm_codegen --component kinematics
.venv/bin/python -m tt_isaac.decplm_preview
.venv-mjx/bin/python -m unittest tt_isaac.test_mjx_math
```

These are development diagnostics. `pipeline run --stage NAME` is explicitly an
isolated-stage check using reference inputs; an unqualified `run` preserves NPU
state between stages. Both currently omit contact solve and integration. Export
and hardware execution share a chip-0 lock and must run sequentially.

Additional real-model diagnostics (`reference`, then `export`, then `run` in
the corresponding environments) are `decplm_collision --group plane-sphere`,
`decplm_collision --group box-box`, and `decplm_collision --group g0`. They cover
three complete shape groups / 88 geometry pairs in the previous snapshot, including
active static pad/payload tests. Raw unused noncontact manifold differences are
retained; all distances and active per-pair contact point sets are validated.
Do not reuse these group pair counts for source_nominal without an exact pair comparison.
Other shape groups can be addressed by their `gN` ID in `collision-contract.json`.

`decplm_contact_solver` checks a Newton Hessian/gradient with nonzero elliptic
friction curvature. `decplm_constraints` checks the complete 13,323-row contact
Jacobian/impedance system; `--part implicit` checks the original implicit-fast
time integrator. `decplm_iteration` checks a full Newton solve on independent
reference snapshots, including a 25 N sustained lateral-force case. It uses
parallel halving candidates because TT's frontend rejects the original nested
`while` loops. Physics and candidate selection execute on NPU; the dispatcher
reads only a UINT32 stop flag per iteration, and the audit records each read.
Reference-fixture generation uses CPU MuJoCo explicitly and is not the NPU
engine's rollout. Component passes still do not establish an integrated task.

FastAPI dashboard and a small real-hardware physics backend. Physics integrates
xyz position and velocity, resolves contact against a horizontal plane, and
applies Coulomb friction on Tenstorrent. It uses FP32 TT-NN operations, retains state on device between
checkpoints, and raises on device errors rather than falling back to the host.

The UI can select either direct TT-NN execution or the compiled Isaac Sim
`PhysicsManager`, which registers the `tenstorrent` engine and dispatches the same
solver through its simulation callbacks. Both routes execute physics on chip 0.
Scenarios are vertical drop (`drop`), ground sliding (`slide`), and 3D drop with
horizontal motion (`projectile`). The latter two accept friction and initial
horizontal speed. The scene author spreads independent environments into lanes.
Two additional scenarios are paired fixed-orientation cube collision
(`collision`) and a world-anchored X-axis slider (`prismatic`). Collision accepts
mass ratio B/A and restitution; the slider accepts mass, spring stiffness,
damping, applied X force, initial displacement and travel limits. The dashboard
shows the registered goal and its verification stages.
The manager and USD publication run on the host; the browser renders recorded NPU
state. This does not run the complete Isaac Sim Kit/RTX application on an NPU.

## Start and stop

From the workspace root, using the existing TT-NN-enabled virtual environment:

```bash
.venv/bin/python -m pip install -r tt_isaac/requirements.txt
.venv/bin/python -m tt_isaac.service start --port 8010
.venv/bin/python -m tt_isaac.service status
.venv/bin/python -m tt_isaac.service stop
```

Open `http://localhost:8010`. On another machine, use the server's forwarded port
8010. Port 8000 belongs to the existing, unrelated service. The dashboard binds
`0.0.0.0`; use `--host 127.0.0.1` for a loopback-only listener. This development
service has no user authentication and exposes bounded NPU job controls.

For foreground operation:

```bash
.venv/bin/python -m uvicorn tt_isaac.web:app --host 0.0.0.0 --port 8010
```

`TT_ISAAC_DATA` selects the persisted output directory; the default is
`outputs/tt_isaac`. Server and worker processes have independent lifetimes. Stop
an active run with the dashboard's cancel button before stopping the server.
Per-run status records the worker PID, and cancellation stops at the next sample
boundary (at most six steps with the default configuration).

## Reproduce validation

```bash
.venv/bin/python -m pytest tt_isaac/test_contracts.py -q
.venv/bin/python -m tt_isaac.verify
.venv/bin/python -m tt_isaac.verify_spatial
.venv/bin/python -m tt_isaac.verify_coupled
.venv/bin/python -m tt_isaac.verify_native
.venv/bin/python -m tt_isaac.verify_native --scenario projectile
.venv/bin/python -m tt_isaac.verify_native --scenario collision
.venv/bin/python -m tt_isaac.verify_native --scenario prismatic
.venv/bin/python -m tt_isaac.benchmark
.venv/bin/python -m tt_isaac.fallback_audit
.venv/bin/python -m tt_isaac.verify_coupled --execution-mode reuse
.venv/bin/python -m tt_isaac.verify_coupled --execution-mode trace
.venv/bin/python -m tt_isaac.verify_native --scenario collision --execution-mode trace
.venv/bin/python -m tt_isaac.verify_native --scenario prismatic --execution-mode trace
.venv/bin/python -m tt_isaac.benchmark_optimized
.venv/bin/python -m tt_isaac.benchmark_optimized --cpu-control
.venv/bin/python -m tt_isaac.verify_fused
.venv/bin/python -m tt_isaac.benchmark_fused
.venv/bin/python -m tt_isaac.verify_native --scenario prismatic --execution-mode fused --batch-size 6
```

Hardware verification opens only chip 0, protected by a project device lock.
Run verification while dashboard jobs are idle. Tests cover analytic free fall
with the semi-implicit Euler error bound, inelastic settling, restitution and
impact energy, non-tile-aligned batches, and zero-gravity stationary state.
Spatial verification covers analytic horizontal free flight, sliding speed and
stopping distance, frictionless momentum, and zero/low-speed stopping without
velocity reversal. Every body and xyz component is checked at every step.
Native verification checks pre/post events, manager stepping, CPU agreement,
publication to real USD transforms, and teardown.

The seven coupled-model hardware cases cover elastic momentum/energy conservation,
unequal-mass restitution against the closed-form collision result, coincident
centers, y/z normals and separating velocities, spring oscillation against the
analytic solution, critically damped convergence, and hard limits under force.
Together with the original eight physics cases, there are 15 invariant/accuracy
cases. HTTP/USD contracts and native/browser integration are checked separately.

Ordinary runs compare every `sample_every` steps, default 6, plus the initial and
final states. Every environment is compared at each checkpoint; the browser and
USD playback receive at most 64 environments; the browser can display 1, 16 or 64.
Each environment's starting xy position is arranged on a display grid while its
computed displacement is preserved. Height and horizontal speed plots compare
the first body's NPU and CPU traces. `states.npz` retains all environments
at the sampled checkpoints. The hardware verification compares every step.

Each run stores `scene.usda`, `trajectory.usda`, `states.npz`, `report.json`,
`config.json`, `trajectory.json`, `status.json`, and `worker.log`. The native route
also stores `native-final.usda`. Open the input scene in Isaac Sim as ordinary USD
Physics. Open `trajectory.usda` to replay computed state: rigid-body simulation
is disabled in that playback artifact to prevent double simulation. Its time
samples are recorded solver output, not an RTX render or a live backend session.
Spatial runs store `position_xyz`, `velocity_xyz`, `reference_position_xyz`, and
`reference_velocity_xyz` arrays in NPZ and in the browser's sampled trajectory.
Existing vertical `z` and `velocity` keys are retained for compatibility.
For collision, NPZ xyz arrays have shape `(samples, environments, 2, 3)` and the
vertical arrays have shape `(samples, environments, 2)`. Browser frames flatten
only the body axis and declare `bodies_per_environment=2`; display limits count
environments, so 64 environments show 128 bodies. Both bodies retain their initial
relative positions. Collision events are accumulated in an NPU tensor.

Prismatic scenes contain real `UsdPhysics.PrismaticJoint` schemas attached to
the world, with X axis, local anchor, lower/upper limits, and a linear DriveAPI.
Applied force is additionally recorded as `tt:externalForce`. The native adapter
uses the authored stage anchors. Recordings disable joints as well as rigid-body
simulation and retain their world anchors to prevent double simulation.

## Build the Isaac Sim manager

The runtime adapter uses the existing checkout's official standalone build:

```bash
IsaacSim/source/libraries/build.sh --target stage-isaacsim-physics-manager-python -j 4
```

The first build downloads the checkout's pinned dependencies, including USD and
CUDA, and can require many GB. This builds the standalone manager and registration
bindings, not the full Kit application. The upstream source checkout is unchanged.
The adapter finds the default Release Python staging directory automatically.
Set `TT_ISAAC_LIBRARY_PATH` to another matching source-build Python staging
directory when necessary. Imports require the matching Warp package. No mock
manager or synthetic registration is used.

## Model and limits

Each independent environment has one fixed-orientation unit cube. Drop mode
retains one vertical degree of freedom; sliding and projectile modes integrate
three translational degrees of freedom. The vertical semi-implicit step is
`vz += gravity * dt`, then `z += vz * dt`. A downward impact projects the cube's center to the support height
and reverses vertical speed with restitution. Impacts slower than `sleep_speed`
settle to zero speed. This is discrete contact, with no continuous collision-time
solver, angular dynamics, general inter-body contact graphs, or arbitrary
USD scene importer. Configurations are reproducibly authored by this prototype.

For spatial modes, the plane's normal impulse per unit mass is
`Jn = max(vz_after - vz_free, 0)`. The tangential velocity magnitude is reduced by
`min(speed, friction * Jn)` while its direction is preserved. On a supported
sliding body this gives deceleration `friction * abs(gravity)`. At zero speed the
solver avoids division by zero, and friction never reverses velocity. The
prototype uses one Coulomb coefficient and an impulse cap; it does not model a
separate static-friction threshold under applied tangential forces.

Pair contact uses the minimum-overlap axis of two AABBs, deterministic x/y/z
tie-breaking, a frictionless restitution impulse and mass-weighted penetration
correction. Only the two bodies in each environment interact. The plane solver
is applied before pair contact. This is not an iterative multi-contact stack
solver: stacked contacts, many-body broadphase, contact torque and tangential
friction between the two cubes are not supported. The provided collision scene
has both bodies supported on the floor and moving horizontally. The numerical
tests additionally exercise free pair normals in x/y/z without floor coupling.

The prismatic model integrates `m*q'' = force - stiffness*q - damping*q'` with
semi-implicit Euler, clamps travel and stops outward velocity at the limits.
Its y/z coordinates are constrained to the authored anchor; the joint reaction
supports gravity. Only this one anchored translational coordinate is supported,
not a general revolute joint or articulated robot. Parameter validation rejects
initial limit violations and timestep/stiffness/damping combinations outside
the prototype's chosen stability bounds.

The native adapter implements lifecycle, stepping, events, snapshots and USD
publication. It does not implement Isaac Sim's general tensor entity factories,
OVStage-handle interoperability, or Kit lifecycle. Unsupported timestep changes
raise rather than silently changing solver behavior.

Timing includes NPU synchronization, CPU validation and progress IO. It is useful
for reproducing this experiment and is not a GPU comparison or a kernel benchmark.

The separate benchmark excludes upload, compilation warmup, snapshots, numerical
validation, USD and web IO. It times 120 warm solver steps at 1,024 environments,
including Python dispatch and final device synchronization. The recorded run:

| Model | NPU loop | NumPy reference loop |
| --- | ---: | ---: |
| Pair collision | 0.5744 s | 0.04064 s |
| Prismatic joint | 0.09476 s | 0.003274 s |

The original high-level TT-NN implementation was slower than this CPU reference
in these measurements. Joint reference arithmetic is FP64 and NPU state is FP32;
this is a single wall-time observation under current host load, not a precision-
matched hardware microbenchmark or GPU comparison. The following measurements
describe the subsequent buffer/trace optimization.

## Optimized device execution

Collision and prismatic runs accept `execution_mode=eager|reuse|trace` in the API.
The dashboard defaults to trace for these two scenarios; older scenarios retain
eager execution. `reuse` preallocates operation outputs, preserving state tensor
addresses and committing new values with device copies. `trace` captures that
same plan and replays it on the device. The equations and precision are unchanged.
Preparation restores all input state before the first user step.

Direct workers use six-step chunks, matching snapshot boundaries; a remainder is
replayed one step at a time. The native manager retains pre/post callbacks and
bookkeeping for every physics step, using the one-step trace. Capturing reserves
`(trace_batch+1)*16 MiB` of trace memory (112 MiB by default), in addition to state
and retained scratch. This is conservative for the supported models. Changing
parameters, dimensions or timestep requires a fresh run/capture. TT-Metal trace
allocation tracking is mandatory and must be enabled before importing TT-NN;
fresh workers set it automatically. Device/capture errors fail the run.

The fallback audit blocks Python TT-NN host transfer and golden fallback
entrypoints during stepping and checks math outputs reside on the device. All
six model/mode cases passed, including a negative control that verifies a host
readback is rejected. Trace cases additionally prohibit re-entry into the Python
equation builder. This checks the exercised physics path; it does not audit all
CPU instructions or firmware. CPU launch/control, USD publication, numerical
reference validation and browser playback remain ordinary host work.

Matched measurements on chip 0: 240 solver steps, 30 warmup steps, median of three
NPU trials. Each trial ends with device synchronization. Initial upload, compile,
capture, snapshots, CPU validation, USD, web IO and native callbacks are excluded.
CPU controls are nine warm NumPy trials per model/size with no device open.
Raw paired CPU samples and independent controls are both retained in JSON.

| Model / environments | Eager NPU | Reuse NPU | Trace NPU (6 steps) | NumPy control | NPU improvement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Collision / 1,024 | 1,204.44 ms | 892.37 ms | 158.05 ms | 80.04 ms | 7.62× |
| Collision / 8,192 | 1,218.59 ms | 905.51 ms | 159.02 ms | 541.47 ms | 7.66× |
| Prismatic / 1,024 | 203.79 ms | 152.87 ms | 29.63 ms | 6.25 ms | 6.88× |
| Prismatic / 8,192 | 204.12 ms | 153.35 ms | 29.77 ms | 18.45 ms | 6.86× |

At 8,192 collision environments trace is approximately 3.4× faster than this
NumPy reference; at 1,024 environments and for both prismatic sizes, NumPy remains
faster. These are workload-specific observations on this host, not a GPU
comparison. Prismatic reference arithmetic is FP64; device state is FP32.

Trace removes per-operation host math dispatches from replay. It still executes
108 collision operations per step without plane friction (142 with friction),
or 19 prismatic operations, plus state commits. For 1,024 collision environments,
submission fell from approximately 1,204 ms to 0.095 ms for 240 steps; the trace
then spent approximately 158 ms waiting for device completion. Submission and
execution overlap, so these numbers do not isolate silicon arithmetic time.
One-step and six-step traces have similar total times, consistent with remaining
device command/kernel/memory overhead from many small operations. A fused device
kernel is implemented for the prismatic model below; collision still uses the
individual-operation trace plan.

`operation_calls` reports logical math operations across physics steps, including
operations executed inside trace. It is not a host dispatch count. The report
separately exposes `host_compute_dispatch_calls` and `trace_replay_calls`, plus
preparation time. Ordinary run timing includes CPU verification and IO and is
separate from these benchmark measurements. The dashboard displays the measured
table and the audit scope. Reports are in `optimization-benchmark.json`,
`fallback-audit.json`, and `coupled-verification-{reuse,trace}.json`.

## Fused prismatic SFPU kernel

The `prismatic` scenario also accepts `execution_mode=fused`, now its dashboard
default. This Blackhole-only kernel uses the installed TT-NN `generic_op` API
and custom TT-Metal reader, compute and writer kernels in `tt_isaac/kernels`.
It does not require rebuilding TT-NN or modifying the upstream Isaac checkout.
Unsupported fused scenarios or hardware raise an error.

Each 1,024-element tile uses one logical Tensix core (one to eight cores for the
supported sizes). The reader loads q, velocity and anchor X. The SFPU computes
spring/force/damping, semi-implicit integration, outward-velocity stopping and
travel clamps in registers, then the writer commits q, velocity and world X.
Inputs use explicit FP32 unpack-to-destination and FP32 accumulation/packing;
the default copy path would lose precision. Other anchor axes remain unchanged.
There are no per-equation TT-NN launches or intermediate DRAM tensors. Each
program still contains separate reader, compute and writer kernels.

Direct workers use up to six physics steps inside the register computation,
then sample/validate as before. The existing `trace_batch` field selects this
chunk size too (default 6). A one-step variant handles remainders and every native
manager callback. Parameters are fixed per run and compiled into the program;
there are no observations or force changes inside a fused chunk. Initialization
warms both exact program variants, restores q/velocity/X and verifies the initial
state before user stepping. Compilation/capture errors do not switch backends.
Fusion can change FP32 rounding; the contract is the existing 1e-3 position and
velocity tolerance, not bitwise equality with the FP64 reference.

Hardware checks passed: three analytic joint cases at every step (oscillation,
critical damping, forced travel limits), and thirteen numerical/audit cases with
random states, both force directions, 1/37/1,025/8,192 environments, partial
chunks and chunk-size bounds 1/32, different stiffness/damping/mass and stiff stable timesteps. Initial
state is checked exactly; no host transfer, Python golden fallback or individual
TT-NN math invocation occurs during audited stepping. Largest errors in these
numerical cases: 1.54e-5 m position and 1.19e-5 m/s velocity. Native calls of six
steps still deliver 360 pre- and 360 post-step callbacks over 360 total steps,
with USD pose/velocity publication and clean teardown.

Longer matched benchmark: 1,920 steps after 60 warmup steps, median of five NPU
trials; separate NumPy controls have nine trials with no device open. All modes
use the same parameters/initial state and final-state checks after every trial.
Preparation, compile, readbacks, reference validation, USD, web IO and native
callbacks are excluded; host submission and final NPU synchronization are included.

| Prismatic environments | Eager NPU | Trace (6 steps) | Fused (1 step) | Fused (6 steps) | NumPy control |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1,646.12 ms | 236.33 ms | 16.50 ms | 2.651 ms | 50.00 ms |
| 8,192 | 1,688.04 ms | 237.61 ms | 20.73 ms | 3.425 ms | 146.93 ms |

Six-step fusion is 89.2×/69.4× faster than the respective trace loop, and
18.9×/42.9× faster than this NumPy reference. One-step fusion preserves per-step
callback opportunities and is also faster than these CPU controls. Actual native
and web runs include host work excluded here. This applies only to this simple,
independent slider model; CPU reference is FP64 and NPU is FP32, and there is no
GPU comparison or general robotics performance claim. Trial ranges and all raw
timings are retained. A prior 240-step exploratory measurement is preserved as
`fused-benchmark-240.json`; the longer result is `fused-benchmark.json`.

`operation_calls` remains an equivalent eager math count (`19*physics_steps`)
for dashboard continuity. Actual fused launches are `device_program_calls` and
`host_compute_dispatch_calls`. A 361-step direct run uses 61 programs (60 chunks
of six, one step remainder); the native route uses 361 one-step programs. There
is no trace memory reservation in fused mode. Numerical evidence lives in
`fused-verification.json`, native integration and browser reports.

### Preconstraint assembly candidate

`mujoco_preconstraint` evaluates the original constraint equations after selecting
active contacts. All33saved full-scene CPU fixtures match the original full-row
J/D/target exactly. The exported NPU component passes33inputs and independent
full-row audit at the existing component tolerances. Selection maps are fixture
inputs: device-side selection, connected trajectories and speed remain pending.
This candidate is separate from the proven active-row world and does not yet
replace its full constraint generation. FastAPI exposes component progress.

The separate `preconstraint-selected-v1` component now selects contacts on the
device and feeds its persistent mapping/count tensors directly to constraint
assembly. All33original inputs and7capacity/subnormal/nonfinite boundary cases
pass physical execution and independent audit. This selector explicitly requires
the original model's zero margins. Trace replay, connected world overflow dispatch,
full trajectory accuracy and timing remain pending. No CPU speedup is claimed.

`preconstraint-traced-v1` passes33allocation-tracked constraint replays.
`preconstraint-pipeline-v1` additionally gathers original friction on the device,
solves the unchanged Newton equations and restores the complete force array.
All33inputs and7selector boundary witnesses pass, with33constraint/160Newton
trace replays and independent full-row/force audit. Continuous-world integration
and matched timing remain pending; these are component results.

The isolated `preconstraint-connected-v2` world now passes all362original-scene
steps and independent MuJoCo C audit, including267selected-contact steps and
16forced path switches. Maximum position/velocity errors are2.2573e-5 and
0.000813343, under unchanged1e-4/1e-3bounds. The first connected attempt stopped
on an INT32dispatcher flag; v2 uses a device UINT32control flag and preserves
the failed attempt. Matched full-world timing is running separately; this
accuracy result establishes no CPU-relative speedup.

The new full-world paired timing completes12trials and independent C audit:
CAD original NPU1864.870ms versus selected329.853ms/step (5.65364x internally),
CPU81.357microseconds. CPU acceleration remains absent. A separate split-Newton
candidate preserves contact/search/stop equations and uses an FP64direction
solve in CPU reference preparation:33fixtures/160iterations pass original
acceleration/force and conservative C error gates. Device implementation and
connected-world validation for that candidate are pending.

Selected-contact input gather (`preconstraint-gather-v1`): v1 physical frame copy failed and is preserved. The separate v2 aligns DMA scratch buffers and passes 33 exact original-array comparisons, eight boundary checks, recovery, and independent audit. Actual device selection → gather → traced original constraint equations passes all 33 inputs and an independent original-row audit. Full-world integration uses the verified fused-broadphase/split-Newton baseline; all 362 connected steps and the independent MuJoCo C replay pass (max position error 1.034669e-5, velocity error 4.681292e-4). Its 267 selected-constraint trace replays retain the original full fallback and force mapping. Six matched timing trials and the independent timing audit pass: ground 155.753ms vs CPU 72.572µs; CAD 179.974ms vs CPU 82.796µs per step. CAD time falls 20.5% from the previous verified NPU 226.520ms, but CPU acceleration is still not achieved. Eighteen fallback, connected-evidence, and timing-tampering tests pass. FastAPI exposes component, connected, and timing evidence separately.

Split smooth acceleration candidate (`acceleration-split-v1`): original force assembly retains generalized and body external forces; an upper-Cholesky triangular solve runs as software FP64 on device RISC. Mass solve passes 33 physical inputs, four invalid-input cases, recovery and independent backward-error audit. The force/solve pipeline passes 12 inputs (three original scene states × four applied-force variants), 12 tracked force replays, and independent audit. Two trace-allocation failures are preserved; v3 warms the status extraction cache before capture. Full-scene integration passes all 362 steps and independent C replay under unchanged bounds (max qpos error 1.236715e-5; qvel 6.670723e-4). Six matched timing trials and independent audit pass: ground 140.849ms versus CPU 71.517µs; CAD 165.882ms versus CPU 82.011µs per step. CAD time is 7.8% lower than the previous verified 179.974ms path, but CPU speedup remains false. Sixteen connected/timing/status evidence tests pass, including an explicit evidence-directory regression check for the FastAPI data root.

Batched contact pipeline: `batch-contacts-v1` assigns one device RISC core per environment for original 12,495-slot selection/gather, using shared nominal model metadata and distinct dynamic geometry. Batches of 4 and 16 pass 22 saved-array checks (184 environment results), including mixed 0/64/65 contacts, nonfinite single-environment inputs, recovery, and independent isolation audit. `batch-constraints-v2` consumes actual device selections/gathers in a four-environment original-equation graph: nine tracked replays cover 36 environment results and all 33 distinct original fixtures; independent audit compares directly to original full constraint rows. The first CPU batch reference attempt failed its tighter exploratory tolerance and is preserved; v2 uses the established device component tolerance (rtol/atol 1e-4) and retains original single-environment outputs as the reference, never the batched result. No trajectory bound changed. Eight evidence-gate tests pass. These are component milestones: complete batched collision, per-environment Newton/fallback, force restoration, integration, original-C trajectories and CPU-relative throughput remain unverified.

Batched Newton: `batch-newton-direction-v1` runs the complete original 54×54 direction solve on one device RISC core per environment. Batch sizes 4/16 each pass all 160 original linear systems (320 ordinary physical solves), single-environment singular/nonfinite isolation, recovery, and an independent backward-error audit. `batch-newton-v1` vmaps the original Hessian/gradient and search equations and freezes all six outputs of converged environments with a sticky per-environment done flag. Nine native batches cover 36 environments and all 33 original cases; independent audit checks 42 converged-lane holds, original full-reference force mapping, force balance, and the unchanged conservative C velocity error budget. The initial native dispatch-read failure is preserved; v2 uses the existing bounded UINT32 control-vector reader, with physics readback guards retained. Eight adversarial status tests pass. These Newton inputs are original fixtures, not yet the live output of the new batched contact pipeline. Complete batched physics and CPU-relative throughput remain unverified.

Live batch contact pipeline (`batch-contact-solver-v1`): v2 connects device contact selection/gather, original constraint graph, sticky per-environment Newton, selected material and original-address full force restoration. Nine constraint traces and 54 Newton traces cover 36 environments/all 33 original fixtures. Independent audit verifies original constraint rows, force balance, exact scatter into 37,521 force rows, and the unchanged conservative C velocity budget. The first C++ warning-as-error attempt is preserved. `batch-material-v1` adds 180 environment checks at batch sizes 4/16 for 0/1/64 contacts, overflow, invalid/duplicate indices, upstream errors, nonfinite active force, ignored inactive NaNs, recovery and cross-environment isolation; independent audit passes. Nine guard/evidence tests pass. This still starts with fixture contact geometry and free dynamics. Compact overflow is explicitly rejected before solving; complete full fallback, batched collision/dynamics/integration, continuous C validation and CPU-relative throughput remain unverified.

Mixed batch full fallback (`batch-fallback-v1`): v3 routes each environment from compact to the original full 37,521-row constraint solver on device. Six scenarios cover normal, forced one/two/all environments, and actual 65/80-contact overflow. Native execution and independent audit pass 24 environment results (22 original fixtures and two synthetic finite overflow equations), nine full solves, and 11 bit-exact checks of unaffected environments. Original fixtures retain the conservative C velocity budget; synthetic overflow checks establish algebraic routing only, not physical trajectories. Two failed trace-allocation attempts remain recorded. The passing version stages data in persistent buffers and warms copy/cache signatures before capture, retaining allocation and physics-readback guards. Twenty-one routing, evidence-tampering and batch-status tests pass. FastAPI reports this milestone separately from complete batched simulation. Batched collision, full articulated dynamics/state handoff, integration, continuous original-C validation and CPU-relative throughput remain pending; the fastest validated single-scene CAD path remains 165.882ms versus CPU 82.011µs.

Batched original kinematics (`batch-kinematics-v1`): one device RISC core per environment evaluates the unchanged original C FP64 kinematic equations from separate private states, with shared nominal-model metadata. Batch sizes 4/16 cover all 145 original poses (308 environment results including wraparound). Physical execution and independent unmodified MuJoCo 3.3.2 replay pass for all 12 position/body/joint/geometry/site fields and raw FP64 workspaces; private input state remains unchanged. The original recording-name collision is preserved as a failed attempt, and native-v2 stores input/output positions separately. Eight adversarial evidence-gate tests pass. This prepares actual state-to-geometry handoff, but does not establish complete batched collision/dynamics/integration or CPU-relative throughput.

Batched persistent integration (`batch-integrator-v1`): separate device RISC cores maintain each environment's FP64 position, velocity and time. Original joint integration writes directly into the private state consumed by batched kinematics; no diagnostic readback feeds the computation. Native execution and independent unmodified MuJoCo C replay pass 1,464 environment results at batch sizes 4/16: 184 original fixture integrations and 1,280 accumulated steps (64 steps per batch). Selected-environment reset preserves the other lanes, with 20 checks across two partial resets per batch. Eight adversarial status tests pass. Accelerations are saved outputs from the original single-environment implicit solver; this verifies integration/state handoff, not complete batched dynamics, collision, physical trajectories or CPU-relative throughput.

Batched broadphase (`batch-broadphase-v1`): original 2,402 candidate pairs and 185 groups are evaluated per environment on separate device RISC cores at batch sizes 4/16. Native execution and independent audit pass 1,312 environment results: 864 saved-geometry cases covering all 430 original inputs, 308 direct device kinematics handoffs covering 145 original poses, and 140 invalid/recovery environments. All 149 captured replays retain allocation tracking. Twelve single-environment NaN/infinity position/rotation probes set only the affected error status, conservatively retain its candidates, and recover on finite input; other environments retain their own results. Direct handoffs also agree with independent original MuJoCo C kinematics followed by the NumPy broadphase oracle. Eight evidence-tampering tests pass. This generates collision candidates, not actual contact geometry; batched narrowphase, complete dynamics/implicit acceleration, continuous full-scene accuracy and CPU-relative throughput remain pending.

Batched CAD narrowphase (`batch-cad-v1`): three original kernel families (plane/mesh, additional CAD, convex CCD) distribute environment–pair tasks across device cores while retaining original vertices, equations and contact slots. All original inputs for 37 groups run in four-environment batches; each group also runs with 16 environments. Native execution and independent MuJoCo C contact-oracle replay pass 2,200 environments, 57,172 pair evaluations and 677 generated contacts, comparing distance, position, frame, count and error diagnostics. Eight evidence-tampering tests pass. This uses finite original geometry fixtures. Remaining collision providers, broadphase filtering, original-address full contact assembly, complete batched dynamics/integration trajectories and CPU-relative throughput remain pending.

Batched remaining plane/box/mesh providers (`batch-legacy-v1`): seven groups (g0, g14, g15, g21, g29, g30, g31) now run at batch sizes 4/16. Native execution and independent original C replay pass 456 environment results, 26,192 pair evaluations and 14,489 contacts. Box-box retains all 50 slots; the original 8/9-contact capacity witnesses pass at both batch sizes. Plane/box nominal extents retain the same FP32 model representation as the verified single-world path; explicit capacity fixtures retain their own original metadata. Eight evidence-gate tests pass. Together with the 37 CAD groups this covers 44 providers, but g5 plane-sphere and g19 sphere-box, full contact assembly/filtering, complete batch dynamics and CPU-relative throughput remain unverified.

Batched analytic sphere contacts (`batch-sphere-v1`): g5 plane-sphere and g19 sphere-box use functions extracted from pinned MuJoCo 3.3.2 sources, with original frame construction and the verified model precision convention. Independent host-port comparison passes 884 inputs. Device batches 4/16 and independent C replay pass 1,784 environment results, 133,800 pair evaluations, 6,680 contacts and 48 boundary environments. Eight evidence-gate tests pass. All 46 providers supported by the verified single-world path now have batched implementations; this does not imply support for every one of the 185 broadphase groups. Full filtering/contact assembly, unsupported-active-group rejection, diagnostic handling, complete dynamics/integration trajectories and CPU-relative throughput remain pending.

Full supported batch collision (`batch-collision-v1`): v2 connects original geometry, actual device broadphase, the 46 supported providers, and all 12,495 expanded contact slots at batch sizes 4/16. Independent NumPy broadphase and original MuJoCo C contact replay pass 732 environments covering all 362 original full-scene geometry inputs, 6,336 contacts and 34 actually active groups. Every inactive slot is checked. The first attempt exposed corruption in large TTNN slice/reshape conversion; raw-vs-final probes isolate it, and v2 uses explicit device packing with bounded NoC transfers. Failed native and diagnostic records remain preserved. Seven physical boundary checks cover active count overflow/nonfinite distance-position-frame, inactive-error isolation, exact recovery and unsupported-group rejection before narrowphase. The unsupported case uses explicitly synthetic finite overlapping geometry; the failed first boundary attempt had no such case in the saved corpus and is retained. Nine routing/evidence tests pass. This completes supported collision from supplied geometry, not full batched state evolution, articulated dynamics, implicit acceleration, continuous original-C trajectories or CPU-relative throughput.

Actual batch collision/solver connection (`batch-collision-solver-v1`): private FP64 poses feed device kinematics, broadphase, supported collision providers, all 12,495 contact slots, original constraints and mixed compact/full Newton with 37,521-row force restoration. Native execution and independent original C geometry/contact plus CPU full-equation replay pass 28 environments covering 18 original physical states and 254 contacts. Five forced full solves and three bit-exact unaffected-lane checks pass; the original conservative C velocity error budget is retained. Eight evidence-tampering tests pass. Synthetic static constraint witnesses are deliberately excluded from this physical geometry check. Articulated quantities and free dynamics still come from original fixtures; complete batched dynamics, implicit acceleration, integration trajectories and CPU-relative throughput remain unverified.

Batched implicit acceleration and state handoff (`batch-implicit-v1`): one device RISC core per environment evaluates the original full 54-DOF implicit-fast effective mass/force equations in FP64, retaining nominal affine actuator bias and damping. Batch sizes 4/16 pass all 92 original inputs (188 environment results), independent unmodified MuJoCo C Cholesky and NumPy audits, ten singular/nonfinite rejection cases, and 110 unaffected-environment/recovery checks. Maximum raw C error is zero; maximum equation residual is 1.819e-12. Actual output acceleration feeds the existing batch integrator and private-state kinematics without physics readback: 184 environments/all 88 integration fixtures pass independent C replay, with zero state error and maximum FK error 6.661e-16. Eight evidence-tampering tests pass. Mass, actuator moment, smooth force and constraint force remain fixture inputs; complete state-derived articulated dynamics, connected continuous trajectories and CPU-relative throughput remain unverified.

State-derived full batch candidate (`batch-world-v1`): private state now feeds FP64 kinematics, original batch articulated graphs, collision, mixed Newton/full-force mapping, implicit solve and integration without fixture intermediate physics. Original nominal fixed-gain/affine-bias actuation uses a new device FP64 kernel after FP32 cancellation was isolated. Two articulated-component attempts retain failed conservative unconstrained-acceleration checks; these are not promoted or erased. Full original state evolution is audited separately under unchanged qpos 1e-4/qvel 1e-3 limits: 72 independent steps (18 physical states × four joint/body applied-force variants) pass, maximum qpos 1.016e-6 and qvel 2.032e-4. A 64-step persistent candidate safely stops after 34 steps when unsupported mesh group g92 activates. Independent C audit verifies all 136 prefix environments (max qpos 6.470e-6, qvel 2.533e-4), and C and NPU-state broadphase agree g92 is active only in the fourth environment. This prefix does not satisfy the original 64-step test. Independent C coverage of the intended 64 steps identifies five missing providers: g80, g92, g42, g32 and g41. Exact geometry witnesses are saved in coverage-geometry.npz. Eight snapshot evidence tests pass. FastAPI reports verified snapshots and the continuous failure separately. Execution remains eager and CPU-relative throughput, traced full-batch execution, broader continuous accuracy and original task success remain unverified.

Five-provider expansion (`batch-extra-contacts-v1`) and full continuous v2: g32/g41/g42/g92 mesh–mesh and g80 sphere–mesh retain the original vertex graphs, FP32 model representation and original contact slots. Batch sizes 4/16 cover all 256 original C trajectory geometries plus a loaded witness per group. Independent unmodified C contact replay passes 2,660 environment results, 73,416 pair evaluations and 186 contacts; all ten batch-size/group loaded witnesses are exercised. Collision v3 now supports 51 groups. Full-world continuous v2 reruns the unchanged four-state/64-step schedule, including forced full solves at steps 8/16/32: all 256 environment results pass independent original C trajectories, maximum qpos 1.164e-5 and qvel 7.072e-4 under unchanged 1e-4/1e-3 limits. The prior g92 failure and both intermediate acceleration failures remain preserved. Eight provider and sixteen full-world snapshot/continuous evidence tests pass. Full execution remains eager; captured execution, wider trajectory/reset/control coverage, CPU-relative throughput and original task success are still pending.

Tracked full-batch execution and throughput (`batch-world-v1/trace-proof.json`, `batch-world-timing-v1`): eleven original graphs now replay from persistent slots with allocation tracking retained. The first attempt is preserved: a live temporary velocity slice overlapped captured scratch. Trace v2 stages velocity, actuation outputs and implicit acceleration persistently. All 64 steps/256 environments pass independent C trajectories with the same 1.164e-5/7.072e-4 maximum position/velocity errors; replay counts match the actual compact/full solve schedule exactly. Three warm NPU trials and six original C trials cover identical four states, controls, forces and 64 natural-routing steps; reset/initialization/output I/O are outside timing, host dispatch/control and blocking device execution are inside. Median NPU elapsed is 19.066780s (13.43 environment steps/s); CPU serial 0.025386689s (10084.02/s), CPU four-thread 0.010200307s (25097.28/s). Endpoint accuracy and exact agreement between CPU serial/parallel trials pass. CPU-relative acceleration remains false (0.000534978x versus the faster CPU mode). Separate synchronized phase attribution retains endpoint accuracy: contact solver 11.405s/64 batches, collision 3.029s, fwd_acceleration 1.311s; these are combined host/device diagnostic costs, not isolated kernel timing. Eleven adversarial evidence tests pass. Next work targets solver iteration/synchronization, redundant inverse computation and wider batching; broader trajectories/reset/control coverage and original task success remain pending.

Fused original Newton iteration (`batch-newton-fused-v1`, `batch-world-v1/fused-proof.json`): matrix/gradient, FP64 direction, search and carry of acceleration plus all five sticky previous outputs now execute inside one allocation-tracked trace. The original equations, 50-iteration bound, per-environment done flags and full fallback are retained. All outputs, constraints, material mapping and full 37,521-row forces are bit-exact to the prior validated solver for 36 environments/all 33 original fixtures; nine constraint and 54 fused replays are audited. Four-world 64-step trajectories, forced switches, iterations and broadphase flags are also bit-exact to separate traces and pass independent C bounds. Ten captured programs replace eleven; 433 compact iterations use one replay each. Three matched warm NPU trials and six CPU trials pass endpoint accuracy: NPU median 18.667019s (13.71 environment steps/s), CPU serial 0.025327593s and parallel4 0.010150670s. This is 2.10% less NPU elapsed time than the prior measured 19.066780s, but CPU acceleration remains false. An additional nested baseline diagnostic attributes 4.545s to search, 2.768s to linear equations, 2.622s to direction and 1.252s to constraints over 64 batches; parent/child timings overlap and must not be summed together. Eleven adversarial gates pass. Graph-level computation, not merely replay dispatch, remains the performance target; the current linear/search exports used optimization_level=0.

Optimization-level-2 Newton experiment (`batch-newton-opt2-v1`, `batch-world-v1/opt2-proof.json`, `batch-world-opt2-timing-v1`): the same linear/search equations are exported separately with HiFi4 and FP32 destination accumulation retained. All 33 original solver fixtures (36 environments), full 37,521-row force restoration, conservative original C budgets and independent residual checks pass. Four 64-step trajectories including forced full-solver transitions pass unchanged original C bounds (maximum qpos 1.16356e-5, qvel 7.07196e-4); routing, iteration counts and ten trace replay counts match the prior version. Three NPU and six CPU trials pass endpoint accuracy. NPU median 17.584524568s (14.56 environment steps/s), CPU parallel4 median 0.010199437s (25099.42/s). NPU time is 5.80% lower than the fused level-0 baseline, but CPU speedup remains false. Static `_main` call inventory shows identical slice/add/multiply counts and no matmul; level 2 adds 103/396 memory conversions to linear/search. These Python call counts are not runtime kernel timings and do not establish the cause of the measured improvement. Further gains require reducing the FP32 product/pairwise-sum graph cost while preserving established accuracy; broader trajectories/reset/control and original task success remain pending. FastAPI exposes this experiment separately from earlier evidence.

Level-2 verification: 22 combined level-0/level-2 evidence-gate tests pass. Browser QA passes at port 8010 with all prior milestones retained, explicit CPU-speedup failure, and new measured throughput; artifacts: `outputs/tt_isaac/qa/mujoco-batch-opt2.{json,png}`.

Selective exact-order reduction experiment (`pairwise-reduce-v1`, `batch-newton-reduce-v1`, `batch-world-v1/reduce-proof.json`, `batch-world-reduce-timing-v1`): a device RISC FP32 kernel partitions rows across cores and evaluates the same halving sum tree. This is chip RISC arithmetic, not CPU physics or a new Tensix reduction. Eight finite synthetic input sizes pass exact-bit independent NumPy/previous-device comparisons and tracked execution. Most small/mid reductions improve in isolation, but 11,664×256 is slower (1.750ms vs 0.987ms), so the rewrite limits each replaced segment to at most one million elements; large trees retain their earlier stages. A conservative AST transform replaces five linear and twenty search segments from the level-0 graphs, retaining the original source and final variable and rejecting escaping intermediates, non-FP32 adds and incompatible strides. All 33 solver fixtures/36 environments pass original force/residual/C-budget audit. Four 64-step full-world trajectories pass unchanged original C error limits, with original routing and iteration counts; no broader physics claim is made. Three matched NPU/six CPU trials pass endpoint accuracy: NPU median 17.569875461s (14.57 environment steps/s), CPU parallel4 0.010258055s (24956.00/s). The 0.08% median difference from level 2 is within overlapping trial ranges, so it does not demonstrate meaningful full-world improvement. CPU acceleration remains false. Results are preserved as a separate experiment; the next target is the FP32 matrix-product/product-reduction cost, not a weaker accuracy threshold.

Reduction experiment validation: 27 transformation/evidence-gate tests and the complete FastAPI browser regression pass. New screenshot/status artifacts are `outputs/tt_isaac/qa/mujoco-batch-reduce.{png,json}`; earlier artifacts remain unchanged.

Tensix matrix precision investigation (`compensated-matmul-v1`): 36 saved-input batch products (144 environment products) cover M×acceleration, J×acceleration, J-transpose×force and weighted Gram products from all 33 original solver fixtures. A three-part BF16 decomposition with six HiFi4 products and FP32 destination accumulation reduces error versus direct matmul, but remains less accurate than existing FP32 product/pairwise-sum equations in every case. Maximum absolute-error/sum-of-absolute-products ratios are plain 0.00269768692, compensated 0.000765155566, existing pairwise 1.49759545e-07. This normalization is a diagnostic metric, not a replacement physical error bound. The decomposition exactly reconstructs diagnostic operands; exact-BF16 single outer products, including sign/exponent variation, are exact in HiFi4. Multiple-term real products still lose precision. Sixteen batch/nonbatch, explicit-zero-padding, packer-accumulation and full-sync configurations reproduce the loss, narrowing the issue to the matmul accumulation path without claiming a hardware root cause. Independent audit verifies all product measurements. The candidate is not installed in the physics solver; full solver/trajectory accuracy and CPU speedup are explicitly unverified. Eight evidence-gate tests pass. Next work should fuse exact FP32 multiplication/reduction and remove intermediates, preserving original accuracy instead of adopting this imprecise candidate.

Accurate SFPU reduction variants (`sfpu-reduce-v1`, `batch-newton-sfpu[-linear|-search]-v1`): the installed `ttnn.mean` full-FP32 SFPU path is enabled explicitly with FP32 destination accumulation and `fast_and_approximate_mode=False`; scalar equal to the power-of-two width makes it a sum. Eight synthetic sizes pass a separate sum-of-absolute-inputs error check and tracked timing audit. This changes summation order and is not claimed bit-exact. For example, 11,664×256 reduction improves from 0.985ms to 0.069ms in isolation. All three variants pass the original 33-fixture/36-environment component audit, but independent 64-step C trajectories reject all-26-reduction and linear-only-five-reduction variants: velocity maxima 0.00125662 (step63/env3) and 0.00182980 (step58/env0 and step63/env3). Both failed attempts are retained with the original 1e-3 velocity bound. Search-only21-reduction variant passes all 256 environment results: maximum qpos 3.28445e-6 and qvel 3.50483e-4; original routing/iteration schedule also remains identical. The proof recomputes capture/replay counts from observed per-lane counts instead of assuming fixed iterations. `sfpu-reduce-v1/world-audit.json` independently replays all three variants against the same unmodified MuJoCo C states and exposes both failures alongside success.

Matched search-only throughput (`batch-world-sfpu-search-timing-v1`): three NPU and six CPU trials pass endpoint accuracy. NPU median 16.473853262s (15.54 environment steps/s), CPU parallel4 0.010153257s (25213.58/s). NPU time is 6.24% below the prior RISC reduction candidate, but CPU-relative speedup remains false. Existing linear equations and FP64 direction are retained. Broader trajectories/reset/control, original policy/task success and actual CPU acceleration remain unfinished. Next work targets exact-order SFPU fusion for linear reductions and product-reduction intermediates, without weakening the failed candidates' accuracy gates.

SFPU/search validation: 28 evidence-gate tests pass, including rejection of forged physical approval and preservation of both failed SFPU trajectories. Full browser regression passes; artifacts are `outputs/tt_isaac/qa/mujoco-sfpu-search.{json,png}`. Matrix-only browser QA also passed; its initial server-start connection refusal log is preserved separately from the successful retry. FastAPI remains on port 8010.

Discarded inverse-acceleration removal (`batch-force-only-v1`, `batch-world-v1/force_only-proof.json`): the original `fwd_acceleration` graph computed preliminary FP32 inverse acceleration that the batch dynamics always overwrites with the verified FP64 mass solve. A backward dependency pass keeps the original smooth-force DAG, preserves live deallocations, removes dead inverse nodes and compacts the input ABI. Generated `_main` shrinks from 7,215 to 385 statements and drops the unused mass input (nine inputs to eight); output is only qfrc_smooth. No force arithmetic is reassociated. Sixteen device results across four original parameterized inputs/permutations are bit-exact to the original force output, with tracked replay and independent pruning/output audit. All 64 full-world states, iteration counts and route flags are bit-exact to the SFPU-search baseline and pass unmodified MuJoCo C limits (qpos 3.28445e-6, qvel 3.50483e-4). Five transformation tests cover live dependencies, deallocations, remapped inputs and rejected side effects.

Force-only throughput (`batch-world-force-only-timing-v1`): three matched NPU/six CPU trials pass endpoint accuracy. Median NPU 15.148741439s (16.90 environment steps/s), CPU parallel4 0.010130262s (25270.82/s). NPU time drops 8.04% relative to the SFPU-search baseline without changing any recorded physical state. CPU acceleration is still false. Exact-order linear reduction fusion, product/reduction intermediates, larger batching and broader physical/task validation remain unfinished.

Force-only validation: 26 transformation/evidence-regression tests pass. Complete FastAPI/browser regression passes with prior failures and measurements preserved; artifacts: `outputs/tt_isaac/qa/mujoco-force-only.{json,png}`.

Exact-order SFPU linear reduction (`exact-sfpu-reduce-v2`, `batch-newton-exact-linear-v1`): a custom Blackhole compute kernel folds tiles and SFPU registers in the original FP32 halving order, with direct FP32 unpack to destination. An identity-input probe identified even/odd column register layout; the first incorrect-layout attempt remains preserved. Eight representative sizes and 24 tile-boundary sizes pass independent bit-exact audits. The largest 11,664×256 reduction improves from 0.987ms to 0.115ms. Five linear reduction trees use the kernel; the accepted search-only SFPU and force-only graphs remain. All 36 solver environments and 64 full-world steps/256 environment results are bit-exact to the prior baseline, including routing and iteration counts. Independent original MuJoCo C errors remain qpos 3.28445e-6 and qvel 3.50483e-4.

Exact-linear throughput (`batch-world-exact-linear-timing-v1`): three NPU and six CPU trials pass the matched endpoint audit. Median NPU 14.238342987s (17.98 environment steps/s), CPU parallel4 0.010115472s (25307.77/s). NPU time is 6.01% below force-only. CPU-relative acceleration, broader reset/control trajectories and original policy/task success remain unfinished.

Exact-linear validation: 23 evidence-gate/regression tests pass. Complete FastAPI/browser regression passes, preserving the initial exact-kernel mapping failure and prior failed candidates. Artifacts: `outputs/tt_isaac/qa/mujoco-exact-linear.{json,png}`. A read-only AST inventory identifies 28 COM, 11 CRB and 42 velocity reduction candidates (width64); these are not yet integrated or validated.

Articulated exact-order SFPU (`articulated-exact-v1`, `batch-world-v1/articulated_exact-proof.json`): replace 28 COM, 11 CRB and 42 velocity closed FP32 halving trees with the already audited exact-order kernel. The graph audit reproduces all 81 transformations and checks source/output hashes. All 64 full-world states/256 environment results, routing and iteration counts remain bit-exact to exact-linear, with original MuJoCo C errors qpos 3.28445e-6 and qvel 3.50483e-4. Three NPU/six CPU matched trials pass endpoint accuracy: NPU median 13.70316404s (18.68 environment steps/s), CPU parallel4 0.010270276s (24926.30/s), a further 3.76% reduction in NPU time. CPU acceleration remains false. Latest-path profiling, product/reduction fusion, larger batches, broader reset/control trajectories and original task success remain pending.

Articulated exact validation: 28 evidence/regression tests and full FastAPI/browser QA pass. Browser artifacts: `outputs/tt_isaac/qa/mujoco-articulated-exact.{json,png}`. Prior failed candidates and all previous measured milestones remain visible.

Latest articulated-path profiling (`batch-world-articulated-exact-timing-v1/profile-audit.json`): two independently audited endpoint/accounting runs retain original C accuracy. Outer synchronization diagnosis attributes 7.834s to contact solving and 2.999s to collision (whole 13.678s). Nested diagnosis identifies 444 fused solver iterations at 5.966s, constraints at 1.248s, and collision assembly at 1.770s. Nested times overlap parent phases and include host/synchronization overhead; these are not kernel-only timings or replacement throughput trials. The forced-switch trajectory contains 37 distinct active collision-group sets across 64 steps, limiting simple whole-collision trace reuse. Inspection identifies the reset/pack kernels processing all 12,495 slots serially per environment.

Parallel contact reset/packing (`collision-parallel-v3`): partition independent original slots across available cores per environment; distance output writes remain 32-byte aligned and disjoint, including the final padded element. The unchanged group assembly retains contact checks. Native and independent deterministic-input audits verify all slots for batch sizes 1/4/16 (21 environments); both operations are bit-exact to previous kernels. Batch4 uses 30 cores/environment: pack median 19.4885ms to 0.82535ms, reset 3.97371ms to 0.20547ms. The first compile-warning failure and second overrestrictive core-count rejection at batch16 remain preserved; v3 checks actual scratch capacity and batch16 passes with seven cores/environment. All 64 world states/256 environment results and solver routing/iterations remain bit-exact to the articulated baseline and pass original C limits.

Parallel-contact whole-world timing (`batch-world-collision-parallel-timing-v1`): three NPU/six CPU matched trials pass independent endpoint accuracy. Median NPU 12.301210872s (20.81 environment steps/s), CPU parallel4 0.010258315s (24955.37/s). NPU time falls 10.23% from the articulated baseline. CPU acceleration is still false. The web UI now shares an in-flight refresh instead of submitting another expensive evidence scan every 1.8 seconds; evidence verification remains unchanged.

Parallel-contact validation: 32 evidence/regression tests pass. Full FastAPI/browser QA passes using the actual browser status response, including verification that only one status request is submitted before it completes. Browser artifacts: `outputs/tt_isaac/qa/mujoco-collision-parallel.{json,png}`. A separate delayed/rejected-request browser test verifies shared refresh promises across timer intervals and retry after failure (`qa/refresh-single-flight.json`).

Parallel exact FP64 Newton direction (`parallel-newton-direction-v1`): four device RISC cores per environment partition Cholesky off-diagonal rows, preserving each original MuJoCo dot-product summation order. The pivot owner broadcasts a distinct immutable row buffer for each column, with per-row readiness flags; factor rows are gathered to the environment leader for unchanged forward/back substitution. Initialization and gather barriers use device semaphores. This is software FP64 on device RISC cores, not Tensix FP64 hardware. All 160 original systems at batches4/16 (320 solves), six singular/nonfinite isolation cases and recovery pass independent equation/residual audit and bit-exact comparison with prior FP64 outputs. Tracked replay also preserves exact results across 90 replays per size/input case: direction latency improves from 5.26–6.24ms to 2.62–3.02ms.

Integrated parallel direction (`batch-newton-parallel-direction-v1`, `batch-world-v1/parallel_direction-proof.json`): all 36 component environments, original 37,521-row force output, and 64 world steps/256 environment results are bit-exact to the preceding verified paths. Original solver limits, sticky convergence, full fallback and controls are unchanged. Independent MuJoCo C errors remain qpos 3.28445e-6, qvel 3.50483e-4. Broader trajectories/reset/control and original policy/task success remain unverified.

Parallel-direction whole-world throughput (`batch-world-parallel-direction-timing-v1`): three NPU and six CPU trials pass matched endpoint accuracy. Median NPU 11.11355965s (23.03 environment steps/s), CPU parallel4 0.010280422s (24901.70/s). NPU time falls another 9.65% from parallel contact packing. CPU-relative acceleration remains false; constraint computation, product/reduction intermediates, core allocation and larger batches remain optimization targets, alongside broader physical/task validation.

Parallel-direction validation: 36 evidence/regression tests and complete FastAPI/browser QA pass. The browser checks the actual status response and submits one request until that response completes. Artifacts: `outputs/tt_isaac/qa/mujoco-parallel-direction.{json,png}`. A read-only inventory finds three further exact-order reduction candidates in the constraint graph (two 768×64 and one 912×64); these are not yet integrated or benchmarked.

Exact constraint sums (`constraint-exact-v1`, `batch-newton-constraint-exact-v1`): replace three closed FP32 halving trees (two 768×64, one 912×64) with the previously audited exact-order SFPU kernel. All 36 complete solver outputs, full force mapping and 64 full-world states/256 environment results remain bit-exact to parallel-direction, including routing/iterations. Independent original C errors remain qpos 3.28445e-6 and qvel 3.50483e-4. A read-only Newton graph inspection identifies multiply→reshape→pad→reduce chains, including large 11,664×228 and 11,664×192 intermediates; future product/reduction fusion must preserve FP32 product rounding and original reduction order.

Constraint-exact throughput (`batch-world-constraint-exact-timing-v1`): three NPU/six CPU trials pass matched accuracy. Median NPU 11.070998048s (23.12 environment steps/s), CPU parallel4 0.010258369s (24955.23/s). NPU median decreases only 0.38% from 11.11355965s; this is a small measured change, not a material solution to the CPU gap. The next target is fusing FP32 multiplication, padding and exact-order reduction to eliminate large intermediate arrays.

Constraint-exact validation: 40 evidence/regression tests and complete FastAPI/browser QA pass. Browser artifacts: `outputs/tt_isaac/qa/mujoco-constraint-exact.{json,png}`. The actual status response, new throughput and retained previous milestones are checked, with one pending refresh request.

Fused FP32 outer-row products (`outer-dot-v1`, `outer-dot-v2`): both variants pass independent FP32 product-rounding and original halving-order audits over eight sizes each, including actual 4×54×54×228 and 4×54×54×192 shapes. The first reader converts rows into tiles on RISC; it is bit-exact but slower for the large products (0.97/0.91ms versus 0.43/0.37ms) and remains preserved. V2 reads existing tiles directly, loads only the selected left row, and uses full-FP32 unpack-to-destination row broadcast before SFPU multiply and exact-order sum. It masks trailing width padding explicitly. Large-product latencies improve to 0.260/0.282ms; several small shapes are slower, so those paths are not substituted. No approximate tensor matmul or CPU physics is introduced.

Integrated outer-product fusion (`batch-newton-outer-dot-v1`, `batch-world-v1/outer_dot-proof.json`): an AST pass replaces only two closed multiply→reshape→pad→reduce chains and preserves input deallocations. Six transformation tests reject changed dtype, nonzero padding, escaping intermediates, altered shape and unexpected effects. All 36 solver environments and 64 world steps/256 environment results remain bit-exact to the exact-constraint baseline, including full force, routing and iteration counts. Independent MuJoCo C errors remain qpos 3.28445e-6 and qvel 3.50483e-4. The 11,664×228 and 11,664×192 product intermediates are no longer materialized.

Outer-dot whole-world throughput (`batch-world-outer-dot-timing-v1`): three NPU and six CPU trials pass matched endpoint accuracy. Median NPU 10.97039909s (23.34 environment steps/s), CPU parallel4 0.010217719s (25054.52/s). NPU time falls 0.91%. Local fusion alone leaves a very large CPU gap. Next work should lift fixed batch4 assumptions toward batch16 across articulated dynamics, constraints and convergence, then verify complete trajectories and CPU-relative throughput; isolated component batch16 proofs do not establish a complete batch16 engine.

Outer-dot validation: 50 transformation/evidence/regression tests and full FastAPI/browser QA pass. Artifacts: `outputs/tt_isaac/qa/mujoco-outer-dot.{json,png}`. The UI retains the slower first candidate and previous milestones while displaying the new measured throughput.

Batch16 articulated dynamics (`batch16-dynamics-v2`, `batch16-dynamics-trace-v2`): six graphs now receive sixteen actual inputs, with FP64 device kinematics, actuation and mass solve. The original exporter accepted a batch argument while constructing four inputs. A dedicated exporter checks serial/vmap16 equivalence. Compiler dead-code removal drops the unused qLD force-stage argument; a JAX liveness proof records the eight live input indices before contract reconstruction. The first wrong-ABI run is retained as failed evidence.

Eager and traced batch16 runs cover 80 environments each, all 72 force/state cases and 36 fields. An independent artifact audit verifies bit equality to the validated batch4 results, unchanged private FP64 states and original control/applied-force inputs. All six traces replay five times with allocator tracking enabled. The first traced attempt passes the first batch, then rejects newly allocated live comparison/input buffers; the corrected harness uses hashed prior comparison artifacts and input slots allocated before capture. No allocator warning is suppressed. Failed attempts remain available through FastAPI.

This verifies articulated dynamics only. Batch16 collision/constraint solving, integration trajectories, throughput and task success remain pending. The latest complete measured batch4 result remains 23.34 environment steps/s versus CPU parallel4 25054.52/s; CPU acceleration has not been achieved.

Batch16 validation: 39 evidence/outer-product regression tests and full FastAPI/browser QA pass. The browser verifies the partial batch16 scope, preserved failures and unchanged batch4 performance claims. Artifacts: `outputs/tt_isaac/qa/mujoco-batch16-dynamics.{json,png}`.

Batch16 contact/Newton (`batch16-constraints-v1`, `batch16-newton-v1`, `batch16-solver-opt-v1`): actual sixteen-input CPU references and NPU graphs replace fixed four-input preparation. The three constraint trees, five linear trees, two large outer products and twenty-one search reductions are transformed with the same validated operations. All 48 environment results / 33 original cases match the prior batch4 implementation bit-for-bit across 15 fields, including the 37,521-row force array, contact mapping, status and iteration counts. Three constraint and 24 fused-iteration trace replays pass allocation tracking. Six graph-transformation tests reject unsafe rewrites.

Batch16 mixed dispatch (`batch16-fallback-v1`): 22 scenarios / 352 environment executions cover every single fallback lane, alternating lanes, all-full routing, 65/80-contact synthetic overflow and recovery. Every unaffected lane and recovered result is bit-exact to the normal path, and selected full-solver lanes match the all-full result. Original independent references and conservative C velocity budgets pass. Trace counts are 21 compact constraint, 42 full constraint and 246 full Newton replays. Preparation primes each possible source lane without enumerating all 65,536 binary masks; identical concat shapes share signatures. No host floating physics fallback is used.

Batch16 complete trajectory (`batch16-world-v1`): collision, FP64 articulated dynamics, mixed compact/full contact solving, implicitfast and integration execute from private state. Sixty-four steps / 1,024 environment steps repeat the same four independently validated initial states across sixteen physical lanes. Every state, routing bit, group flag and iteration count matches batch4 exactly. Independent original MuJoCo C maximum errors remain qpos 3.2844482991123414e-6 and qvel 3.504832557634785e-4. Ten captured programs replay `[64,64,64,64,64,64,63,433,28,156]`. This establishes the batch expansion under these states and forced switching schedules; it does not establish sixteen distinct trajectories, wider controls/resets, policy task success or CPU speedup.

Batch16 matched throughput (`batch16-world-timing-v1`): three warm NPU trials and nine CPU trials (serial, four workers, sixteen workers) pass matched endpoint accuracy. NPU median 19.124657651s, 53.543442 environment steps/s; CPU medians {'serial': 0.098254352, 'parallel4': 0.031739067, 'parallel16': 0.02575639}. Environment throughput is 2.2945× the previous batch4 NPU measurement, while latency per batch increases. CPU speedup remains false (ratio 0.001346763); this is still a large CPU gap. Forty-one evidence/graph regression tests pass. Next coverage must use sixteen distinct initial states, changed controls and selective resets before broad simulator claims.

Batch16 full FastAPI/browser QA passes, including component/fallback/trajectory/throughput scope and unchanged CPU-speedup=false. The four new evidence download endpoints also pass. Artifacts: `outputs/tt_isaac/qa/mujoco-batch16-world.{json,png}` and `mujoco-batch16-artifacts.json`.

Distinct batch16 coverage (`batch16-distinct-v1`): the first sixteen-state run stops after five completed steps on unsupported `g49`; its original-C prefix audit passes. Original-C future trajectory planning finds five missing mesh groups: `g44`, `g47`, `g49`, `g50`, `g58`. New metadata/providers (`batch16-extra-contacts-v1`) pass 10,340 batch4/batch16 environment inputs, 192,324 pair evaluations and 190 contacts against unmodified original-C narrowphase, including loaded witnesses. The new collision runtime has 56 providers and retains parallel assembly.

Distinct batch16 accuracy failures are preserved: v2 executes all 64 steps but lane14 exceeds the original 1e-3 qvel bound at steps61–63 (maximum 0.0012783257938178139). CPU one-step shadows from the recorded NPU state show local error near 1e-5 at that transition; the discrepancy is accumulated and amplified by contact evolution. Reverting search to original FP32 reduction order (v3) does not solve it (maximum 0.001807643649655688). Keeping implicit acceleration in FP64 through integration (v4) also does not solve it (maximum 0.0027608433721013625). Neither experiment is an accuracy success. The standalone FP64 integrator itself matches original C exactly across 1,280 environment steps, including selective resets.

Private-state actuation candidate (`private-actuation-v1`): original model metadata confirms all 36 actuators are unique unit-gear hinges. A device kernel now reads joint position and velocity directly from private FP64 state, avoiding FP32 transmission-value rounding and the dense moment gather for force computation. On 1,280 batch4/batch16 trajectory inputs, its rounded force/generalized-force outputs are bit-exact to original C; two tracked traces replay64 times each without state modification. An independent artifact audit finds 13,979 of46,080 force values changed by the old transmission rounding, maximum difference2.384185791015625e-5. The first native micro attempt's post-capture copy-cache allocation failure is retained; v2 primes both copy signatures before capture with allocation tracking enabled. Full sixteen-state candidate v5 is being validated separately; component equality alone does not establish trajectory accuracy.

Distinct trajectory v5 now passes independent original-C accuracy after switching only actuation to private FP64 hinge state (retaining the existing SFPU search and FP32 acceleration handoff). All16 distinct initial states complete64 steps /1,024 environment steps, including forced full solves. Maximum qpos error2.5249019192763456e-5 and qvel error8.881127365576447e-4 meet the unchanged 1e-4/1e-3 bounds. Earlier failures and rejected variants remain retained. Control/reset execution is a separate gate; the previous53.54 environment steps/s measurement belongs to the earlier four-state repeated workload and does not measure this new path.

Controlled/reset batch16 (`batch16-control-v1`, `batch16-control-v2`): the reference changes controls from step16 by a deterministic0.002-amplitude signal, resets one lane per step24–39 to another original initial state, then resets eight odd lanes at step48 (24 reset events total). The first native attempt stops on g93. That additional provider passes2,068 batch4/batch16 inputs,37,224 pair evaluations and36 contacts against original C (`batch16-control-extra-v1`), bringing the pipeline to57 providers. V2 executes all64 steps; all24 reset targets, unchanged neighbors and all control input bytes match exactly. However, original C trajectory accuracy FAILS: lane6/step44 and lane2/steps61–62 exceed qvel1e-3, maximum0.0023617709026559908. The qpos maximum is3.415557259933699e-5. Reset isolation is a separate passing diagnostic, not an accuracy success.

Error attribution (`batch16-control-stage-v1`) reproduces80 recorded one-step NPU results bit-for-bit at steps35,39,44,61,62. Original C snapshots and effective-system substitution diagnostics indicate constraint reaction force is the largest local sensitivity in most inspected cases; for lane2/step35 it accounts for about1.4469e-4 velocity difference, versus1.2016e-5 for mass. The implicit solve itself matches an independent solve of its given FP32 inputs. These are diagnostics, not independent causal proof or accepted physics changes. The next precision investigation should separate constraint assembly/geometry errors from Newton arithmetic at identical assembled inputs.

Expanded status validation:53 evidence/transformation regression tests, full FastAPI/browser QA, and six new evidence download checks pass. UI reports sixteen-distinct fixed-control accuracy as passed,24 reset-isolation events as passed, and controlled/reset trajectory accuracy as failed with its3 failing environment steps. Prior failures are preserved. Artifacts: `outputs/tt_isaac/qa/mujoco-batch16-expanded.{json,png}` and `mujoco-batch16-expanded-artifacts.json`. New57-provider/private-actuation throughput remains unmeasured; no CPU speedup claim is made.

Identical-input Newton precision diagnostics (`batch16-control-stage-v2`): eighty device stage results reproduce the recorded trajectory bit-for-bit and retain compact J/D/aref/friction/force/mapping. CPU-only full FP64 Newton reduces lane2/step35 local velocity error from1.4513e-4 to9.5348e-6 and step39 from1.0893e-4 to2.2642e-6; FP64 reaction accumulation alone does not explain the difference. Dtype-checked `mixed-probe-v2.json` compares five precision combinations across80 inputs: both linear assembly and search need improved precision for the key cases; FP32 acceleration storage between FP64 iterations gives nearly the same result as full FP64. All400 runs converge within the original50 iterations. Across80 inputs, both-FP64 maximum local error remains4.9514e-5, indicating residual upstream error. These are diagnostic CPU calculations, never fed into production physics; they do not establish controlled trajectory accuracy or performance. The first `mixed-probe.json` is retained but its FP32 search label is invalid because default x64 constants promoted calculations; use dtype-asserted v2. Production and the existing API accuracy gates are unchanged.

Device FP64 Newton components (`newton-fp64-v1`): an independent JAX64 oracle covers160 initial/final acceleration inputs from the five recorded controlled stages. The C++ cone/Hessian/gradient implementation passes the portable host check. `native-v2.json` then passes all160 inputs in10 tracked NPU trace replays using four device RISC cores per environment, with input bytes unchanged and assembly differences around1e-12. `native-direction.json` adds raw FP64 matrix/gradient transport into the parallel FP64 Cholesky kernel; directions match the CPU solve within8.35e-10. These use software FP64 on device RISC cores, not Tensix FP64 tensor hardware. Diagnostic replay times around33ms per batch16 assembly+solve are not a matched simulator throughput result. The first native failure is preserved:32-byte friction rows lost odd contacts, corrected by64-byte rows in v2. Full FP64 search, stopping integration, full/compact routing and controlled trajectory validation remain outstanding. Production/API gates are unchanged and CPU speedup remains unachieved.

Full FP64 Newton component (`newton-fp64-search-v1`, `newton-fp64-iteration-v1`): FP64 stable objective-difference search and the original convergence criteria now run on device RISC cores. One-iteration validation covers160 inputs,20 tracked trace replays and84 already-converged lanes preserved exactly across changed inputs. Selected accelerations equal the CPU FP64 oracle. The complete Newton loop then passes80 inputs over38 trace replays: per-environment iteration counts match CPU FP64 with FP32 acceleration carry, every environment converges within50 iterations, and no floating-point physics returns through the CPU. Independent audit maximum differences are acceleration1.819e-11,force1.319e-11,reaction8.413e-12. Local implicit-system substitution using the device reaction reduces lane2/step35 velocity error to9.5007e-6 and step39 to2.2602e-6; step61 retains4.9059e-5. These are component/diagnostic results, not complete controlled trajectory accuracy.

Search failures remain recorded: v1 failed strict compiler indentation checks; v2 required a5376-byte stack frame that exceeded available local memory after firmware globals. The confirmed stuck process was terminated, device0 reset successfully, and v3 moves large temporary arrays to explicit L1 scratch. Portable strict compilation and actual NPU validation pass. Production world integration, FP32 cost/norm output adapters, mixed full-path validation, complete controlled trajectories, and matched performance remain outstanding. A diagnostic single iteration takes roughly0.2s per16 environments; this is not a simulator benchmark or CPU speedup claim.

Integrated FP64 compact Newton (`batch16-control-v3`): the six-output persistent adapter passes80 inputs and38 replays, including exact FP32 cost/norm conversion. The complete57-provider/private-actuation engine executes64 steps ×16 environments with24 selective resets; all reset/control byte checks pass. Original-C trajectory accuracy still FAILS at lane2/steps61–62 (qvel0.00159845218 and0.00184294101; maximum qpos2.6368891e-5), improved from the prior three failing environment steps but outside the unchanged1e-3 velocity bound. Natural routing in this run uses compact solving throughout, trace counts `[64]*7+[543,0,0]`.

Mixed routing regression (`batch16-fp64-fallback-v1`) separately passes22 scenarios/352 environments: every individual forced lane, alternating/all-full,65/80-contact overflow and recovery. Unaffected lanes and recovery are bit-exact; the full solver is unchanged. FastAPI/browser QA reports the FP64 component and mixed routing passes alongside the remaining two trajectory failures; older failure history remains distinct.59 status tests and six artifact endpoints pass. QA: `outputs/tt_isaac/qa/mujoco-fp64-newton.{json,png}` and `mujoco-fp64-artifacts.json`.

User stop condition: once the current complete controlled/reset trajectory passes the original qpos1e-4/qvel1e-3 independent C audit, pause the active goal. No speed optimization or further feature work should follow that condition without a new resume request. CPU speedup is not required for this requested pause; the overall simulator goal remains unachieved.

The stop condition was satisfied on October18 and the goal was paused. `batch16-control-v4/audit.json` passes all64 steps ×16 distinct environments with24 selective resets: maximum qpos6.947027499371039e-6, qvel4.838502063542194e-4. The targeted change is software FP64 composite inertia/mass assembly, retaining FP32 stage interfaces. Its component proof `crb-fp64-v1/native-v3.json` covers96 inputs and6 tracked replays. Earlier failures remain retained.

The user explicitly resumed the full accelerator goal on October20. Closed source hashes of the accuracy proof were revalidated. Current API field `fp64_crb` exposes this controlled/reset accuracy pass separately from older Newton-only failures and unverified speed;23 focused status tests pass. `batch16-control-profile-v2/native.json` reproduces all1,024 v4 states exactly while attributing synchronized phase latency:119.883896 seconds total,113.778199 seconds (94.91%) in contact solving,2.725646 seconds in collision, and0.071265 seconds in FP64 CRB. This diagnostic includes extra phase synchronization and excludes event/upload and output I/O; it is not matched throughput.

Matched timing of the current controlled/reset workload is implemented by `mujoco_batch16_control_timing.py {cpu,native,audit}`. It includes selective resets, control assignment/upload, host dispatch and synchronized execution in each measured step; model/trace initialization and diagnostic state export/file I/O are excluded. Three NPU trials are compared with three serial, four-thread and sixteen-thread CPU trials. Every recorded step is checked, not only the final state. Results are valid only after `batch16-control-timing-v1/audit.json` passes. The candidate sparse FP64 Hessian implementation skips exact-zero Jacobian entries while retaining summation order; `newton-fp64-v1/host-sparse-v1.json` passes160 inputs bit-exactly against the previous host implementation. Device component and complete-trajectory verification are separate gates; no CPU speedup is established by that host check.

Baseline controlled/reset timing is now independently audited: `batch16-control-timing-v1/audit.json` reports a three-trial NPU median of120.041670352 seconds /8.530371 environment steps per second. CPU medians are0.140790209 seconds serial,0.082737464 seconds with four workers and0.074212251 seconds with sixteen workers (13,798.260883 environment steps per second). The NPU/CPU speed ratio is0.000618221; this path does not accelerate the CPU baseline. Each trial checks every trajectory state. The API exposes this measured result, including the lack of CPU acceleration.

Sparse FP64 arithmetic now passes both device component gates: Hessian assembly160 inputs/10 replays and search160 inputs/20 replays with84 sticky-converged lanes, bit-exact against previous device outputs. The combined engine `mujoco_batch16_world_sparse_search.py` then passes `batch16-control-v6/audit.json`: all1,024 states are bit-exact to v4 and independently within unchanged original-C bounds. v5 (Hessian-only integration) was prepared but not executed; v6 validates the combined change. Matched candidate throughput is separately measured in `batch16-control-timing-v3`; do not use the component diagnostic times as simulator throughput. Mixed full/compact routing regression is also separate.

Combined sparse-engine throughput audit completed: `batch16-control-timing-v3/audit.json` passes all three NPU and nine CPU trials, with every trajectory state checked and unchanged qpos/qvel accuracy. NPU median49.713738151 seconds /20.597928 environment steps per second improves the v4 NPU baseline by2.414658×. CPU medians in the matched candidate run are0.134381758 seconds serial,0.080267110 seconds with four workers,0.085569808 seconds with sixteen workers; fastest tested CPU throughput is12,757.404621 environment steps per second. NPU/CPU ratio remains0.001614586. This is an NPU implementation improvement, not CPU acceleration. The wider simulator objective remains incomplete.

Further search refinements preserve the original controlled/reset accuracy bounds. v7 bypasses exactly zero-weight contact slots; every state remains bit-exact to v4 and its matched median is45.782490610 seconds /22.366629 environment steps per second (`batch16-control-timing-v4`). v8 computes directional mass/Jacobian products once per line search and reuses them across candidate step sizes. This changes FP64 evaluation order: strict raw-byte host comparison and strict FP32-force comparison fail and remain preserved; a160-input diagnostic measures maximum acceleration difference1.4552e-11 and force/reaction difference2.8422e-13, with unchanged FP32 acceleration handoffs and stopping decisions. The subsequent host/device oracle checks retain their existing numeric tolerances; native search also passes84 sticky-converged lanes. Complete original-C trajectory audit `batch16-control-v8/audit.json` independently passes all1,024 environment steps with unchanged qpos6.947027499371039e-6 and qvel4.838502063542194e-4 maxima. Maximum difference from recorded v4 states is3.515517604217036e-26; v8 does not claim bit-exact equality to v4.

`batch16-control-timing-v5/audit.json` independently verifies v8 in three NPU and nine CPU trials, checking every state against the audited v8 trajectory and original C. Median NPU time is23.776801950 seconds /43.067188 environment steps per second,5.048689× the accurate v4 NPU baseline. Fastest tested CPU in this run is four workers at0.071602971 seconds /14,301.082563 environment steps per second; NPU/CPU ratio remains0.003011463. CPU acceleration is still unachieved. New phase profiling and mixed-route regression for v8 are separate gates. API/browser QA currently exposes the v6 sparse engine (20.60 environment steps per second,2.41× NPU-baseline improvement, mixed-route pass) separately from the v4 baseline; v8 UI integration is pending.

FastAPI now runs the validated affine batch engine in a fresh process, rather than only exposing archived proofs. `POST /api/decplm/simulator/runs` accepts `{"steps":64}` (integer1–64, default64) and returns202 with a run ID. `GET /api/decplm/simulator/runs/{id}` reports initialization, simulation, independent auditing and completion. Artifacts are available at `/api/decplm/simulator/runs/{id}/artifacts/{name}` for `audit.json`, `trajectory.npz`, `worker.log` and `request.json`. The fixed original-model16-environment control/reset workload is explicit in the UI; arbitrary control schedules and policy task success are not implied. Device work uses the physical lock, allocation tracking and device-only physics checks. Original MuJoCo C auditing runs afterward, after the device is closed. Each step/lane must satisfy the same1e-4 qpos/1e-3 qvel bounds. Single-job timing is clearly distinguished from the repeated matched benchmark. Completed status validates the audit artifact hash, and a missing worker is reported as failed.

Browser-driven end-to-end run `9da5aea48c9d479d` completed all64 steps /1,024 environment steps and passed independent C accuracy. Its simulation loop took23.716429220 seconds; all three artifact links were verified. QA: `outputs/tt_isaac/qa/mujoco-simulator.{json,png}`; job artifacts: `outputs/tt_isaac/simulator-runs/9da5aea48c9d479d/`.47 focused API/status tests pass, including invalid requests, physical-busy responses, dead workers, missing/changed audit files, evidence-version mixups and incorrect speed claims. API/browser status now exposes v8 accuracy,43.07 environment steps per second,5.05× the accurate NPU baseline, and CPU acceleration false. v8 mixed-route regression passes352 environments across22 scenarios. Its new phase profile reproduces all audited states:23.550878 seconds total,17.416910 seconds in contact solving,2.756414 seconds in collision.

A further FP64 assembly candidate skips exactly zero Jacobian/mass coefficients and rows of zero constraint curvature. `newton-fp64-v1/host-active-v1.json` and `native-active-v1.json` pass160 inputs bit-exactly against the prior implementation. The ten diagnostic native replays average3.132695ms versus10.252239ms for sparse-Hessian-only assembly; individual replay values must not be substituted for these averages. Whole-engine integration v9 and its matched timing (`batch16-control-timing-v6`) are separate gates and remain pending until their audits pass.


The user resumed the acceleration goal after the accuracy stop. v9 now passes whole-trajectory original-C audit and matched timing-v6:19.688790580 seconds /52.0093 environment steps per second, without CPU speedup. Four-core candidate partitioning in `mujoco_newton_fp64_parallel_search_runtime_v2.py` preserves all52 line-search candidates and the original tie order. Portable and native component checks are bit-exact to affine search, including sticky convergence. The first native build failure is retained; v2 fixes C++ misleading indentation. Integrated v10 passes all1,024 controlled/reset states bit-exact to v9 and independent original-C bounds. Matched timing-v7 passes three NPU and nine CPU trials: NPU16.296002424 seconds /62.8374968 environment steps per second; fastest CPU mode median0.096746350 seconds /10584.3786, ratio0.00593681. CPU speedup remains false. This is measured simulation throughput, distinct from component diagnostic timing. The deployed API remains the validated v8 engine until newer mixed-routing and API checks are completed.


v11 caches candidate-independent contact geometry and bypasses inactive contact-row products in the parallel FP64 search. Both component changes pass all160 inputs and sticky-state checks bit-exactly against affine search. `batch16-control-v11/audit.json` passes all1,024 original-C environment steps, bit-exact to v10. Matched `batch16-control-timing-v8/audit.json` passes three NPU and nine CPU trials: NPU15.448543862 seconds /66.2845644 environment steps per second; fastest CPU median0.092535887 seconds /11065.9770, ratio0.00598994. CPU acceleration is still not achieved. `/api/decplm/simulator/benchmark` exposes independently verified current accuracy and matched CPU/NPU measurements without waiting for the complete historical status tree. The simulator worker is versioned as `mujoco_simulator_worker_v11.py`; it additionally requires successful timing and mixed-routing proofs before running. Mixed-routing regression and actual browser execution must pass separately. An exploratory FP32 Newton plus FP64 CRB configuration is queued to determine whether the tensor solver can now retain trajectory accuracy; it is not a validated replacement until independent original-C auditing passes unchanged bounds.


The v11 mixed-routing audit now passes352 environments across22 scenarios, including all individually forced lanes,65/80-contact overflow and recovery. Browser QA `qa/mujoco-simulator-v11.json` passes the actual64×16 run80f9e4afff1545a4, independent original-C audit, three artifact links, current benchmark rendering and zero JavaScript errors; the screenshot was inspected. The measured single run takes15.69242344 seconds and is explicitly not the repeated CPU comparison. The FP32 Newton plus FP64 CRB experiment fails unchanged trajectory bounds at lane2 steps61/62 (maximum qvel0.00161446217), so it is not adopted. Keeping FP64 search while using tensor FP32 Hessian and gradient also fails those two steps (maximum qvel0.00244668361). Offline diagnostic `newton-fp64-v1/precision-attribution-v1.json` separates recorded JAX32 Hessian and gradient perturbations using CPU FP64 solves: on final-state inputs, maximum direction errors are7.64e-9 from the matrix alone and0.0222894 from the gradient alone. This is diagnostic evidence, not a native performance or trajectory proof. A candidate retains tensor Hessians but restores FP64 gradient arithmetic and raw FP64 direction transport; its full native/C trajectory audit and matched timing remain separate gates.


The tensor-Hessian/FP64-gradient candidate now passes all1,024 original-C trajectory checks with the same maximum qpos/qvel errors and543 Newton rounds. Its matched benchmark `batch16-tensor-matrix-timing-v1/audit.json` passes but is slower:19.450017328 seconds /52.647768 environment steps per second, versus the deployed v11 rate66.284564. It is not adopted. Two separate optimizations are under test: matrix-engine matmul for the Hessian outer products, and removal of the now-unused FP32 gradient branch (205 straight-line assignments reduced to156 by dependency pruning). Their trajectory and performance evidence must pass independently before adoption.


The direct FP32 matrix-engine Hessian variant fails original-C bounds at lane2 steps61/62 (maximum qvel0.0012200677) and is not adopted. The first unused-gradient pruning variant fails during trace preparation because regenerating the source AST discarded initialization-time static slice metadata freezing; the device-only guard rejects tensor-index host readback. Its failure is retained. The v2 pruner restores constant-index freezing during initialization, retaining the physics readback restriction. A separate three-BF16-residual-part/nine-matmul Hessian variant passes the complete64×16 original-C audit with maximum qvel0.000283788408; its repeated matched performance measurement remains a separate gate.


The three-part/nine-matmul variant completes its matched benchmark with unchanged accuracy bounds:20.342741302 seconds /50.3373653 environment steps per second, versus fastest CPU11214.7944 (ratio0.00448848). It is slower than deployed v11 and is not adopted. Static pruning removes49 assignments, including48 tensor calls and the unused smooth-force activation. The corrected pruning candidate and refreshed v11 Newton-stage/full-world profiles are queued sequentially to select further changes from current bottleneck measurements.


The corrected pruning candidate passes independent original-C accuracy and a separate bit-exact equivalence audit of all saved states, controls, resets, iterations and routing arrays against the tensor-Hessian baseline. Its matched rate53.4429728 environment steps per second remains below deployed v11. Updated v11 profiling passes recorded-state equivalence: total15.25968 seconds, contact8.95328, collision2.89490, with remaining costs distributed across dynamics. Standalone Newton stage means are3.13528ms assembly,2.64612ms direction and3.86709ms search. These synchronized diagnostics are not matched throughput. A portable two-FP32 arithmetic search prototype passes160 recorded inputs against existing FP64/JAX64 numeric tolerances with exact stopping decisions (`newton-fp64-search-v1/host-dd-v2.json`). It is CPU-only feasibility evidence; SFPU arithmetic precision, native execution and speed remain unverified.


Two-FP32 native SFPU feasibility now passes identity, addition and multiplication for16,384 finite operand pairs (`dd-sfpu-probe-v2/native.json`), including strong cancellation and signed exponent variation. Identity preserves input bits; maximum operand-scaled errors are5.1778e-15 for addition and9.6716e-15 for multiplication against FP64 arithmetic. Trace replay diagnostics are approximately35/35/47 microseconds, not full simulation throughput or a CPU speedup result. The first product build fails SFPU register allocation and is retained; v2 stores Dekker split temporaries in destination scratch tiles. Division, square root, native solver integration and full trajectory accuracy remain unverified. Portable host search v3 also passes160 cases and explicit NaN/infinity ordering checks with the corrected Number v2 header.


Native two-FP32 division and square root now pass three input versions and tracked trace replay (`dd-sfpu-probe-v4/native.json`). Their fused implementation also passes (`dd-sfpu-fused-v3/native.json`), with maximum normalized errors 3.63475e-14 and 1.71272e-14. Earlier fused runs were correctly rejected by allocation tracking; warming input-copy cache allocations before capture fixes preparation without weakening the guard. A fused sqrt(a*a+b*b) passes random operands and tangent vectors from 160 recorded Newton states at alpha 0, 1 and 2^-26, including zero padding (`dd-sfpu-norm-v2/native.json`, max normalized error 1.16270e-14). These are finite-domain component checks, not full solver integration or CPU-relative speedup. Deployed v11 remains unchanged at matched 66.2846 environment steps/s versus CPU 11065.9770. The goal remains active.


Native cone-region classification now passes 49,152 finite operand checks, including exact binary cone boundaries and relative 2^-45 perturbations (`dd-sfpu-region-v2/native.json`). The NPU tangent-norm output feeds classification without host feedback and matches extended-precision branch decisions on 160 recorded Newton states at three candidate alphas (`dd-sfpu-cone-v1/native.json`). A single-kernel version keeps intermediate norms on chip and also passes recorded-state and boundary checks (`dd-sfpu-cone-fused-v1` and `v2`). All branch mismatches are zero; input buffers remain unchanged across tracked trace replays. These validate components only: contact force/cost, reductions, full native search integration, trajectory accuracy and matched CPU-relative acceleration remain to be proved. Single-replay timings do not establish a benefit from this fusion; deployed v11 remains unchanged.


The complete per-contact force and cost formula now runs in one native SFPU kernel, generated from a 93-node two-FP32 graph with 24 live on-chip value slots. `dd-sfpu-contact-v3/native.json` passes 160 recorded Newton states at three candidate alphas, padded to 49,152 contact evaluations; maximum normalized errors are 5.44e-13 for force and 1.08e-12 for cost, with no region mismatches. `dd-sfpu-contact-v4/native.json` also passes synthetic cone boundaries, adjacent values, zero tangent lengths, zero weights and scaled inputs. Both preserve inputs across allocation-tracked trace replays. The initial allocator incorrectly reused reader-produced buffers as compute outputs; v2 keeps input slots separate. A diagnosed subsequent device startup stall required a targeted device-0 reset, after which the same corrected kernel passed. Failure records remain available. This is a contact component result, not full Newton integration or CPU-relative speedup; stable objective differences and accurate reductions remain next.


Stable per-contact objective changes now run in a 143-node two-FP32 native kernel using the existing factored formula; it does not subtract large total costs. A separate SFPU two-FP32 reduction sums 64 contacts, including cancellation tests. The connected kernels pass every original candidate alpha on 160 recorded Newton inputs (`dd-sfpu-change-reduce-v2/native.json`). The batched variant evaluates all 52 candidates for 16 environments concurrently and passes ten recorded states (`dd-sfpu-change-batched-v1/native.json`, 532,480 contact evaluations, maximum normalized per-environment error 2.47e-14; zero candidate exactly zero). Its single-trace diagnostics are 308–318 microseconds, but exclude preparation of Jacobian products, mass terms, joint-limit terms and final candidate selection; they are not a full search benchmark or CPU-relative speedup. All physics kernel connections use device-only trace replay with persistent inputs and no host feedback. Full solver integration and trajectory/timing audits remain required; deployed v11 is unchanged.


A native two-FP32 64-term dot kernel now passes actual Jacobian and mass-matrix operands for 160 recorded Newton environments, testing both acceleration-related and direction vectors. The next variant supplies each vector row from the NPU dataflow reader, avoiding host-side replication; both Jacobian and mass paths pass 20 input-changing trace replays (`dd-sfpu-matvec-jacobian-v1/native.json`, `dd-sfpu-matvec-mass-v1/native.json`). Maximum operand-scaled errors are 6.79e-15 and 7.14e-15; maximum absolute errors are 1.90e-11 and 1.67e-11. The broadcast reader is slower than pre-replicated input in single-call diagnostics, so no speed benefit is claimed. Raw solver-direction conversion, full search preparation and world-level accuracy/performance validation remain outstanding.


Raw FP64 solver-vector conversion now occurs inside the NPU matrix-vector reader, preserving a two-FP32 representation and ignoring the rank/metadata tail. Recorded raw-vector tests pass for both Jacobian and mass matrices, including deliberately non-finite padding outside the 54 physical entries. A live trace now connects native FP64 Newton assembly and Cholesky output directly to those products (`dd-live-direction-v1/native.json`): all 160 environments pass independent extended-precision product checks, direction checks and unchanged-input checks, with no intermediate CPU physics feedback. This establishes the live direction path; acceleration/free-acceleration terms, full candidate selection and world accuracy/performance gates remain outstanding.


The live device pipeline now includes J*acceleration and M*(acceleration-free), with subtraction and two-FP32 conversion performed on the NPU. It also computes the mass objective coefficients direction^T*M*(acceleration-free) and direction^T*M*direction using the actual native Cholesky direction (`dd-live-mass-terms-v1/native.json`). All six products pass independent extended-precision checks over 160 environments and ten input-changing trace replays; padded output rows are exactly zero and physical inputs remain unchanged. Contact-input packing, joint-limit costs, candidate selection and full solver/trajectory timing remain outstanding.


The 36 unilateral joint-limit terms now use a native stable difference kernel and DD reduction for every original candidate. Native objective combination adds contact, limit and mass terms, and a native lexicographic DD selector chooses the lowest-cost candidate. Recorded-component tests pass 8,320 candidate costs; all 160 selected indices also match the historical native affine-search results (`dd-sfpu-objective-select-v1/historical-index-comparison.json`). The selector consumes objective outputs directly on device, but its contact/limit/mass inputs in this test come from separate recorded component runs. Live input packing and the complete search/finish/trajectory/performance gates remain outstanding; no CPU-relative acceleration is claimed.


The live candidate path now starts from the original physical inputs and native Newton direction, gathers contact/limit fields on device, computes all 52 candidates, combines mass/contact/limit costs, and selects the minimum without intermediate CPU feedback. `dd-live-candidate-select-v1/native.json` passes ten replays covering 160 environments; every selected index matches both the independent extended-precision objective and the historical native affine-search result. This is now a connected candidate path rather than recombination of recorded component outputs. Selected-state force/reaction updates and stopping logic remain to be connected and audited before trajectory and matched performance tests. The 7.39–9.59 ms diagnostic traces exclude that finish stage and do not establish whole-simulator or CPU-relative speedup.


The DD candidate path now feeds the original audited FP64 selected-state finish and stopping logic. Its reusable search module passes 160 live inputs and preserves 84 stopped environments under changed-input replay. The full world passes independent original-C accuracy for 64 steps x 16 environments and 24 resets (`batch16-dd-search-v1/audit.json`); every saved state is also bit-identical to v11. Matched timing does not establish acceleration: `batch16-dd-search-timing-v1/audit.json` reports median 15.64945 s /65.4336 environment steps/s versus fastest CPU 14626.1159, ratio 0.00447375. Deployment remains v11. Separate diagnostics measure assembly 3.1385 ms, direction 2.6493 ms and DD search including finish 3.7616 ms, showing little search improvement despite vectorized candidate math. The next target is search preparation/finish overhead; mixed fallback validation of the new path and broader goal requirements remain outstanding.


The recorded-SPD DD solver now reduces intermediate packing in factor and substitution arithmetic, moves triangular update selection to the integer writer, and transfers updated matrix tiles only to the column-owning core. Factor group v12 plus triangular integer v3 passes all 160 cases with lower factors and solutions bit-identical to the original DD solver (`dd-solve-column-chain-native-v1/used-values-equivalence.json`). Mean diagnostic solve time is 3.96069 ms, down from group v7 4.69816 ms. Separate repeated phase timing (`dd-solve-column-chain-profile-v1/native.json`) reports {"factor": 0.0027252473131132624, "triangular": 0.0013182865960213045} seconds. This remains slower than the stable FP64 direction (~2.65 ms); no live-world adoption or CPU-relative acceleration is claimed. Live conversion, rank/failure handling, full trajectories, and broader dynamics acceleration remain outstanding. All intermediate candidates and their source closure/equivalence evidence are preserved.


DD gather and register-retention optimization (`dd-solve-retained-seed-native-v1`): repeated row, column, pivot and diagonal loads are reused; inactive lane1 no longer joins repeated factor barriers. Triangular arithmetic retains the seed and quotient in unused DST vectors130/162, avoiding intermediate pack/unpack; the final output includes the quotient at physical offset64. All160 recorded SPD cases pass and lower factors/directions remain bit-identical to original DD. Mean solve time is 0.0028477488900534808 s; separate repeated phase profile is {"factor": 0.0021256376329498988, "triangular": 0.000765917997341603} s. Full gather unrolling regressed and is not selected. Retained-quotient v1 failed due to input tile copies overwriting scratch; its evidence is preserved, and v2 fixes scratch placement. This remains slower than stable FP64 direction (~2.65ms); no world adoption or CPU acceleration. Live conversion, failure/rank handling and world gates remain outstanding.


DD factor v20 retains the complete column clamp/sqrt/reciprocal arithmetic in unused DST vectors, with one register acquisition. Recorded split-input solve time falls to about2.58ms (`dd-solve-column-register-native-v1`). Raw FP64 initialization and direction packing now execute on device. The live assembly trace (`dd-solve-live-assembly-native-v1`) consumes original7 Newton inputs, produces the exact historical FP64 matrices/gradients, and solves all160 cases with lower factors/directions bit-identical to original DD; no intermediate host physics. However, same-input alternating-order benchmarking including DD input/output conversion (`dd-solve-paired-direction-native-v1`) measures {"dd": 0.002890154530177824, "fp64": 0.0026904732920229437} seconds mean: DD remains slower and is not adopted. Rank/failure handling is still missing, and output rank metadata is deliberately unset. Full trajectories and CPU-relative acceleration remain outstanding. Next work targets conversion fusion into factor/RHS readers.


Raw input conversion is now fused into factor/RHS readers (factor group v25, triangular integer v9). Reusing bit-identical symmetric entries, integer DD splitting, signed-zero handling, and skipping unused upper-triangle conversion reduces the paired direction benchmark to {"dd": 0.002668036974500865, "fp64": 0.0026899042393779384} seconds mean (`dd-solve-lower-input-native-v1`). This is only about0.8% internal stage improvement, not simulator or CPU speedup. The integer split passes2,007,738 host bitwise checks (`dd-split-bits-host-v3`), and all160 native inputs plus the live assembly chain (`dd-solve-live-assembly-native-v2`) preserve lower factors/directions bit-identically. The live chain mean is3.84744ms. Rank/failure handling and raw output rank metadata remain incomplete, so this path is not adopted. Next work targets finite/nonfinite and clamp/rank reporting before full trajectory and timing gates.


The guarded DD direction now reports rank and finite-input status and reruns exceptional environments through the original FP64 solver on the NPU. All48 adversarial/recovery cases match original rank, NaN patterns and directions;19 invoke device FP64 replay, recovery returns to DD. All160 original solver cases pass without replay. Normal stage timing is {"dd": 0.0026961988216498865, "fp64": 0.0026737851003417745} seconds mean, so no stage gain is claimed. The experimental whole world (`batch16-dd-direction-v1/audit.json`) passes original-C64x16 controlled/reset accuracy: maximum qpos 6.947027499371039e-06, qvel 0.0004838502063542194,24 resets. Difference from v11 is at most1.1687e-12. Matched whole-world timing is running; mixed overflow/forced fallback validation and CPU acceleration remain outstanding. Deployment remains v11.


Guarded DD whole-world matched timing is complete (`batch16-dd-direction-timing-v1/audit.json`): three NPU and nine CPU trials pass the same original-C accuracy bounds. Median NPU14.558953837s /70.334724 environment steps/s versus fastest CPU10799.202922/s, ratio0.006512955; CPU speedup is false. This candidate is also slower than the prior split-assembly path14.26987346s and is not adopted. Its correctness/status work is retained; deployment remains v11. Mixed forced fallback/overflow validation for this candidate is pending, and broader dynamics acceleration remains necessary.


A fresh controlled/reset64x16 profile of the split-assembly path (`batch16-split-assembly-detail-profile-v1`) attributes3.84551s to Newton iterations,2.99624s to constraints and3.58239s to collision; nested times overlap parents and are not matched throughput. Direct selected-geometry root COM lookup now replaces2 one-hot reductions, removing91 assignments (1399→1308). Paired full-constraint timing improves from47.13154ms to44.69801ms (~5.2%), all three outputs bit-exact over48 recorded environments (`constraint-root-com-v1`). Full64x16 controlled/reset execution (`batch16-root-com-v1/audit.json`) is bit-exact to v11 and passes original C bounds (qpos6.94703e-6,qvel4.83850e-4). Whole-world timing and mixed fallback validation are pending; no deployment or CPU speedup claim. The profile also identifies128 contact-selection calls over64steps, offering a subsequent strictly per-solve reuse optimization.


Per-solve contact selection reuse now passes the full64x16 controlled/reset trajectory, bit-exact to v11, and original-C accuracy bounds (qpos6.94703e-6, qvel4.83850e-4). The combined root-COM/reuse candidate also passes22 mixed fallback scenarios/352 environments, including all forced lanes,65/80-contact overflow and recovery. Reuse is scoped to one solve, uses identical tensor objects only with no fallback mask, and clears pending state in finally. All64 normal steps reuse routing selection; only normal and recovery reuse it in the mixed suite. Matched timing is running; deployment remains v11 and CPU acceleration is unproven.


The root-COM/contact-reuse matched benchmark passes3 NPU and9 CPU trials with unchanged original-C bounds (`batch16-contact-reuse-timing-v1/audit.json`). NPU median14.016754438s /73.0554284 environment steps/s versus best CPU10351.4861/s; ratio0.007057482, so CPU acceleration remains false. This is ~1.8% shorter than the earlier split-assembly timing14.26987346s, not a paired causal estimate. Deployment remains v11 and the goal stays active. Next focus: direct fixed-model ancestry masks, whose static graph liveness estimate reduces1308 assignments to435; numerical/device verification remains outstanding.


Direct fixed-model ancestry masks now replace the generated body-tree/one-hot reductions in compact constraints, alongside root-COM lookup (`constraint-ancestry-v1`, `v2`). The graph shrinks1399→435 assignments. All three outputs remain bit-exact on48 recorded environments and32 synthetic environments covering all118 geometry IDs on both contact sides. Paired full-constraint timing is47.09086ms baseline versus16.02612ms candidate. Whole64x16 controlled/reset execution is bit-exact to v11 and passes independent original-C accuracy bounds (qpos6.94703e-6,qvel4.83850e-4);22 mixed fallback scenarios/352 environments also pass, including forced lanes,65/80-contact overflow and recovery. No CPU physics feedback or weakened accuracy guards are introduced. Whole-world matched timing is in progress; deployment remains v11.


Ancestry whole-world matched timing is complete (`batch16-ancestry-timing-v1/audit.json`): NPU median 12.157485469000001s /84.22794356703663 environment steps/s, CPU rates {'serial': 7646.863711658157, 'parallel4': 10699.597017023403, 'parallel16': 8959.626148399424}, ratio 0.007872066904298102. Accuracy remains unchanged across3 NPU/9 CPU trials. CPU acceleration remains false, the goal remains active, and deployment stays v11. Next candidate removes unused narrowphase return packaging while preserving raw provider outputs and original collision checks.


World-only raw collision providers omit unused slicing and reshaping of return values while keeping original kernel launch code, persistent raw outputs and diagnostics (`mujoco_collision_raw_runtime_v1.py`). All57 providers match every raw output bit on48 pose environments; assembled contacts, group flags, active groups and status also match (`collision-raw-v1/native.json`). The full controlled/reset64x16 trajectory is bit-exact to v11 and passes independent original-C accuracy bounds (`batch16-raw-collision-v1/audit.json`). Mixed solver routing is unchanged from the ancestry candidate. Matched timing is being audited; deployment remains v11.


Raw collision matched timing passes3 NPU/9 CPU trials (`batch16-raw-collision-timing-v1/audit.json`): NPU median 11.562554001s /88.56174854720145 environment steps/s, CPU {'serial': 7628.234590293814, 'parallel4': 10758.656881289999, 'parallel16': 9077.367582903114}, speedup ratio 0.008231673295689544. This improves over ancestry timing12.157485469s, but CPU acceleration remains false. Deployment stays v11 and the goal stays active. Next investigate allocation-tracked narrowphase trace replay with shared persistent geometry inputs; preserve all output/status checks, dynamic group routing, and scratch ownership guards.


Narrowphase trace replay now uses shared persistent ROW_MAJOR position/rotation buffers and individually captured raw provider kernels (`mujoco_collision_trace_runtime_v1.py`). All57 providers preserve every geometry/diagnostic output across48 changing pose environments, assembled results match, and nonfinite-input rejection/recovery passes (`collision-trace-v2/native.json`). The first component attempt correctly fails allocation tracking because baseline return-packing caches were created after capture; v2 warms all compared paths and allocates inputs first. The first whole-world attempt references that failed component proof; world/native v2 fixes the reference without changing prior sources. The full64x16 controlled/reset run passes original-C accuracy, remains bit-exact to v11, and executes2097 narrowphase trace replays (`batch16-collision-trace-v2/audit.json`). Matched timing is running. Broadphase/routing/status guards remain eager; no corruptible scopes or CPU physics feedback are introduced. Deployment remains v11.


Narrowphase trace matched timing passes3 NPU/9 CPU trials (`batch16-collision-trace-timing-v2/audit.json`): NPU median 11.529075582s /88.81891637511167 environment steps/s, CPU {'serial': 7605.675551180113, 'parallel4': 10568.137498899581, 'parallel16': 8895.957777560398}, ratio 0.00840440582688861. The reduction from raw-collision11.562554001s is only~0.29%, insufficient evidence of a meaningful causal gain; this candidate is retained experimentally, not adopted. CPU acceleration remains false and deployment remains v11. Next investigate static all-supported-group assembly trace, using existing per-environment device flags to ignore inactive/stale provider outputs while retaining route/error guards.


Static supported-group assembly traces pass changing-pose, inactive stale-NaN, active-NaN rejection and recovery checks (`collision-assembly-trace-v2`). Trace-only assembly improves9.0549ms→8.2915ms, so additional NoC write batching was implemented: reset waits every32 rows, packing queues position plus3 separately staged frame rows, group assembly uses16 disjoint128-byte contact payloads before a write barrier. Reset/pack remain bit-exact across batch1/4/16 and all original slots (`collision-parallel-v4`); batch16 pack measures1.898ms versus earlier parallel3.073ms. Combined assembly compares bit-exact to the original pipeline on48 pose environments and all57 synthetically active providers, including stale/error/recovery checks (`collision-assembly-trace-v4`), with alternating-order means8.9055ms→5.5132ms. Full64x16 controlled/reset execution (`batch16-assembly-trace-v2/audit.json`) stays bit-exact to v11 and passes original-C limits. Whole-world matched timing is running; deployment remains v11. The first stage test correctly rejects new negative-test copy cache allocations after capture; v2 primes those copies, retaining all allocation guards.


Combined assembly whole-world matched timing is complete (`batch16-assembly-trace-timing-v2/audit.json`): NPU median 11.385328847s /89.94030947729901 environment steps/s, CPU rates {'serial': 7568.916164319277, 'parallel4': 11052.395261285532, 'parallel16': 8862.923446723764}, ratio 0.008137630563425745. All3 NPU/9 CPU trials meet unchanged original-C bounds. The decrease from raw-collision11.562554001s is about1.5%; CPU acceleration remains false. Deployment stays v11 and the goal stays active. Refresh the whole-world profile next before larger solver/dynamics changes.


Latest assembly-world detailed profile (`batch16-assembly-detail-profile-v2`) passes bit-exact64x16 state comparison: synchronized diagnostic total12.92595s, contact solver5.63886s (Newton iterations3.91105s, constraints1.02838s), collision3.81244s; nested times overlap and are not throughput. A onecore/environment DD factorization keeps the full matrix in local L1 and removes cross-core tile broadcasts. Its first version passes160 recorded cases but slows to3.88192ms versus FP642.69057ms. v2 replaces RISC-expanded rank operands with exact FP32 hardware row/column broadcasts and local NoC tile copies:160 cases pass, complete guarded direction averages2.42456ms versus stableFP642.68313ms (`dd-solve-local-native-v2`). All48 adversarial/recovery cases pass rank, NaN-pattern and numeric checks with19 device FP64 replays (`dd-solve-local-adversarial-v2`). Whole-world integration/timing and mixed solver routing validation remain pending; no CPU acceleration claim or deployment. Some inherited normal-proof prose is stale about rank; actual adversarial assertions and launch code are authoritative.


Local-DD whole-world accuracy passes (`batch16-dd-local-v2/audit.json`):64x16 controlled/reset states meet unchanged original-C bounds, maximum difference from v11 1.1687e-12. It is superseded before matched timing by a faster fourcore broadcast candidate: factor runtime v28 retains parallel block updates and writer v27, replaces expanded rank operands with FP32 unary COL/ROW broadcast plus local NoC tile DMA.160 normal cases average1.89426ms versus stableFP642.67220ms;48 adversarial/recovery cases pass with19 device FP64 replays (`dd-solve-broadcast-native-v1`, `dd-solve-broadcast-adversarial-v1`). The integrated assembly-world candidate passes original-C64x16 accuracy with unchanged errors and22 mixed full/compact scenarios/352 environments, including all forced lanes,65/80-contact overflow and recovery (`batch16-dd-broadcast-v1`, `batch16-dd-broadcast-fallback-v1`). Matched timing is running; no deployment or CPU speedup claim. Saved group flags reveal11645 active environment-group jobs versus33552 scheduled by any-environment group dispatch (34.7%); device per-environment early skipping is the next candidate, but this work fraction is not a wall-time speedup prediction.


Fourcore broadcast whole-world matched timing passes3 NPU/9 CPU trials (`batch16-dd-broadcast-timing-v1/audit.json`): NPU median 10.96773224s /93.3647884168259 environment steps/s, CPU rates {'serial': 7537.65224760166, 'parallel4': 10850.56130144345, 'parallel16': 8834.515361004957}, ratio 0.008604604482940951. This reduces the previous11.385328847s by about3.7%, with unchanged original-C accuracy. CPU acceleration remains false; deployment stays v11 and the goal remains active. Next inspect per-environment inactive narrowphase masking on this experimental world, preserving assembled contacts, active diagnostics and recovery.


Environment-group masking is correct but slower and is not adopted. Nine kernel families read device flags through dedicatedCB31 and skip inactive environments. All57 providers pass off/alternating/on transitions, exact active geometry/diagnostics (excluding vertex-cache read/hit counters), untouched inactive sentinels, assembled output parity and nonfinite/recovery checks (`collision-mask-v1`). Offline C kinematics from audited after-reset NPU qpos supplies128 representative component poses (`collision-mask-world-poses-v1/reference.json`); full-page flag reads measure35.00387ms baseline vs36.41422ms candidate, aligned32-byte reads35.01045ms vs36.34059ms (`collision-mask-world-poses-v2`). No full-world deployment or throughput claim. Static pair-map verification (`collision-pair-map-v2`) confirms all57 providers/1735 pairs use contiguous, same-order ranges of the original2402-pair broadphase table. Across430 recorded poses,5491 of74218 group-selected pairs are active (7.4%), with broadphase margin0.0002. Pair-level skipping is the next candidate; it must emit canonical no-contact values for inactive pairs and validate actual solver/trajectory semantics. The first mapping writer shadows its output-path variable; the misplaced report is preserved under v1/failed-reference.json, and v2 fixes the path. Best validated experimental world remains dd-broadcast-v1; API stays v11 and CPU acceleration remains false.

Pair-level collision masking experiment (2026-10-21): `collision-pair-mask-v3/native.json` passes 57 providers over 128 recorded environment poses, off/alternating/natural pair flags, canonical inactive outputs, exact active geometry and semantic diagnostics (excluding cache instrumentation), unchanged assembled negative-contact indices/geometry, and nonfinite rejection/recovery. Kernels `_pair_masked_v2.cpp` correct the initial NoC source/destination low-address alignment mismatch; failed v1/v2 test artifacts are retained. Paired component means baseline 35.2193 ms vs candidate 40.5319 ms (~15.1% slower), so not adopted or deployed; no full-world accuracy/speedup claim. Best validated experimental world remains `mujoco_batch16_world_dd_broadcast_v1`: 93.3648 environment-steps/s, CPU-relative ratio 0.0086046. Goal remains active. Next investigate batching provider dispatches, rather than further per-pair gating overhead.

Multi-provider scheduling experiment (2026-10-21): original contact kernels execute on disjoint core ranges in one generic_op. `collision-multikernel-v3/native.json` verifies all 57 providers simultaneously, exact geometry/semantic diagnostics except cache instrumentation, 128 recorded environment poses with full assembled parity, and nonfinite rejection/recovery. Cached dynamic schedule reduces component means 35.4917→32.3200 ms (~8.9%). Whole-world attempt `batch16-multikernel-v1/native.json` FAILED: changing active groups creates a program-cache buffer after assembly trace capture; allocation guard rejects replay. No guard weakened. Fixed all57 ungated scheduler (`collision-multikernel-v4/native.json`) passes component checks but is slower, 35.4882→42.9906 ms. Neither adopted/deployed. Next combine fixed scheduling with device group gating; full-world accuracy and matched CPU timing still required. Goal remains active, CPU speedup unverified.

Fixed device-gated multi-provider schedule (2026-10-21): `collision-multikernel-v6/native.json` verifies all 57 provider off/alternating/on transitions, active geometry/semantic diagnostics, inactive sentinels, full assembly parity across128 pose environments, nonfinite rejection and recovery. `mujoco_collision_multikernel_runtime_v4.py` uses original full-page environment masked_v1 kernels, disjoint core ranges and one cached static program. Component means 35.4613→24.1186 ms. `batch16-multikernel-v2/audit.json` passes original-C64×16 with24 selective resets, qpos6.947027499e-6/qvel4.838502064e-4, trajectory bit-exact to dd_broadcast_v1, allocation guards enabled. Matched3NPU/9CPU timing `batch16-multikernel-timing-v2/audit.json`: median10.076581564s,101.6217646 environment-steps/s (previous93.3647884); fastest CPU mode10559.0331 environment-steps/s, ratio0.00962415442, CPU speedup FALSE. New best experimental world `mujoco_batch16_world_multikernel_v2.py`; no API deployment changes. Standalone solver fallback implementation unchanged; full-route integration of this world not separately revalidated. Goal active; next profile remaining stages.

Current-world profiling (2026-10-21): `batch16-multikernel-detail-profile-v1/native.json` passes exact64-step state parity; synchronized diagnostic contact_solver5.2152s, collision1.5955s, Newton iterations3.4925s, constraints1.0271s. Separate current Newton stage traces (`broadcast-newton-phase-profile-v2/native.json`) mean assembly1.2928ms/direction1.8861ms/search3.2370ms. Historical-affine comparison failure retained in v1; v2 checks exact current eager/trace outputs and does not replace original-C audit. `cached-search-phase-v1/native.json` verifies invariant input packing hoist across160 fixture environments×3repeats, exact search outputs; mean3.2356→3.1524ms (~2.6%). Experimental `mujoco_dd_cached_search_runtime_v1.py` requires prepare_inputs after every changed solve setup; not integrated/deployed, no whole-world gain claimed. Next partition search stages to identify dominant computation. Goal active, best validated world remains multikernel_v2.

Search substage analysis (2026-10-21): `dd-search-segments-profile-v1/native.json` passes exact raw output parity on160 fixture environments×3repeats. Largest synchronized segments: contact candidates1.1664ms, FP64finish0.7384ms, mass dots0.6090ms. Segment sum includes extra synchronization and is not throughput. `dd-search-half-v2/native.json` verifies splitting52 candidates across104cores (8environments/core), including exact entire candidate hi/lo outputs and final raw search. Search means3.2302→3.1471ms (~2.6%); not integrated/deployed or claimed as whole-world gain. Next investigate safe consecutive-node DD graph fusion to reduce repeated CB loads/packs in165-node contact candidate kernel. Best whole-world remains101.6218env-step/s, CPU speedup false, goal active.

Half-tile candidate compute (2026-10-21): 11 adjacent add/sub producer pairs fused in `dd-search-fused-v2/native.json` with exact intermediate/final parity but <0.5% search gain, not adopted (v1 compiler ambiguity failure retained). More useful: half-gather runtimev2 uses `VectorMode::R` to compute only top two faces on each of104cores. `dd-search-half-v3/native.json` passes160 fixture environments×3repeats with complete candidate hi/lo and final raw parity; search3.2317→3.0220ms. `dd-gather-half-boundaries-v2/native.json` passes80 synthetic boundary/cancellation/scale/zero-recovery environments; v1 unwarmed copy/untilize-cache allocation failure preserved, safety guards unchanged. `batch16-half-search-v1/audit.json` passes original-C64×16 with24resets and bit-exact state to multikernel_v2: qpos6.947027499e-6,qvel4.838502064e-4. `batch16-half-search-timing-v1/audit.json`:3NPU/9CPU matched trials, NPUmedian9.993413316s/102.4674921env-step/s (~0.83% vs prior101.6217646); fastestCPU10877.7083env-step/s,ratio0.00941995222,CPU speedup FALSE. New experimental world `mujoco_batch16_world_half_search_v1.py`, no API deployment change. New-gather forced/full/overflow routes still need explicit validation. Goal active.

Shared direction conversion (2026-10-21): half-search fallback `batch16-half-search-fallback-v1/audit.json` passes22scenarios/352environments including all forced lanes, alternating/all,65/80overflow and recovery. New `mujoco_dd_shared_dot_search_runtime_v1.py` converts FP64direction once on16cores to tiled DD vectors; both mass dot kernels retain original compute_v2. `shared-dot-search-v1/native.json` verifies dot hi/lo and final raw search exact, mean3.2306→2.8632ms. `dd-direction-tiles-edges-v1/native.json` verifies64environments covering signedzero,ties,subnormals,wide finite exponents and padding against FP32 split. Combined half+shared world `batch16-shared-dot-v1/audit.json` passes original-C64×16/24resets, bit-exact to half_search_v1; errors unchanged(qpos6.947027499e-6,qvel4.838502064e-4). Matched3NPU/9CPU `batch16-shared-dot-timing-v1/audit.json`: NPUmedian9.8287271s/104.1843964env-step/s (~1.7% vs102.46749);CPU9433.8952env-step/s,ratio0.01104362456, CPU speedup FALSE. Best experimental world `mujoco_batch16_world_shared_dot_v1.py`; combined shared-dot fallback routes not yet independently rerun. No API deployment changes; goal active.

Latest fallback/profile and COM gather preparation (2026-10-21): `batch16-shared-dot-fallback-v1/audit.json` passes22scenarios/352environments including forced lanes, alternating/all,65/80overflow and recovery. Fresh synchronized `batch16-shared-dot-detail-profile-v1/native.json` matches all audited states: contactsolver4.8316s, collision1.5688s, com_pos0.8047s, fwd_velocity0.7468s; nestedNewton3.1373s/constraints1.0233s. Static `com-pos-gather-map-v1/reference.json` proves25 exact one-hot selection patterns in existing com_pos graph. New `static-gather-v3/native.json` verifies75 finite normal/signedzero/subnormal cases against existing masked SFPU reduction. Runtimev3/kernelv2 directly gathers original rows and reproduces exponent-zero flush topositivezero; v1Shape API and v2subnormal failures retained. Fullstage integration/parity/timing remains pending; no world/API change, no new throughput claim. Best world remains104.1844env-step/s; goal active.

COM direct selections integrated (2026-10-21): transformv2 replaces25proven one-hot reductions and relocates retained deallocations to lastuse; assignments779→669. ROW_MAJOR helper stagev1 passes80environments but only12.747→12.344ms. DirectTILE runtimev4/reader_v3 avoids conversion; `static-gather-v4/native.json` passes75normal/signedzero/subnormal cases, `com-pos-gather-stage-v2/native.json` passes80environments with all3outputs exact and means12.7358→12.1043ms. `batch16-com-gather-v1/audit.json` passes originalC64×16/24resets; every state exact to shared_dot_v1, unchanged qpos6.947027499e-6/qvel4.838502064e-4. Matched3NPU/9CPU timing `batch16-com-gather-timing-v1/audit.json`: median9.775327855s/104.7535198env-step/s (~0.55% measured increase),CPU10454.2754env-step/s,ratio0.01002016070,CPU speedupFALSE. Best experimental world `mujoco_batch16_world_com_gather_v1.py`; APIunchanged. Solver itself unchanged from shared_dot22scenario fallback proof. Next investigate analogous proven staticgathers in fwd_velocity/remainingCOM; goal active.

Velocity static selections integrated (2026-10-21): static AST proof traces CPU constants through reordered device upload returns and proves37 one-hot54body selections (`velocity-gather-map-v1`). Runtimev5 accepts singleton-leading3D/4D TILE inputs with unchanged reader_v3;111 normal/signedzero/subnormal cases pass (`velocity-static-gather-v1`). Fullstage80environments alloutputs exact, paired means11.7788→11.0771ms; assignments1514→1356 (`velocity-gather-stage-v1`). Wholeworld `batch16-velocity-gather-v1/audit.json` passes originalC64×16/24resets; every saved field bit-exact to COMworld, errors unchanged. Matched3NPU/9CPU `batch16-velocity-gather-timing-v1/audit.json`: median9.752165132s/105.0023237env-step/s, CPU{'serial': 7638.785581690761, 'parallel4': 10562.91278591801, 'parallel16': 9111.286535013322},ratio0.009940659913755858, speedupFALSE. Wholeworld increase~0.24%, no formal significance claim. Best experimental world `mujoco_batch16_world_velocity_gather_v1.py`; APIv11 unchanged, goalactive. Next target dominant contactsolver/repeatedNewton costs; sourceproofs immutable.

Cached shared search evaluated (2026-10-21): runtimev2 caches invariant padded matrices/friction/free for DDsearch and FP64finish once per solve, persistentfinishbuffers copied eachsetup. `cached-shared-search-phase-v3` passes160environments, search mean2.6364→2.5139ms. Phasev2 failed traceallocation for unprimed copycache; v3 warms secondprepare beforecapture, guards unchanged. `batch16-cached-shared-v1/audit.json` passes originalC64×16/24resets and every savedfield exact tovelocityworld; `batch16-cached-shared-fallback-v1/audit.json` passes22scenarios352environments. Matched3NPU/9CPU `batch16-cached-shared-timing-v1/audit.json`: median9.792360429s/104.5713143env-step/s,CPU{'serial': 7626.488950010696, 'parallel4': 10822.14561444227, 'parallel16': 8986.704250046761},ratio0.009662715510325912. About0.4% slower than velocityworld9.752165s, notadopted. Suspect per-solve eager preparation offsets trace savings; measure setupcost and consider persistent preparationtrace next. Best world remainsvelocity_gather_v1, APIv11 unchanged, goalactive.

Search preparation trace (2026-10-21): component `cached-shared-preparation-trace-v2` passes160environments with deliberately stale differentfixture buffers overwritten before exactraw comparison. Eager preparation1.29156ms versus trace0.191375ms. Runtime `mujoco_search_preparation_trace_runtime_v1.py` holds fixedaddresses and captures after persistentbuffers/copycaches are warmed; world registers trace for cleanup. `batch16-preparation-trace-v1/audit.json` passes originalC64×16/24resets, every savedfield exact tovelocityworld,64preparation replays. Wholeworld matched timing running; newpreptrace mixedfallback scripts prepared butpending. No throughput claim, noAPIchange; goalactive.

Preparation trace matched timing/fallback complete (2026-10-21): `batch16-preparation-trace-timing-v1/audit.json` passes3NPU/9CPU,median9.697344602000001s/105.5959174env-step/s,CPU{'serial': 7648.595612154565, 'parallel4': 10585.87964400679, 'parallel16': 9104.968442570607},ratio0.009975167014282412. About0.56% faster than velocityworld9.752165s, no formal significance claim. `batch16-preparation-trace-fallback-v1/audit.json` passes22scenarios352environments; native asserts21preparation trace replays and1capture, covering allforcedlanes,alternating/all,65/80overflow,recovery. Best experimental world preparation_trace_v1, APIv11unchanged,goalactive. Direction stage profile underway toidentify larger bottleneck.

Direction component profile `dd-direction-stage-profile-v1/native.json` passes160normalSPD cases with existing factor residual/direction assertions. Means seconds{'dd': 0.0018897172616561876, 'fp64': 0.0026657967362552883, 'factor': 0.0011683268006891013, 'solve': 0.0007664982753340155, 'pack': 4.861117340624332e-05, 'guard': 5.235141143202782e-05}. Separate phase timings include extra synchronization/dispatch and are not additive world throughput; exception/replay path not represented. All jobs terminal.

Triangular vector DMA candidate (2026-10-21): reader_v10 replaces128 scalar vector loads/stores per108pivot with two256B localNoC reads, barrier beforeCBpush; allother data/arithmetic/order unchanged. Profilev2 numerical checks pass160cases; paired `dd-triangular-dma-native-v1` verifies triangularhi/lo and direction bit-exact tooriginalv9, meanfullDD0.0018677583721000701→0.0017425089114112779s (~6.7%). `dd-triangular-dma-adversarial-v1` passes48extreme/rank/nonfinite/recovery cases with original assertions. Worldcandidate `mujoco_batch16_world_triangular_dma_v1.py` native running; fullaudit/timing/fallback pending. NoCPUaccelerationclaim orAPIchange; goalactive.

Triangular DMA whole-world validation complete (2026-10-21): `batch16-triangular-dma-v1/audit.json` passes originalC64×16/24resets, every savedfield exact topreparationworld, errors unchanged. `batch16-triangular-dma-timing-v1/audit.json` passes3NPU/9CPU:median9.631597212s/106.3167383env-step/s,CPU{'serial': 7669.938632027047, 'parallel4': 11030.7984956964, 'parallel16': 9150.936193944584},ratio0.009638172460569876;~0.68% measured gain, CPUaccelerationFALSE. `batch16-triangular-dma-fallback-v1/audit.json` passes22scenarios352environments,21preparation replays, includingforcedlanes/all/alternating,65/80overflow,recovery. Best experimentalworld triangular_dma_v1;APIv11unchanged;goalactive. Alljobsterminal. Next inspect contiguous active writerfeedback copying with strictalignment/inactive/pivot preservation, or remaining factor bottleneck.

Triangular feedback DMA candidate (2026-10-21): writer_v10 copies onlyactiveprefix/suffix withtwo localNoCreads, preservespivot/inactivevalues andbarrier beforeCBpop/semaphore; runtimev11 keepsreader_v10/compute_v8. Paired `dd-triangular-feedback-native-v2` passes160normalcases withtriangularhi/lo anddirection bitexact toreaderDMA_v10. FullDDmean0.0017403106874553486→0.00169977652549278s (~2.3%). v1priorrun omittedexplicitbaselinewrapperhash; v2includesit. `dd-triangular-feedback-adversarial-v1` passes48exception/recoverycases. Wholeworld `mujoco_batch16_world_triangular_feedback_v1.py` native running, audit/timing/fallback pending. Best throughput remainstriangular_dma_v1;APIv11unchanged;goalactive.

Triangular feedback DMA full validation (2026-10-21): `batch16-triangular-feedback-v1/audit.json` passes originalC64×16/24resets, every savedfield bitexact totriangular_dma_v1, errors unchanged. `batch16-triangular-feedback-timing-v1/audit.json` passes3NPU/9CPU:median9.596972882000001s/106.7003119env-step/s,CPU{'serial': 7638.994431717636, 'parallel4': 10791.430668230047, 'parallel16': 8948.30728043281},ratio0.009887503816747785;~0.36% measured gain, no formal significance claim, CPUaccelerationFALSE. `batch16-triangular-feedback-fallback-v1/audit.json` passes22scenarios352environments includingforcedlanes,alternating/all,65/80overflow,recovery. Best experimentalworld triangular_feedback_v1;APIv11unchanged;goalactive. Alljobs terminal. Next inspect factorwriter_v27 lane0 scalarcolumncopy foranalogousDMA, preservingrank/uncertain/peerbarriers.

Factor column DMA candidate (2026-10-21): factor_column_dma runtimev1 retainsfactorreader/compute_v28, writer replaceslane0 scalar64hi/lo columncopy withtwo256B localNoCreads andbarrier beforepeerbroadcast. `dd-factor-column-dma-native-v1` passes160environments, factorhi/lo/status, triangularhi/lo anddirection bitexact tooriginalfactor writer_v27; pairedfullDD0.0016956218431005254→0.0016316938388627022s (~3.8%). `dd-factor-column-dma-adversarial-v1` passes48extreme/rank/nonfinite/recoverycases. Wholeworld factor_dma_v1 native running; originalCaudit/timing/mixedfallback pending. NoCPUaccelerationclaim/APIchange;goalactive.

Factor column DMA full validation (2026-10-21): `batch16-factor-dma-v1/audit.json` passes originalC64×16/24resets, every savedfield bitexact totriangular_feedback_v1, errors unchanged. `batch16-factor-dma-timing-v1/audit.json` passes3NPU/9CPU:median9.473305219s/108.0932131env-step/s,CPU{'serial': 7668.252180148122, 'parallel4': 10627.80785853325, 'parallel16': 8931.847898410766},ratio0.010170791056827238;~1.3% measured gain, CPUaccelerationFALSE. `batch16-factor-dma-fallback-v1/audit.json` passes22scenarios352environments includingforcedlanes,alternating/all,65/80overflow,recovery. Best experimentalworld factor_dma_v1;APIv11unchanged;goalactive. Alljobs terminal. Next refreshwholeworlddetailprofile usingnewauditedstate beforeselecting furtherbottleneck.

Latest detailed profile (2026-10-21): `batch16-factor-dma-detail-profile-v1/native.json` passes exactaudited64x16 trajectory. Diagnostic total9.721525135s; phases{'dynamics/read_velocity': 0.01517, 'dynamics/fk': 0.18928, 'dynamics/com_pos': 0.764802, 'dynamics/crb': 0.070527, 'dynamics/factor_m': 0.52164, 'dynamics/transmission': 0.072269, 'dynamics/fwd_velocity': 0.709053, 'dynamics/actuation': 0.050494, 'dynamics/fwd_acceleration': 0.223149, 'dynamics/mass': 0.078122, 'collision': 1.603535, 'contact_solver': 4.733945, 'implicit': 0.595373, 'integrator': 0.049328}; nested{'collision/broadphase': 0.180232, 'collision/scheduled_narrowphase': 0.89179, 'collision/assemble': 0.417168, 'solver/contacts': 0.312631, 'solver/material_gather': 0.028019, 'solver/constraints': 1.02892, 'solver/setup': 0.04205, 'solver/iteration': 2.966389, 'solver/force_expand': 0.058432}. Nestedtimes overlap and synchronizationadds overhead; notmatchedthroughput. `factor-m-inventory-v1/reference.json` inventories54sqrt/54divide/53multiply-subtract,108slice,215reshape; validatedqLD is upperCholesky, float64NumPymaxdifference1.44961e-7, no replacementparityclaim. Next investigate fusedpersistentFP32 massfactor, preservingoriginalsqrt/divide behavior; broadenfixtures beyondsame-summary referencebatches. Bestthroughput unchanged108.093213envstep/s;CPUaccelerationfalse,APIv11unchanged,goalactive. Alljobs terminal.

Mass factor fusion preparation (2026-10-21): `factor-m-fixtures-v1/reference.json` contains192distinct physical qM matrices from original-C forward at auditedstates steps0/7/15/31/47/63 and additional integratedposition perturbations. Offlinefixturegeneration only; no runtimeCPUphysics. `mass-column-probe-v2/native.json` passes7tiles/7168values with fused sqrt_tile<false> then div_binary_tile exactlymatching separate TTNNsqrt(false)/divide in FP32destacc/mathapproxfalse. Six tiles sample physicalfirstcolumns; seventh randomnumerators/loguniform positive diagonals. v1missingcommonheader compilefailure retained. Full54pivot massfactor NOTimplemented; next build persistentfactor preserving separate multiply/subtract andpivotmask, compare originalNPUgraph acrossallfixtures beforefullworldvalidation. Bestworld/throughput/API unchanged;goalactive. Alljobs terminal.

Fused mass-factor implemented (2026-10-21): runtimev2/kernelreader-compute-writer_v2 run54FP32pivots inone program/onecore perenv, L1resident4matrixtiles/4upperfactortiles/vector, semaphorefeedback. Uses proven sqrt/divide APIs, separate SFPUmultiply then subtract andoriginalpivotmask; outputupperCholesky. `mass-factor-native-v2/native.json` passes192distinctphysicalmatrices×3 alternatingpairedrepeats bitexact tooriginalgeneratedNPUgraph. Mean0.008266109158284962→0.005844354034504957s (~29% stage reduction). v1compilefailedmisleading-indentation; preserved,v2bracesfix. World `mujoco_batch16_world_mass_fused_v1.py` swapsfactor_m modulemain preservingProgramslots/capture. Nativewholeworldrunning; originalCaudit/throughput pending, edgecasesbeyondphysicalfixtures notyetbroadened. Contactsolverunchanged;existingfactor_dma fallback22scenarios proofstillapplies. NoCPUaccelerationclaim/APIchange;goalactive.

Mass fusion v1 validated, broadcast v2 candidate (2026-10-21): originalC `batch16-mass-fused-v1/audit.json` passes64×16/24resets, allsavedfields bitexact tofactor_dma_v1. `mass-factor-edges-v1` passes48scaled/zero/negative/nonfinite/asymmetric/denseSPD/recovery inputs, bitexact. Matched3NPU/9CPU `batch16-mass-fused-timing-v1/audit.json`:median9.414323171000001s/108.7704322env-step/s,CPU{'serial': 7628.537428793115, 'parallel4': 11773.327572374346, 'parallel16': 8938.473831011726},ratio0.009238716200854752,~0.6%gain, CPUaccelerationFALSE. Newruntimev3 readerwritesonly32column/32row values andcompute useshardware unary_bcast COL/ROW insteadRISCexpansion. `mass-factor-native-v3`192physicalinputs and `mass-factor-edges-v2`48edge/recovery inputs allbitexact. Stage0.008242846143225001→0.0008052251230563141s (~90%reduction). Worldmass_fused_v2 native running; accuracy/timing pending. Solverunchanged fromfactor_dma22scenario proof, no repeatidenticalstandalone fallback solelyforfactor_m. APIv11unchanged,goalactive.

Broadcast mass-factor wholeworld complete (2026-10-21): `batch16-mass-fused-v2/audit.json` passes originalC64×16/24resets, every savedfield exact tomass_fused_v1, unchangederrors. `batch16-mass-fused-timing-v2/audit.json` passes3NPU/9CPU,median9.092086114s/112.6254181env-step/s,CPU{'serial': 7664.79217088187, 'parallel4': 10505.267350282576, 'parallel16': 9002.118583554267},ratio0.010720852154040653. Wholeworld~3.4%faster thanv1/4.0%overfactor_dma;CPUaccelerationFALSE. Stage192physical and48edge/recovery proofs remainvalid. Contactsolver unchanged fromfactor_dma22scenariofallbackproof. Bestexperimentalworld mass_fused_v2,APIv11unchanged,goalactive. Alljobs terminal. Next targetcontactconstraint~1.029s/64steps; ancestry-transformed graph435assignments still82slice/63reshape/44add/40multiply/29typecast/21subtract/17where, investigatefusable portions withrealcontactfixtures.

Direct geometry body lookup validated (2026-10-21): `constraint-body-lookup-v2/native.json` passes96environments, every118geometry bothsides andnegative/out-of-range boundaryIDs, all3outputs bitexact. Replaces118mask/tree reduction; assignments435→394, stage16.05397→13.98774ms. v1outputs exact butNaNdiagnostic JSONserialization failed, preserved;v2report handlesbyte-identical nonfinite values. `batch16-body-lookup-v1/audit.json` passes originalC64×16/24resets, every savedfield exact tomass_fused_v2. Matched `batch16-body-lookup-timing-v1/audit.json`: median8.953959062000001s/114.362819env-step/s, CPU{'serial': 7654.112108942892, 'parallel4': 10637.559754596066, 'parallel16': 9337.041086938083}, ratio0.010750850917839498;~1.5%wholeworld improvement, CPUaccelerationFALSE. `batch16-body-lookup-fallback-v1/audit.json` passes22scenarios352environments includingeveryforcedlane,alternating/all,65/80overflow,recovery. Bestexperimentalworld body_lookup_v1;APIv11unchanged,goalactive,alljobs terminal. Next investigate remainingfixed108element inverse-weight maskedreductions and largercontactJacobian intermediates; ~93x CPUgap cannot beclosed bysmalllookup winsalone.

Direct geometry inverse-weight lookup validated (2026-10-21): `constraint-weight-lookup-v1/native.json` passes96environments/all118geometry/boundaryIDs, all3outputs bitexact. Replaces two108element maskedreductions with directuint32FP32bits at2*body+0, removes priorbodyindex graph; assignments435→301, stage13.98854→11.27512ms (~19%). `batch16-weight-lookup-v1/audit.json` passesoriginalC64×16/24resets, allsavedfields exact tobody_lookup_v1. `batch16-weight-lookup-timing-v1/audit.json`:median8.740711256s/117.152938env-step/s,CPU{'serial': 7520.034281956283, 'parallel4': 10676.633081218128, 'parallel16': 9002.439740292624},ratio0.010972835412468634;~2.4%wholeworldtime reduction, CPUaccelerationFALSE. `batch16-weight-lookup-fallback-v1/audit.json` passes22scenarios352environments. Bestexperimentalworld weight_lookup_v1;APIv11unchanged,goalactive,alljobs terminal. New `constraint-jacobian-reference-v1/reference.json` verifiesofflineFP32formula against995328contactJacobian values/96environments exactly. Next fuse targetttnn_reshape_157 toavoid165888x3/x1intermediates; no customJacobianNPUkernel yet.

Fused contact Jacobian (2026-10-21): runtime/reader/compute/writer v1 replaces ttnn_reshape_157, avoids165888x3/x1 intermediates; 64cores, tiled3072x64outputcropped54. Original separate FP32 cross products, per-side ancestry, subtraction, frameprojection and reductionorder retained. `constraint-jacobian-v1` passes96env; `constraint-jacobian-edges-v1` passes176env includingrandom, signedzero/subnormal, sparseNaN/inf/recovery, all3outputs bitexact. Stage11.3186→4.8940ms (~57% reduction). `batch16-jacobian-v1/audit.json` passes originalC64×16/24resets; every savedfield bitexact toweight_lookup_v1. New broadcast runtimev2/reader-computev2 (writerv1) reduces expandedinput writes usingROW/COL hardwarebroadcast; `constraint-jacobian-v2`96env andedges-v2 176env pass bitexact, pairedstage4.8246→4.0305ms. Wholeworldv2native running; v2accuracy/timing/mixedfallback pending. v1matchedtiming/fallback notrun, superseded byfasterv2candidate. Bestmatchedthroughput still117.15294env/s; CPUaccelerationFALSE, APIv11unchanged,goalactive.

Broadcast Jacobian wholeworld validated (2026-10-21): `batch16-jacobian-v2/audit.json` passesoriginalC64×16/24resets, allsavedfields exact toweight_lookup_v1, errorsunchanged. `batch16-jacobian-timing-v2/audit.json` passes3NPU/9CPU:median8.317064411s/123.120364env-step/s,CPU{'serial': 7669.367687147437, 'parallel4': 10725.962019284692, 'parallel16': 8933.517002022665},ratio0.011478724617514568;~4.8%wholeworldtime reduction, CPUaccelerationFALSE. `batch16-jacobian-fallback-v2/audit.json` passes22scenarios352environments,forcedlanes,alternating/all,65/80overflow,recovery. Bestexperimentalworld jacobian_v2;APIv11unchanged,goalactive. New detailedprofile `mujoco_batch16_jacobian_detail_profile_v1` running torefreshbottlenecks,checksall64statesexact. Profilediagnostic isnotmatchedthroughput. v1Jacobiantiming/fallback notrun,supersededbyvalidatedv2.

Jacobian detailed profile and COM inertia fusion (2026-10-21): `batch16-jacobian-detail-profile-v1/native.json` passes64x16 exacttrajectory. Diagnostic total8.446171297000001s, phases{'dynamics/read_velocity': 0.016613, 'dynamics/fk': 0.190154, 'dynamics/com_pos': 0.767286, 'dynamics/crb': 0.072613, 'dynamics/factor_m': 0.051704, 'dynamics/transmission': 0.066943, 'dynamics/fwd_velocity': 0.70185, 'dynamics/actuation': 0.041619, 'dynamics/fwd_acceleration': 0.221012, 'dynamics/mass': 0.076911, 'collision': 1.602722, 'contact_solver': 3.950212, 'implicit': 0.594575, 'integrator': 0.048602};notmatchedthroughput. COMstage~.7673s/64steps targeted. New inertia reader/compute/writer/runtime/transform v1 fuses rotation andparallel-axis spatialinertia block, targetttnn_concat_11, retains original separateFP32rounding and existingoffset/skew inputs; assignments669→476. `com-inertia-stage-v1/native.json` passes80env×4repeats all3outputs exacthistoricalfixtures, mean{'baseline': 0.011886689555831253, 'candidate': 0.004764791356865317},~60%stage reduction. `com-inertia-edges-v1/native.json` passes176env includingrandomI/mass/position/rotation, signedzero/subnormal, sparseNaN/inf, mixedzero/negative/tinymass andnormalrecovery, bitexactbaseline. Wholeworldcom_inertia_v1 native running; originalCaudit/wholethroughput pending. Solverunchanged fromjacobian_v2 fallback22scenario proof. Bestmatched123.120364env/s unchanged,CPUaccelerationFALSE,APIv11unchanged,goalactive.

COM inertia wholeworld validated (2026-10-21): `batch16-com-inertia-v1/audit.json` passesoriginalC64×16/24resets, allsavedfields exactjacobian_v2. `batch16-com-inertia-timing-v1/audit.json` passes3NPU/9CPU:median7.859368267000001s/130.290370env-step/s,CPU{'serial': 7654.362421099053, 'parallel4': 10768.131856784099, 'parallel16': 9066.904814588437},ratio0.012099626174700027;~5.5%time reduction, CPUaccelerationFALSE. Solverunchangedfromjacobian_v2 mixed22scenario proof. Bestexperimentalworld com_inertia_v1,APIv11unchanged,goalactive,alljobs terminal. Nextvelocitybodyforce fusion: `velocity-body-force-fixtures-v1/native.json` exports80environmentsI/v/acc/bodyforce fromretainedintermediates whilecheckingoriginal6outputs exact. `velocity-body-force-reference-v1/reference.json` offlineFP32formula matchesall25920bodyforcevalues; targetttnn_add_297 shape54x16x6, exactdotorder(p0+p2)+p1 andcrossproducts. No nativebodyforcekernel yet.

Velocity body-force fusion (2026-10-21): new reader/compute/writer/runtime/transform v1 replaces ttnn_add_297, preserves separateFP32spatialinertia products andcrossforces, originalangular dotorder(p0+p2)+p1;16cores,54bodies/env. ASTassignments1356→1116. `velocity-body-force-stage-v1/native.json` passes80env×4pairedrepeats all6outputs exact tovalidateddynamicsfixtures, mean{'baseline': 0.011074783210642637, 'candidate': 0.008651097456458956} (~22%stage reduction). `velocity-body-force-edges-v1/native.json` passes176env×4 all6outputs bitexactincludingrandom, signedzero/subnormal, sparseNaN/inf, scaledinputs andrecovery. Worldbody_force_v1 native running; originalCaudit andmatchedthroughput pending. Solverunchangedfromjacobian_v2 22scenariofallbackproof. Bestmatched130.29037env/s unchanged,CPUaccelerationFALSE,APIv11unchanged,goalactive.

User pause checkpoint (2026-10-21T04:43:40.648826+00:00): goal paused; body-force wholeworld accuracy PASS, all fields exact COM-inertia, timing v1 interrupted with preserved KeyboardInterrupt artifact and no completed trials. Implicit sparse assembly stage PASS240env, physical9.213775→6.166196ms, not integrated. Latest matched130.29037env/s vsCPU10768.13186; accelerationFALSE. Resume instructions: outputs/tt_isaac/RESUME_NPU.md.
