# Tenstorrent physics prototype

Acceptance: FP32 vertical position/velocity integration and plane contact run on
one real Tenstorrent chip with no CPU fallback. Compare complete rollouts against
an independent CPU reference; check free fall against its analytic solution,
ground penetration, finite state, and energy. Serve live progress and actual
trajectory playback through FastAPI on port 8010. Preserve existing port 8000.

Initial scope: independent fixed-orientation unit cubes, one vertical degree of freedom,
static horizontal ground, discrete semi-implicit Euler and restitution. No box-box
collision, angular dynamics, friction, joints, or claim of GPU speedup.

Feature / workflow mapping:
- Scoping: IsaacSim/skills/isaac-sim-workflow.
- Integration: IsaacSim/skills/isaac-sim-orchestrator, standalone library route.
- USD physics authoring: IsaacSim/skills/physics-simulation.
- Delivery: IsaacSim/skills/isaac-sim-validator, applicable standalone checks.
- Dashboard: local FastAPI, because execution requires this machine's PCIe device.
- TT-NN physics kernels have no existing skill; use short measured iterations.

Foundation observations:
- TT-NN 0.79.0 installed; real Blackhole device 0 is accessible.
- FP32 add, multiply, less-equal and where checked on silicon.
- Only tt-smi had open device descriptors at preflight; no compute worker.
- Existing web service owns port 8000.
- Isaac Sim checkout exists, compiled Python runtime is absent.
- Install dashboard/OpenUSD dependencies in workspace virtual environment.

## Completed integration and evidence

- Direct TT-NN run `6791c22f8849445f`: 1,024 environments, 360 steps, 61
  checkpoints; FP32 position/velocity exactly matched the CPU oracle, zero
  penetration, 4,320 real device operation calls. Scene data is read from USD.
- Four hardware verification cases passed, comparing every step: analytic free
  fall, completely inelastic settling, restitution energy, stationary state for
  a 1,025-body non-tile-aligned batch.
- Official source build completed for native registration and manager bindings.
  Uses the checkout's standalone build helper and pinned dependencies, without
  upstream source edits. Warp was required by the compiled registration import.
- Real `PhysicsManager` registered `tenstorrent`, initialized an OpenUSD StageCache
  stage, dispatched 360 NPU steps, emitted 360 pre/post events, and published NPU
  transforms. All 37 bodies matched the CPU reference at every step. Teardown
  removed the engine and invalidated the manager.
- Native dashboard run `1edc28bd80244703`: 1,024 environments × 360 steps;
  position/velocity matched, native USD publication and artifacts completed.
- HTTP/USD contract tests passed (3). Live duplicate-run request returned 409;
  cooperative cancellation completed, then a new native run passed.
- Chromium desktop/mobile checks: page loads, no JS exceptions, no mobile
  horizontal overflow. Screenshots in outputs/tt_isaac.
- Dashboard runs detached on port 8010 with a PID record and start/stop helper.

Runtime distinction: the native standalone manager is integrated. Full Isaac Sim
Kit/RTX, general tensor entity factories and arbitrary scene support are not.

## Second increment: xyz translation and plane friction

Scope extends to xyz translation of independent fixed-orientation cubes. Reuse
the verified vertical contact step and limit the tangential friction impulse by
mu times the normal impulse. Keep six state components on the NPU. Preserve old
drop configurations, NPZ height/vertical-velocity keys, and past run playback.

Acceptance and evidence:
- Real FP32 sqrt/reciprocal and all required pointwise operations execute on chip
  0. First 37-body sliding run settled with max position error 3.81e-6 m.
- Four new hardware cases passed with every-step xyz checks: free-flight momentum,
  analytic sliding speed/stopping distance and energy monotonicity, frictionless
  1,025-body motion, and low/zero-speed stopping without reversal or NaNs.
- The original four vertical hardware cases still pass after the state extension.
- Native manager verification passes for projectile mode, including pre/post
  events and publication of every xyz position/velocity component to USD.
- Run 1ce9ccda66104e51: direct TT-NN sliding, 1,024 × 360, position error
  3.0517578125e-5 m, velocity error 1.9073486328125e-6 m/s.
- Run 19c7c3bb222e403b: native manager projectile, 1,024 × 360, position error 0 m,
  velocity error 2.9802322387695312e-8 m/s. No host physics fallback.
- Four HTTP/USD contract tests pass, including xyz material/velocity roundtrip,
  recorded xyz transform samples and ground coverage for selected world-space lanes.
- Browser controls now select drop, sliding or projectile, mu, initial speed,
  1/16/64 display environments, and height or horizontal-speed plots.

The displayed cube origins are rearranged onto independent environment tiles;
their NPU-computed world displacements and physical sizes are preserved. USD
exports retain actual world positions and a ground sized to cover the recording.
Rotation, body-body contacts, joints and general tensor entity factories remain
outside this increment. cuRobo is optional motion planning, not a dependency of
the physical solver; no cuRobo installation or port is required for this scope.

## Distillation review

Reusable lessons for a future skill proposal: mask TT devices before import;
measure actual FP32 pointwise support; distinguish USD recorded-state playback,
native manager registration and full Kit integration; build only the owning
standalone target. No skill-library edits were made. A new reusable TT backend
skill remains a proposal until the prototype has broader validation.

## Active goal: pair contacts and a prismatic joint

The user explicitly requested a persistent goal and continued execution.
Acceptance: preserve existing tests; run pair AABB contact impulses with mass
ratio and restitution on chip 0; run an anchored prismatic mass/spring/damper
with travel limits on chip 0; verify analytic collision/joint results and
conservation/constraint invariants; integrate both into the native manager, USD
and FastAPI dashboard. Report timing with its actual scope and supported limits.

Scope choices: one pair per independent environment, fixed orientations,
frictionless normal impulses between bodies; existing Coulomb friction against
the plane remains available. The joint is a world-anchored X-axis slider with
one generalized coordinate, spring, damping, force and hard limits. Arbitrary
collision broadphase, angular dynamics, multi-contact stacking and general
revolute articulations are not claimed.

Foundation: first 37-environment runs passed. Pair state matched the CPU oracle;
slider maximum position difference was 1.21e-6 m over 120 steps. The new solvers
retain state and compute all updates/contacts/forces on real TT-NN tensors.

### Goal evidence

- All seven new physical cases passed: elastic conservation and velocity exchange,
  unequal mass/restitution closed form, coincident centers, y/z normal and separating
  contact, spring analytic response, critically damped response, and forced limits.
- All eight previous hardware physics cases still pass. Six HTTP/USD contracts pass.
- Native verification passes for both models, with 360 pre/post callbacks,
  37 environments, every-step reference comparison, all body position/velocity
  publication, and clean teardown. Per-model native reports are persisted.
- Native API run 2eb661874c6e4082: 1,024 environments, 2,048 cubes, 360 steps,
  1,024 real NPU contact events, zero position/velocity difference and penetration.
- Native API run 957997999040456d: 1,024 prismatic joints, 360 steps,
  max position error 7.76e-6 m and velocity error 1.16e-6 m/s.
- Browser-started native runs ce53a4f5c2194805 (collision) and b1208f982d0b46ea
  (prismatic) passed. Both desktop/mobile screens were inspected; no JS errors or
  horizontal overflow. Artifact downloads and persistent 422 validation feedback
  passed. The goal and stage status appear in the dashboard.
- Solver-only benchmark, 1,024 environments × 120 steps after 30 warmup steps:
  pair NPU 0.5744 s vs NumPy 0.04064 s; slider NPU 0.09476 s vs NumPy 0.003274 s.
  Synchronization and Python dispatch are included; uploads, validation and IO are
  excluded. Joint reference is FP64. No GPU comparison or speedup claim.
- Supported limits and future optimization directions are documented in README.

### Distillation for this increment

Preserve independent environment/body axes in USD, stored arrays and UI grouping;
disable joints as well as bodies for recorded playback; cap friction and contact
impulses by their physical bounds; publish authored anchors; distinguish warm
solver timing from verification-loop timing. These lessons are recorded as
project evidence. No canonical skill files were changed without authorization.

## Goal: audit fallback and reduce NPU dispatch costs

The user asked to continue after questioning whether the observed slowdown came
from NPU compute or CPU fallback. The registered goal covers runtime auditing,
buffer reuse, trace replay, matched measurements, physical regressions, native
manager callbacks and dashboard integration.

Implemented a fixed-address operation plan for the two coupled solvers. All
intermediate outputs remain resident and state is committed with device copies.
The trace mode captures the same plan for one step and six steps, restores every
initial state component after capture, then replays on the NPU. Direct workers
batch to sample boundaries; native manager workers preserve per-step callbacks.
Trace allocation tracking is required. A 16 MiB trial reservation was too small
for the friction-enabled pair traces (approximately 17.77 MiB required); the run
failed cleanly. Reservation now scales conservatively with captured step count,
112 MiB by default, and allocation tracking passed. No unsafe-buffer override or
CPU fallback was introduced.

Runtime audit evidence: `fallback-audit.json` contains six passed combinations
of collision/prismatic and eager/reuse/trace, each 37 environments × 360 steps.
During stepping, host-transfer and Python golden/fallback entrypoints are blocked;
the math operations must return device tensors. An intentional readback verifies
the guard rejects it. Actual step paths attempted neither blocked action. Trace
also advances while Python equation rebuilding is forbidden. This is a scoped
execution-path audit, not a CPU-instruction/firmware audit. CPU validation and USD
publication occur outside the guard.

Matched benchmark evidence: `optimization-benchmark.json` has 16 model/size/mode
cases, three warm 240-step trials each, initial-state preservation and final-state
comparison after every trial. The two sizes are 1,024 and 8,192 environments.
Separate CPU controls contain nine warm trials per model/size without opening a
device; paired CPU times are retained because host/runtime effects caused visible
variation. NPU timings exclude preparation, capture, snapshots, CPU comparison,
USD and web IO, and include submission and final synchronization.

- Collision 1,024: eager 1,204.44 ms → reuse 892.37 ms → trace 158.05 ms,
  7.62× improvement over eager. Independent NumPy control: 80.04 ms.
- Collision 8,192: eager 1,218.59 ms → trace 159.02 ms, 7.66× improvement;
  NumPy 541.47 ms. Trace is approximately 3.4× faster for this tested workload.
- Prismatic 1,024: eager 203.79 ms → trace 29.63 ms, 6.88× improvement;
  NumPy 6.25 ms. At 8,192: 204.12 ms → 29.77 ms, NumPy 18.45 ms.
- NumPy remains faster for the smaller collision case and both tested slider
  sizes. Slider reference uses FP64 while the NPU uses FP32. No GPU comparison.
- At 1,024 collision environments, eager submission takes approximately 1,204 ms;
  trace submission is approximately 0.095 ms followed by 158 ms waiting for device
  completion. These overlap with device execution and do not isolate silicon
  arithmetic. Similar one-step/six-step trace totals suggest remaining device
  command/kernel/memory overhead. Custom fused kernels remain future work.

Validation and integration:

- All seven conservation/contact/joint cases pass in both reuse and trace modes,
  checked every step; all eight original vertical/spatial hardware cases pass.
- Native trace verification passes for both scenarios with 360 pre/post callbacks,
  USD pose/velocity publication and clean teardown. Six-step manager API calls are
  separately verified to retain all 360 per-step pre/post callbacks.
- Six HTTP/USD contract tests pass, including invalid mode/batch rejection and
  unsupported scenario/mode combinations. Compilation checks pass.
- Browser-driven runs: `4b51aeb99405429e` (direct reuse pair, 73 steps),
  `fda33a27f2924f41` (direct trace pair, 360), `9dcf80704d00470e` (native trace pair
  with plane friction, 73), and `24aeb46431814c58` (native trace slider, 361).
  All use 1,024 environments and pass numerical checks. Direct 360-step replay
  uses 60 trace calls; native replay uses one call per physics step.
- Partial sample chunks, artifact downloads, persistent HTTP 422 feedback,
  cancellation and desktop/mobile layouts passed. No browser JS errors or page
  horizontal overflow. Evidence: `optimized-web-verification.json` and screenshots.
- Maximum-size direct trace run `d53d9ad0823548c8` passed: 8,192 environments,
  16,384 bodies, 240 steps, 41 all-body checkpoints, 40 trace replays and 8,192
  collision events. Position/velocity difference, floor penetration and pair
  penetration were all zero at those checkpoints.
- Dashboard/API v0.4 exposes eager/reuse/trace choice, logical operation counts,
  actual host dispatch/replay counts, preparation time, audit scope, repeated
  measurements and optimized invariant results. Port 8010 remains the owned
  service; the separate application on port 8000 and upstream Isaac source are
  unchanged.

Reusable lessons: warm exact preallocated-output variants before capture; restore
initial conditions after capture; enforce trace allocation tracking; retain all
referenced scratch; distinguish logical operations from host dispatch; preserve
native callback semantics; measure NumPy independently as well as paired when
runtime host effects are visible. These are project notes, with no skill-library
changes.

## Goal: fused prismatic SFPU integrator (v0.5)

On the user's request to continue, the next registered goal targets the remaining
small-operation device overhead. Scope: a real Blackhole SFPU kernel for the
existing anchored prismatic model, preserving its accuracy, native manager
callbacks, diagnostics, USD publication and web contracts. Collision retains its
validated trace implementation.

Local primary references: the installed TT-NN 0.79 APIs and official source in
`/workspace/repos/tt-metal`, particularly `custom_sfpi_add`, `sfpu_eltwise_chain`,
generic-op tests and the FP32 unary/binary program factories. No external package
or full TT-NN rebuild was needed. The source repository's newer
`prepare_generic_op` is absent from the installed runtime; initialization instead
warms the exact programs then restores q/velocity/world-X from device copies.
Initial-state equality is checked before numerical and benchmark rollouts.

Implementation: three custom kernels via `generic_op` (reader, SFPU compute,
writer); one core per 1,024-element tile, up to eight cores at the configured
maximum. Force, damping, semi-implicit integration, velocity stopping and limits
are computed in registers. Six-step variants retain q/velocity in registers
between steps. The native manager always advances one step per callback; its
six-step API still produces six pre/post callback pairs. State addresses stay
fixed; q/velocity are committed in place, with no per-equation intermediates.

Two low-level issues were resolved before publishing the mode: vector constants
initially exceeded SFPU live-register capacity, and default unpacking lost input
precision (approximately 0.004 m after 120 steps). Constants are loaded as needed
and the three inputs explicitly use `UnpackToDestFp32` with FP32 accumulation and
packing. The configuration table requires all 64 CB slots. Subsequent runs meet
the existing 1e-3 tolerances; no tolerances were relaxed. Fusion may alter FP32
rounding and does not promise bitwise equality with the FP64 oracle.

Validation evidence:

- `fused-verification.json`: all three analytic joint cases pass at every step;
  thirteen numerical/audit cases pass with random states, both force directions,
  non-aligned and maximum batch sizes (1/37/1,025/8,192), stiff stable parameters,
  single/full/remainder stepping and temporal chunk-size bounds 1/32.
- Every numerical case asserts exact initial-state preservation, finite state,
  joint limits and reference accuracy. Host-transfer and Python fallback paths
  are blocked during stepping, per-equation math must not execute, and the Python
  equation builder is patched to raise. A deliberate readback checks the guard.
- `native-integration-prismatic-fused-batch6.json`: 360 steps, 360 pre and 360 post
  callbacks, publication of all xyz/velocity components to USD and clean teardown.
- Six HTTP/USD contract tests pass, including rejection of fused collision before
  a worker launches. Python compilation checks pass. Upstream Isaac files remain
  unchanged.

Matched benchmark evidence in `fused-benchmark.json`: 1,920 steps, 60 warmup,
five NPU trials per model size and mode, CPU controls of nine trials with no
device open. Same initial states/parameters, reference checks after every trial.
Timing includes submission and final synchronize, excludes prepare/compile,
snapshots, CPU validation, USD, web and native callbacks. Raw 240-step exploratory
results remain in `fused-benchmark-240.json`; longer trials address the very short
initial measurements.

| Environments | Eager | Trace, six-step | Fused, one-step | Fused, six-step | NumPy control |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1,646.12 ms | 236.33 ms | 16.50 ms | 2.651 ms | 50.00 ms |
| 8,192 | 1,688.04 ms | 237.61 ms | 20.73 ms | 3.425 ms | 146.93 ms |

Kernel fusion alone (one-step variant) improves the prior trace loop by about
11–14×. Six-step register fusion yields 69–89× over trace, approximately another
factor of six. Six-step trial ranges were 2.606–2.667 ms and 3.376–3.460 ms.
NumPy reference is FP64, device is FP32. These are independent, simple sliders on
one chip, not a full robot/Isaac application or a GPU comparison. Full verified
web run time still includes host comparison, snapshots and progress IO.

Browser evidence `fused-web-verification.json`:

- `c5e9a15d2eeb485d`: existing collision trace remains executable from the UI.
- `be748d98785249fb`: 1,024 direct fused sliders × 361 steps, 61 programs.
- `495b30eefac54e2f`: 1,024 native fused sliders × 361 steps, 361 programs.
- `6cec7ea35e174f39`: 8,192 direct fused sliders × 361 steps, 61 programs;
  sampled position error about 1.52e-5 m and velocity error 1.47e-6 m/s.
- Artifacts, partial chunks, API 422 feedback and its persistence passed. Desktop
  and mobile screenshots have no page overflow or JS errors. Fused mode is only
  offered for the slider, and becomes its default. API/dashboard v0.5 shows
  accurate benchmark step/trial counts and distinguishes logical operations
  from actual fused program launches. The owned service remains port 8010.

Distillation: inspect installed API capabilities rather than assuming newer
source bindings; budget SFPU live vector registers; explicitly configure FP32
unpacking as well as accumulation/packing; fuse independent time steps only when
no intermediate callback/input is required; retain one-step native semantics;
lengthen sub-millisecond experiments before reporting speedups. Project notes
only; no canonical skill files were modified.


## Active goal: actual Decentralized-Pinch-Lift-Move task

User correction: success means running the real decPLM workload, not more isolated
slider/collision demos. Target contract: two original Go2+D1 articulated floating
robots, 36 actuators/54 generalized velocities, payload contact/friction, original
high/low checkpoints, 52/45 observations, 200 Hz dynamics / 50 Hz control, measured
pinch/lift/move. Preserve source task and user changes; no pose-written payload
lift. Original Kit/Isaac Lab runtime is absent and the host has no NVIDIA GPU.
The existing project policy ports use NPU inference/training but CPU physics.
Existing standalone CPU PhysX evaluation is an independent reference, not NPU
physics or original Isaac Lab completion.

Feature → skill mapping: asset/joint structure → physics-simulation and local USD
source; orchestration/lifecycle → isaac-sim-orchestrator; acceptance → isaac-sim-
workflow/validator. Missing reusable skill: Tenstorrent articulated physics backend
(status: draft, HIGH PRIORITY); project evidence will record the implementation
and limitations before any canonical skill proposal.

Foundation route: export the unchanged existing robot-conversion model and initial
state; test full MJX articulated/contact dynamics through JAX→TT PJRT rather than
replacing the task with independent primitives. Isolated environment .venv-mjx
pins MuJoCo/MJX 3.3.2 and JAX 0.7.1. Initial TT JAX arithmetic executes on physical
Blackhole chip 0. All later probes explicitly mask chip 0 and select platforms
before JAX import. An initial environment query without the mask attempted all
chips and failed during topology bringup; it was interrupted, with no board reset.
No subsequent probe may enumerate or open other devices.

Exported model: nq=57, nv=54, bodies=54, geoms=118, actuators=36; source geometry,
actuator and state hashes retained under outputs/tt_isaac/decplm. Any physics-model
change must be explicit and checked against this contract. MJX is a prospective
new NPU physics engine, not evidence that Isaac Kit/PhysX already runs on NPU.

Task integration evidence: MJX lacks cylinder–box/mesh collision support even in
the currently inspected upstream collision table. An explicit 64-sided convex
shape adapter covers 34 cylinders, maximum radial error 6.02272e-5 m. Body
mass/inertia/COM, joint frames/axes/limits, actuator parameters, materials, filters,
feet, pads and payload remain identical to the existing model. Original and
adapted model hashes and full changes are saved.

Whole-model JAX lowering succeeds (about 38.7 MB / 350k operations, 4429 candidate
contacts / 13323 constraint rows). Monolithic CPU LLVM compilation aborted with
section-memory allocation failure; TT monolithic compilation was stopped after
more than six minutes to partition the graph. Neither is a completed physics
step. Component CPU kinematics matches MuJoCo within 2.86e-7. CPU articulated
forces agree within 8.2e-6 and relative force-balance residual is at most 2.9e-6;
acceleration absolute error reaches 0.43 for high-acceleration random poses, so
relative and force-residual gates are recorded, not hidden.

TT kinematics first failed on jnp.insert's scatter-add; axis-angle quaternion
construction now uses identical concatenation. PJRT's shared temporary system
descriptor can collide across processes, so each probe gets its own TMPDIR.
The model then executes on TT, but initial pose errors (~6–8 mm) fail the gate.
Unchanged failures are retained as attempt reports. Primitive probes show sin,
cos, sqrt, reciprocal and multiplication at FP32 accuracy; default sum can lose
0.114 for a value near 296.8. Opt-in TT-only pairwise sum/dot and pure-array SPD
solve decompositions are being tested. No CPU physics fallback is enabled and
no tolerance was increased to label the TT pose result a pass.

The 8010 dashboard now focuses on actual decPLM status and diagnostic logs, with
explicit task_success=false/full_npu_task_ready=false. CPU/graph compilation or
prior primitive benchmark successes must not satisfy this goal. The other
project's port-8000 server and ongoing reference artifacts are left intact.

The generated full-model kinematics program runs successfully on installed
TT-NN 0.79: all three original/randomized joint configurations agree with the
MuJoCo kinematic reference within 4.05e-7 (all poses/quaternions/geom transforms).
The older PJRT-bundled runtime retains sub-tile precision differences; both old
failures and successful native-runtime evidence are preserved separately.
The execution path now exports JAX physics equations to TT-NN code, then uses
the installed native runtime. Only structural constant initialization may use
CPU-hoisted helpers. A runtime audit blocks dynamic host readback/fallback and
CPU-hoisted functions with live inputs.

Articulated-dynamics code generation has progressed past unsupported updates by
preserving normalized free-joint coordinates through concatenation, implementing
scatter-add/set using FP32 selectors, using a constant joint-motor transmission
Jacobian for the actual 36 hinge motors, and specializing zero passive stiffness
(no passive springs/tendons in this model; motor PD remains unchanged). Pure-array
Cholesky/triangular solve use contiguous slices, avoiding unsupported diagonal
gathers. These rewrites are guarded by the model contract, not removal of forces.
The resulting full free articulated dynamics program is exported; actual native
NPU execution/reference checks are in progress. Contact solve and full task remain
unverified, and the registered goal stays active.

Native-runtime kinematics was rerun with the live fallback/readback audit enabled:
all three cases pass, all outputs remain on device, maximum error 4.05e-7. All
four body/geometry output arrays are retained. The original 118-geom scene is
rendered directly from these NPU transforms without mj_step/mj_forward/host FK;
the web preview explicitly labels it as a kinematics frame, not a rollout.
Browser verification confirms the image loads and no JS errors occur.

First monolithic native articulated-dynamics execution FAILED: acceleration and
actuator force contain NaNs, bias is unphysical. No physics success is inferred.
The report writer now records non-finite errors as null and fails validation,
avoiding a second JSON serialization exception that had left a stale running
status. The failure is visible in the API. Diagnostic stage partitioning uses
JAX graph liveness to retain all actual MJX fields; it does not substitute host
physics. CPU stage verification is exact. Eight native stage programs have been
exported with the current FP32 gather/sum lowerings; device verification is in
progress. Empty static Data leaves are closed over rather than uploaded as
unsupported zero-sized device tensors. Stage-specific diagnostics are explicitly
separate from the chained NPU execution path.

The complete eight-stage articulated-dynamics chain now PASSES on chip 0 for
three inputs (nominal and two perturbed joint/nonzero-velocity configurations).
Every stage runs under the dynamic CPU readback/hoisting block. Force-balance
residuals are 9.88e-8, 3.26e-7 and 2.56e-7. For accelerations we retain both the
MJX FP32 error and the independent MuJoCo C error, using the existing relative
acceleration/force-balance gate. The mass matrix condition number is ~1.57e5;
near-zero arm-torque cancellation creates 0.00785 acceleration disagreement with
CPU MJX in the nominal pose, while native NPU differs from C by only 8.19e-5.
Perturbed high-acceleration pose has C absolute error up to 0.4005 with relative
tolerance still satisfied; this is recorded, not described as bit-exact.

Two correctness fixes unlocked this chain: emitted CPU constants' comparison
masks inherited int32 from their iota operands but the TT graph expected FP32
0/1 masks; the initializer now preserves this representation. FP32 one-hot
gathers used mask multiplication, so unlimited ±inf joint-force bounds produced
NaNs through 0*inf. Selection now uses where and preserves bool/int/float dtypes.
Neither fix changes the model's force limits or introduces runtime CPU physics.

Actual scene plane–sphere collision group (10 pairs) passes all three poses on
native NPU with zero reference error in distances, contact points and frames.
The box–box group (63 pairs/252 contact slots, including pads and payload) is
exported and being checked. Unsupported tuple-valued HLO arg reductions are
replaced by stable first-index comparison trees; 20 CPU reference fixtures cover
ties/NaNs/infinities. Full-window dynamic gathers are lowered as point selection
plus preserved full axes, with singleton output dimensions retained. Convex
contact coverage and the friction/constraint solver remain incomplete. These
are contact-geometry diagnostics, not a full physical step or lift success.

Contact-geometry verification now passes three complete shape groups: plane/sphere,
plane/box and box/box, 88 geometry pairs out of the 185 model groups. Static
pad/payload overlap fixtures ensure box contacts are actually active; their
maximum point error is 2.98e-8 m. Separated boxes can have tied separating axes,
so their unused manifold positions/frames differ; raw errors are retained.
Acceptance checks all distances and each active manifold as an unordered point
set per original geometry pair, with unchanged 1e-4 tolerance. Static fixtures
are explicitly not task trajectories.

Elliptic Newton Hessian/gradient native NPU verification PASSES. A 25 m/s²
tangential trial at the independent 8-step C reference pose activates four
friction-cone curvature blocks; relative force residual is 7.98e-8 and gradient
error zero. The algebra computes J.T diag(D*active) J plus contact-sized Hessian
blocks, avoiding the original dense 13323² matrix while keeping every row.
CPU independent-double Hessian error is 1.25e-7. This is still one Newton system,
not a full contact solve or a physical rollout.

Constraint export initially needed batched point scatter lowering (now covered
by CPU/JAX reference regression tests). First native constraint initialization
failed on an 80 GB padded identity-gather selector. The condim=3 all-contact
specialization now avoids that identity gather without omitting any contact.
The C-to-MJX fixture also needed actual candidate-slot materials instead of
zero-friction padding; otherwise CPU make_constraint itself produces 4425 NaNs
in unused tangential impedance rows. The fixture helper retains all actual
scene metadata, verifies active-pair ordering, and is never a runtime fallback.
Updated native constraint verification is in progress.

The full original Newton/zoom-line-search solver matches the independent C
acceleration to 4.20e-7 on CPU, but TT export rejects stablehlo.while. A separate
supported-array Newton iteration uses parallel halving candidates and device
argmin, preserving the original elliptic law and impedance. Its CPU/NPU
verification is in progress. A dispatcher audit can explicitly allow only one
UINT32 scalar stop flag at a time; all other physics readback/CPU hoisting stays
blocked. No complete NPU step, policy rollout or lift/move success is claimed.

Updated full constraint native verification PASSES: all Jacobian/aref/position/
margin/friction-loss fields agree exactly; impedance max error is 7.63e-6.
All outputs are finite, device-resident and computed with dynamic CPU access
blocked. The original implicit-fast integrator also PASSES on NPU: qpos error
5.95e-13 and qvel error 4.27e-8 against MJX, independent C qpos/qvel errors
1.46e-8 / 4.36e-8. These remain separately initialized reference-fixture stages.

The supported-array complete Newton solve PASSES on native NPU for nominal and
25 m/s² tangential-trial initial iterates in 2 and 4 iterations. Independent C
acceleration errors are 2.36e-5 and 8.75e-6; relative gradient residuals are
4.41e-9 and 4.46e-9. Each iteration reads exactly one UINT32 stop flag, with all
other physics reads/CPU hoisting blocked; candidate cost/argmin remain on NPU.
A third independent fixture applies sustained 25 N lateral force at the real
payload COM. CPU reference passes (3 iterations, C acceleration error 8.60e-6);
its native test is running. Full state chaining, all required convex collisions,
original policy adapter and measured pinch/lift/move still remain.

The sustained 25 N lateral-force Newton test now PASSES on native NPU in four
iterations: C acceleration max error 8.75e-6 and relative gradient residual
2.81e-8. Nominal/tangential-trial/sustained-force cases all pass with 2/4/4
explicit UINT32 stop-flag reads and no CPU physics fallback. Seven CPU lowering
regression tests and seven HTTP/USD/task-success contracts pass. The port-8010
dashboard renders verified original-robot geometry and reports 3/185 shape
groups, 88 pairs; full task readiness/success remain false. Native integrator,
Newton and constraint stages are reference-fixture evidence, not a connected
physical rollout. Next: persistent ownership/layout handling for emitted graphs,
complete conservative broadphase and required convex narrow phases, chain actual
Data across collision/constraints/Newton/integration, then original policy adapter
and pinch/lift/move evaluation. Keep the registered goal active.

2026-10-16 — Connected original task and source fidelity

The original task enables self-collisions in its environment override, although
its base asset disables them. A source_nominal profile now retains that override
and nominal body friction 0.5, and uses 2402 candidate geometry pairs / 7757
contact slots / 23307 constraint rows. The previous self-collision-disabled
snapshot is historical evidence only. Dynamics graphs are reused only after
bitwise comparison of all geometry, inertias, joint and actuator parameters;
plane/box and plane/sphere graphs additionally require identical pair arrays.
A conservative device broadphase retains every candidate pair, including extra
roundoff padding. Missing/unvalidated active groups raise before integration.
Physical chip locks now remain shared even when output/model profiles differ.

The connected native world passes eight actual 0.005 s steps against independent
MuJoCo C integration (qpos error <= 2.13e-8, qvel <= 1.09e-6), preserving state on
chip 0 and executing contact constraints, elliptic Newton/friction and implicit
integration. Only binary dispatch and solver termination flags are read during
physics. Original upper/lower checkpoint MLPs and the torque-speed-limited motor
controller pass native FP32 reference checks (max policy error <= 1.91e-6,
controller error zero, including velocity limit stress inputs).

The original-policy adapter now executes actual two-robot trajectories: 52/45
upper/lower observations, 104 critic observations, 50 Hz controls / 200 Hz NPU
physics. CPU physics and forward-kinematics entry points are patched to raise
throughout the policy loop; CPU observation transforms and rasterization remain
explicit. policy-start-01 finishes 8 controls / 32 physics steps / 0.16 s, with
finite state and no CPU physics fallback. policy-reach-02 reaches 15 controls /
60 physics steps / 0.30 s, then was deliberately cancelled at a policy boundary
to verify trace optimization. Neither run achieves pinch, lift or move. Their
saved qpos/qvel, force/height metrics and rendered frames are actual NPU-derived
results; no payload trajectory is scripted. The eager run costs ~21 s per control,
so runtime remains a practical problem, not evidence that NPU silicon is slow.

FastAPI adds original-policy launch/status/cancel/log/artifact endpoints and
browser controls with real recorded task frames. Duplicate launches/physical
chip contention return 409; exited workers become failed, never successful.
Ten CPU HTTP/USD contracts pass, including source-profile launch parameters,
physical lock exclusion, cancellation and evidence allowlists. Browser QA has
no page errors, displays the recorded task image, and disables duplicate launch.

Convex group g29 (36 pairs) exports, but fails active-contact numerical validation.
Flattening feature windows before one-hot gather removes its 38 GB tile-padding
allocation; large numerical errors remain and the group is excluded from runtime.
No tolerance was loosened and no contact was dropped. Safe graph trace replay
with preallocated state/input/output buffers and allocation tracking is being
validated separately. Full original-task pinch/lift/move remains the active goal.

2026-10-16 — Native trace, web job controls, and storage optimization

Original-policy trace run policy-trace-04 finishes 16 controls / 64 physics steps /
0.32 s. It stays finite with no pinch/lift/move and costs 288.5 s including setup
and rendering. Its qpos/qvel match the previous eager trajectory; the independent
CPU closed-loop reference gives max qpos 8.43e-6 (mixed linear/angular units),
qvel 5.63e-4, and free-body translation error 1.07e-6 m over the first 60 physics
steps. The CPU reference separately ran 15 s without sustained lift, and is
explicitly not NPU/task-success evidence. Contact/observation/model transfer
fidelity remains a substantive issue beyond runtime speed.

Trace validation found hidden C++ CPU index reads that Python readback wrappers
had missed. Constant slice index lists are now resolved once before execution;
Newton candidate/selected-cost indexing now uses device array selection. A strict
runtime slice guard rejects device-tensor indices. New dynamic point/full-window
slice lowerings retain selection on device. Older audit results must not be used
to claim that only explicit scalar reads occurred. Audit version 2 closes this
readback gap. The new Newton native three-case tests retain C qacc errors
2.36e-5 / 8.75e-6 / 8.75e-6. Safe graph replay passes eight connected steps, with
113 trace replays and allocation tracking kept on. Persistent program-cache
buffers also require prewarming before capture; a new contact assembly pattern
releases traces, warms the new shape, and recaptures around those allocations.

The launch API was exercised on real hardware: policy-b8536e6b52b24aab, requested
one control / four physics steps, finished with a recorded image and worker.log.
Browser controls, cancellation, per-job status/log/artifacts, and selectable
history display real runs. Task metrics require an active planar command and
positive displacement along it for move success; stationary drift cannot pass.
12 HTTP/USD/control contracts and nine CPU math-lowering regressions pass.

A compact constraint-storage optimization retains all 2402 model pairs in the
NPU broadphase, but stores solver rows for supported g0/g5/g14 (482 contact slots,
1482 rows vs 7757/23307). An active unsupported group still stops before
integration. CPU checks show identical selected Jacobians/weights, aref difference
5.96e-8, and exactly zero omitted Jacobian/target rows. Nonzero omitted impedance
weights are allowed: zero Jacobian and target imply zero force/cost/curvature.
All 36 joint limit rows remain. Solved forces are expanded back to the original
full contact layout on NPU for observations.

The compact native check initially failed two joint-limit rows. An emitted
force=True deallocation freed a no-op pad's aliased source; a native prefix probe
confirmed correct gather/pad values before that free and wrong sums afterward.
The per-module TTNN adapter now preserves the installed runtime's view ownership
checks (force=False); runtime audit version 3 records this policy. Compact native
constraints then pass: J exact, D error 7.63e-6, aref 5.96e-8. All three native
Newton cases pass with the original C errors, and force expansion is exact.
Connected compact trace verification is in progress. Compact mode is opt-in;
web default has not been changed to it before the integrated check passes.

Connected compact trace now PASSES all eight C-reference steps with unchanged
qpos/qvel errors. Its loop takes 2.39 s versus 27.33 s for full padded trace,
excluding preparation (single short measurements, not a throughput benchmark).
Web-launched compact original-policy run policy-b8e4844d24be467c finishes 16
controls / 64 physics steps in 52.34 s. Full-vs-compact NPU qpos/qvel errors are
5.96e-7 / 4.88e-5; independent C errors remain 8.43e-6 / 5.63e-4. No pinch/lift/move
is claimed. The web launcher now defaults to verified compact + trace execution.

Resource scope is explicitly one chip (physical chip 0, mesh 1x1), one original
two-robot environment. No other chip is opened by this simulator. Compute-unit
utilization has not been measured; no whole-machine utilization claim is made.
The user's resource-usage question was answered accordingly. Source box/box
(103 pairs, rather than the historical 63) is being compiled/validated next,
because the independent policy reference reaches those candidates near 2.2 s.

Source_nominal box/box g14 now passes native validation for all 103 pairs and
five fixtures (including actual pad/payload active overlap). Active manifold
position error <=2.98e-8 m. World auto-loads this graph only through the passing
validation/hash/pair-count gate. g27 CPU reference (26 box/mesh pairs, 104 slots,
five fixtures) is ready; TT export/native verification remain. g29 remains failed
and excluded. The source task's later conservative candidates in the independent
policy reference include g27, g26, g137, g19, g21, g15, g18, g17 and g16. No group
may be skipped when active; compact solver union must be rebuilt and validated
when supported active groups extend beyond g0/g5/g14.

Latest server: service.json owns PID 2316552 at port 8010 (verify before restart).
No device worker remains at this checkpoint. Next: export/validate required
box/mesh/convex groups and run the original policy past initial approach/contact.
A useful follow-up is atomic NPU-derived control-boundary checkpoints/resume so
missing-group compilation does not restart the entire trajectory; this feature
is NOT implemented yet. It must restore actual integrated state and policy/history
provenance, never script a payload pose as task success. The registered full
pinch/lift/move goal remains active and incomplete.

## 2026-10-16: recorded-state resume and convex/broadphase localization

Atomic control-boundary checkpoints are now implemented in decplm_checkpoint.py.
They contain actual integrated native state, source policy/history arrays and RNG,
with model, weights and source-contract hashes. Partial controls, finished episodes
and stale contracts are rejected. Each completed control atomically replaces its
checkpoint; a failed write preserves the previous checkpoint. Three checkpoint
regressions and the 13 existing HTTP/control contracts pass. CLI resume 4→8
(resume-4-to-8) is bit-for-bit identical in qpos/qvel to the corresponding controls
of uninterrupted policy-b8e4844d24be467c; evidence is resume-comparison.json.
The real HTTP launch also resumed 8→20 (policy-bb23039c98fa44c0). FastAPI/UI now
expose checkpoint downloads and resume with a final absolute control target;
Playwright checks selected-run lineage and invalid-target validation, with no JS
errors. No arbitrary payload pose is injected and no CPU physics fallback is used.

Loading validated source g14 increased captured traces to 270,794,752 bytes,
exceeding the old 256 MiB region. It is now 512 MiB; allocation tracking stays on.
Longer combined runs intermittently flag unsupported g107, even when its geometry
is far separated. The failed pose's NPU geometry agrees with independent C FK
within 0.6 micrometers; g107's separated AABB axis has about 22 cm clearance.
Both standalone eager and standalone traced broadphase match all 2402 pair/185
group flags on that exact pose, including four scratch-poison trials. They do not
prove combined-trace correctness.

Added failure diagnostics save broadphase pair/group arrays, persistent input
slots, and a diagnostic-only eager NPU reevaluation. resume-20-diagnostic reaches
control 53 (1.06 s); failure is during control 54 after 215 integrated physics
steps. Input slots exactly equal current geometry; the combined trace produces
one false pair (2235) and g107 flag, while eager NPU reevaluation of those same
slots matches every reference flag. See its broadphase-comparison.json. The
checkpoint remains at completed control 53 / 212 physics steps. Partial work from
the failing control is not resumable. No task success is claimed.

General box/mesh g27 still fails native overlap fixtures. Actual-function
intermediate probes now expose prefix, face selection, contact manifold and
projection stages without simplifying the collision law. Transforms/edge gathers
match within 5.96e-8; best face/axis indices match exactly. Polygon clipping also
matches within 5.96e-8 and its masks match exactly, but reference-plane projection
first introduces errors around 1e11. Probe artifacts are under
contacts/g27/diagnostics/. A Python-reference-only deallocation experiment did
not change the g27 failure and was removed; the proven force=False ownership
adapter remains. Projection normalization/reduction and padding are next to test.
Source g27/g29 remain excluded by native validation gates. Full original-task
pinch/lift/move, learning/evaluation fidelity and PhysX equivalence are incomplete.

Projection localization found an incorrect zero-vector test, not an incorrect
square root or norm sum. Native instrumentation shows correct [1,0,1] comparison
predicates becoming [1,1,1] at a mixed-storage logical AND. A minimal native
probe reproduces TTNN 0.79 logical AND/OR/XOR errors with FP32 constant and BF16
live predicates. Same-dtype cases work. The emitted-module adapter now casts
mixed logical inputs to FP32 on device before the operation; output dtype is
preserved. Runtime audit is version 4. The dedicated native truth-table regression
passes all 72 cases; unadapted kernels fail 37. All dynamic host math/readbacks are
blocked in that check. Evidence: component-runtime-logical-metal.json.

With the fix, source g27 (26 original box/mesh pairs) passes all five fixtures,
including two active overlapping meshes. All distances/active manifolds pass;
raw position error <=1.20e-7 m and active position error <=1.50e-8 m. g0, g5 and
g14 were revalidated natively with audit v4 as well. For reused g0/g5 graphs,
source-profile CPU fixtures were regenerated first; the missing local fixtures
had caused the first revalidation command to stop before executing a case.

The combined-trace broadphase issue is independently unresolved. Its default
execution now uses the same generated NPU graph uncaptured, with persistent
slots and the existing readback guard. Other stages retain trace replay. The
known-failing broadphase trace is only available for explicit diagnostics through
TT_ISAAC_TRACE_BROADPHASE=1. Runtime metadata reports this distinction. Native
connected-world and resumed policy checks with this mode are still pending.

Compact storage is being extended to g0/g5/g14/g27: 586 contact slots, 1794 rows,
with all 2402 broadphase pairs and all joint limit rows retained. Static active
g14/g27 contact arrays now also compare full-vs-compact constraints; these are
clearly numerical fixtures, not physical rollout states. Selected arrays use
rtol 1e-6 / atol 1e-5 for CPU equivalence (deep overlap targets have large
accelerations); omitted Jacobian/target rows must still be exactly zero. The
native validator checks those fixtures too. Group-contract changes now invalidate
old compact validation even if old graph files are still present. CPU equivalence
passes; export is ready and native revalidation is next.

Dashboard restarted through its owned service (PID 2394205, port 8010) to expose
the current diagnostic logs. HTTP source components show g27 and 72-case logical
checks as passing audit v4 while task_success remains false. The unrelated service
on port 8000 and all other NPU chips were left alone.

The first uncaptured-broadphase integration still failed at step 3. Blocking
trace completion made the 8-step check pass, but the actual HTTP resume
policy-da6ee02f1483441b still failed during control 54 (214 integrated steps).
Failure diagnostics show exact input slots and only pair 2235/g107 wrong; an
immediate eager recomputation is correct. Thus synchronization/uncaptured mode
alone was not a sufficient fix, and the issue was not exclusively trace replay.

Inspecting the emitted select found another mixed-storage path: FP32 plane mask
selecting BF16 candidate predicates. A native where probe reproduces incorrect
selection in both floating mask/branch dtype orders; matching storage is exact.
The runtime adapter now casts the 0/1 condition to the floating branches' storage
type before where. Audit v5 covers logical AND/OR/XOR and select. Native truth
regressions pass 72 logical cases and 12 select cases (raw TTNN fails 37 and 6).
This also fixes the dispatch path's actual unsafe mixed-select operation.

The AABB gate was additionally expressed as explicit three-axis transforms,
scalar products and comparisons, preserving its exact original pair set and
conservative margin. Its new graph passes every pair/group flag on all three
existing independent fixtures. The old graph is preserved as
broadphase/codegen-pre-axis-v4 for reproducing the mixed-mask defect. World now
requires a passing native broadphase report matching the graph hash. g0/g5/g14,
g27 and the enlarged compact solver were all revalidated with audit v5. Traced
broadphase is enabled again; TT_ISAAC_TRACE_BROADPHASE=0 is available for diagnostic
comparisons, not a CPU fallback. Trace replay remains blocking for buffer reuse.
The fully connected traced eight-step C check passes with qpos <=2.13e-8 and
qvel <=1.09e-6; all trace-allocation/readback guards remain enabled.

HTTP run policy-d1a8218a13c84448 resumes actual control 53 toward target 130 with
all stages including broadphase traced. It has passed control 85 / 1.70 s at this
checkpoint; final result is pending. A current-state checkpoint comparison to a
fresh CPU original-policy trajectory gives qpos 4.69e-6 / qvel 2.56e-5. The CPU
reference was regenerated with pre/post model, weights and source hashes plus
artifact digests (cpu-policy-reference-provenance.json); it still does not lift
through 750 controls. This is independent reference computation, never runtime
fallback or task success evidence. All 16 CPU HTTP/checkpoint contracts pass.

CPU collision fixtures are ready for subsequent required source groups g26,
g137, g19, g21, g15, g18, g17 and g16. g26 has an exported native graph but has
not passed native checks yet. None of those groups are accepted based on export.
Future rollout reports now include the executed active collision group union and
per-program trace replay counts, so loaded code alone is not used as evidence of
contact execution. The current live worker predates that extra instrumentation.

Final longer-run evidence: policy-d1a8218a13c84448 completes controls 54→126
(504 completed physics steps, 2.52 s) and stops during control 127 after 507
integrated steps. It is FAILED, not finished/successful: a false pair 2232/g106
appears in traced broadphase. Post-failure eager reevaluation matches all pairs;
CPU comparison of the same geometry also marks g106 false. The mixed-storage
fixes are independently proven but do not eliminate every integrated candidate
error. No invalid group was ignored and no CPU gate/fallback was introduced.

The trajectory comparison checks the states artifact against its exact actual
NPU checkpoint and matches the fresh reference's model/policy/source hashes and
NPZ digest. Before contact, e.g. control 110, max qpos/qvel error is
4.19e-6 / 2.93e-5. Divergence starts at control 116; by 118 max qpos/qvel errors
are .0844 / 15.81. Therefore no contact-dynamics equivalence claim is made from
initial-stage passes. Payload motion around 1 cm is not a lift success; pad-force
and hold/displacement acceptance remains false.

Added recorded-pose fixture support to decplm_collision reference. It verifies
run checkpoint provenance and hashes the source NPZ. --recorded-run alone uses
actual failed-phase NPU geometry; --recorded-controls 115,116,117,118 uses explicitly
labeled independent CPU FK of those actual NPU qpos/qvel states. No poses are
injected into a rollout. Native g14 and g27 both pass all nine fixtures, including
contact-entry controls 115–118. Failed-phase g27 also passed separately. C FK of
the actual failed-phase geometry matches NPU within 1.15e-7 m / 3.42e-7 rotation.
All-row sentinel forces additionally prove exact compact→full expansion for every
constraint row, including nonzero pad/mesh rows, not only ground-force cases.

A concrete contact-law discrepancy is saved as contact-law-comparison.json under
the failed run: at controls 115–117 C generates one contact per pad/payload pair;
CPU MJX SAT generates four contacts at exactly the same location. SAT penetration
magnitudes are also about twice the C values on these poses. NPU matches that SAT
reference. This does not by itself establish the root cause of the full trajectory
difference, but duplicate manifold handling and full-state force/solver replay
are now a better next investigation than compiling g106 blindly. g26 remains
exported/unvalidated; further group expansion must follow correctness work.

Runtime predicate report now has proper component/runtime/state fields for the
web UI and passes 72 logical + 12 select cases at audit v5. The owned dashboard
was restarted as PID 2427162 on port 8010; inspect service.json on future turns.
The development panel reports 126 controls and explicit contact/candidate issues,
with full task readiness/success still false. No NPU worker remains after this
run and the short component checks; other chips/services were not touched.
The complete original pinch→lift→move and training/evaluation goal remains active.

## 2026-10-16: ownership reproduction, unique manifolds and large-mesh storage

Previous goal turn was progress. New decplm_replay_probe checks the entire loaded
world's trace interaction without advancing a physical trajectory. Alternating
saved failure geometry and initial geometry through host input slots passes 100
cycles / all 2402 pair and 185 group flags. Passing the same poses through native
kinematics and the normal device-copy path reproduces one false candidate at
cycle 10 (pair 2229/g105); immediate eager recomputation is exact. Retaining
broadphase Python activation references until graph return passes all 50 cycles
of that kinematic-input test. This is evidence about the emitted deallocation
path, not proof that every possible device-memory issue is solved.

Program now has a retain_activations option, enabled specifically for broadphase.
Its per-module adapter skips explicit deallocate calls there; function return
releases Python references through normal Tensor ownership. Other graphs retain
the existing force=False policy. Runtime audit v6 reports retained programs;
world initialization requires a native broadphase report for this ownership
policy and the current graph hash. The broadphase component and eight connected
physics steps pass. HTTP resume policy-b8ce2ea455c74daa actually completes
126→130 with no false g106; all g0/g5/g14/g27 narrow phases were replayed 15 times.
Both pad forces are observed (193.25 / 19.73 N at its last state), but lift/move
remain false. It is a continuation of the earlier raw-contact trajectory.

New decplm_contact_replay constructs C-contact, raw-SAT and exact-unique-SAT
systems at actual recorded control 116 with a common zero applied motor control.
These are explicitly independent numerical diagnostics, never live fallback or
trajectory acceptance. C-contact CPU Newton converges in 5 iterations and matches
C qacc within .00560 against a qacc magnitude of 14207. Raw duplicate SAT contacts
do not meet the CPU stop criterion in 50 iterations; unique contacts converge in
5. The native raw result stops in 5 iterations and is close to the CPU's 50th
result; other native/CPU arrays have unresolved errors up to .585 qacc / .0602 N.
Relative force balance is 5.73e-4 (C contacts), 7.96e-4 (raw SAT), 7.23e-6
(unique SAT). No blanket contact-solver equivalence claim is made. Replay inputs,
outputs and reports are under contact-replay/policy-d1a8218a13c84448-116; its exact
old Newton graph was archived as generated-newton-v5 for reproduction. The CLI
now rejects references whose row layout no longer matches the current solver.

jax_manifold.unique_contacts keeps the first exact position/depth/friction-frame
match within each original box/box pair. Static slot counts, distinct contact
points, original geometry/materials, pair filters and friction law stay intact.
It is array math compiled to native TTNN. Native g14 passes nine cases including
actual controls 115–118: their repeated 8 slots become 2, while the genuine
four-corner fixture keeps all 4. Three independent manifold-invariant tests pass.
Raw graph/fixtures/report are preserved in contacts/box-box-raw-manifold-v5.
A manifold audit is exposed in the dashboard.

Fresh HTTP run policy-e510e9ac5bca4782 starts from the original initial condition
with ownership v6 + unique box contacts and FINISHES 130 controls / 520 physics
steps / 2.60 s. Pinch force criterion has been seen, lift/move remain false.
Last payload bottom is .003894 m; pad forces 39.78 / 0 N. Before contact, C
trajectory errors remain qpos 4.19e-6 / qvel 2.93e-5 at control 110. After contact
C differences remain, e.g. .0819 / 15.59 at 118. Cleanup improves conditioning
and repeated-constraint handling; it does not prove PhysX equivalence or solve the
whole task. Original rewards discourage early box lifting before 4 seconds;
2.6 seconds is still an incomplete task run, not a final lift evaluation.

Checkpoint v2 records contact manifold policy. Resume rejects mixing raw and
unique contracts. Legacy v1 inference requires the completed run's current
collision graph hash to match; a read-only diagnostic may explicitly allow a
contact-law change. The just-finished fresh run predates the v2 writer but its
exact unique graph proves the legacy contract. Five checkpoint tests pass,
including changed contact law and legacy graph mismatch. Source policy loading
was checked: high checkpoint has no observation-normalizer state, lower exported
normalizer is Identity; no ignored normalization fix is needed.

FastAPI now exposes candidate replay, manifold cleanup and actual-state solver
comparisons, with zero-motor-control diagnostic context in the UI. Playwright
shows the actual finished 130-control run and diagnostics with no JS errors;
screenshot dashboard-unique-contact.png. Owned service is PID 2458530 at port
8010 (verify service.json). Other service/chips remain untouched.

Porting the next original collision group g26 initially exhausted device memory:
a single reduction slice requested 6,219,694,080 bytes, with ~30 GB already live.
The generic reduce_sum lowering now flattens free coordinates into 2D matrix rows
and sums columns, keeping the same FP32 reduction tree. The failing layout
[8436,180,12,1] is now [1518480,12], removing ~32x tile-padding overhead for that
slice. Old code is archived in contacts/g26-pre-flat-reduction. The reexported
g26 (all 30 original pairs) passes all five native fixtures, active position error
<=4.47e-8 m. No pair/mesh simplification or CPU runtime physics was introduced.

The next g137 mesh/mesh group instead exhausted memory creating a static dense
gather mask: 265031 Cartesian edge queries x 1406 source coordinates, requesting
23.88 GB. jax_mjx_compat now specializes exactly seven regular edge-gather
assignments in the original MJX SAT to equivalent tile/repeat expressions; all
265031 original edge combinations remain. The original SAT equations remain.
A batched-vector-dot lowering also avoids padding each scalar dot to a whole
tile. The old graph is preserved as contacts/g137-before-edge-expansion. New
export is ready; native validation is currently running (session 29895).
CPU original-vs-rewritten convex-collision test had a test-fixture batching error
(mesh.box expects a batch); the fixture was corrected and the 15-test math/
manifold suite is currently running (session 95332). Do not infer its result.

Compact CPU references now include g0/g5/g14/g26/g27/g137, but its emitted graphs
and native validation are STILL the prior four-group version. Reexport and
native/full-world revalidation are required before the next rollout. If g137
fails, resolve it or rebuild the compact union for only actually validated
groups; never ignore an active group. Training/evaluation/full pinch→lift→move
are still incomplete; the full goal remains active.

Follow-up: the 15-test suite passed after correcting its mesh.box batch fixture.
g137's first edge-repeat export removed the 23.88 GB mask but hit another
3.26 GB slice from a batched short matrix/vector dot with a trailing unit axis.
The short one-free-side contraction is now unrolled with the identical addition
tree and no unit output matrix axis; the expanded suite passes 16 tests. The new
g137 native graph fits and matches all five fixtures, BUT all five happened to
have zero active contact slots. This is insufficient active-contact coverage.
Static generic fixtures now align convex vertex centroids rather than CAD origins;
native validation now rejects non-plane groups if no active fixture was exercised.
g137 centroid references are running (exec session 31607). Compact CPU references must be regenerated
after the new active g137 fixture so its constraint test is included.

## 2026-10-16: full original-vertex hulls, native active contacts, integrated trace regression

All prior tool sessions mentioned above are terminal. The previous goal turn's
status-only NPU-usage answer was no implementation progress; this turn revalidated
actual processes/artifacts before proceeding. No additional NPU chips or other
project files/services were touched. Chip 0 alone remains the execution target.

`convex_geometry.py` rebuilds every used mesh's closed hull triangles with SciPy
QHull from ALL original MJX convex vertices. Audit: 12 meshes, every vertex buffer
unchanged, worst supporting-plane violation 7.45e-9 m. The old Link2/Link4
preprocessing had planes that failed to contain vertices by ~21/13 mm. Corrected
CPU g137 fixtures detect 1 and 4 contacts where old topology missed the overlap.
Independent C signed distance at fixture 3 is -0.0319661644 m; MJX is
-0.0319709778 m. Static topology initialization is CPU work; no host narrowphase
is inserted into task integration.

The endpoint-direct edge-pair AST expansion passes original-vs-rewritten math
checks and retains all 528 x 939 = 495792 edge pairs per g137 geometry pair.
The new larger static arrays hit TTNN concat's L1 page limit (1,983,168 bytes).
Runtime audit v7 permutes wide concat inputs to short rows and back, all on
device. This applies also to unaligned TILE concat's implicit row-major path.
Native g137 then matched all five cases with active position/normal error at
most ~5.96e-8 and depth error 3.73e-9 m.

A further g26 difference was ONLY which repeated fourth corner a triangular
manifold selected. Exact duplicate cleanup now applies to multi-contact mesh
collisions as well as box/box; it preserves distinct positions, depths and full
friction frames. g26's 30 pairs pass 5 native cases (3 unique active points in
overlap fixtures); g27's 26 pairs pass 9 cases including CPU FK of actual NPU
controls 115-118 from policy-e510e9ac5bca4782; g137's 3 pairs pass 5 cases.
These are component tests, not original task success. Mesh loading requires the
current hull policy and, for multi-contact shapes, current manifold policy.
Single-contact mesh groups do not require a meaningless cleanup policy.
Checkpoint v2 now separately records convex geometry/manifold policies; old
checkpoints cannot infer mesh topology from only a box collision graph hash.

Compact storage now contains g0/g5/g14/g26/g27/g137: 718 contact slots, 2190
constraint rows. CPU references, emitted graphs, native active contact-array
constraint checks, 3 Newton cases and all-row force scatter pass. Connected full
world 8-step checks pass both with broadphase trace and without it (qpos max
2.126e-8, qvel max 1.082e-6 against independent C initial-control trajectory).
All native checks forbid dynamic host physics computation/readback.

IMPORTANT: the earlier 50-cycle retained-broadphase test was insufficient with
these larger graphs. Actual fresh HTTP run policy-9678e7ef7f43407a stopped after
53 complete controls/213 physics steps, on FALSE g107/pair2235. Saved inputs
exactly equal geometry; independent NumPy AABBs and eager native recomputation
both have NO wrong pair/group bits. Failure is recorded in
broadphase/integrated-mesh-trace-regression.json; error-state.npz is retained.
The complete broadphase now runs uncaptured on NPU BY DEFAULT. Other programs
still use trace. TT_ISAAC_TRACE_BROADPHASE=1 is explicitly the unresolved trace
diagnostic. This is not a CPU fallback and no active pair is dropped.

After the uncaptured broadphase's connected check passed, FastAPI launched
policy-da951554220a4062 from the completed, matching 53-control checkpoint with
a 750-control target. It is STILL RUNNING at this entry: last observed 184
controls/3.68 s, original scene/policies, pinch observed, lift/move false. Check
its live PID/status before taking further actions; do not assume it stopped.
Last known worker PID 2577645. The new run has already exceeded the earlier
130-control limit. A later goal turn must inspect authoritative current state.

CPU references for possible next real groups g19/g21/g15/g18/g17/g16 were
regenerated with current hull/manifold policies and independently confirmed
overlap fixtures. They have NOT been exported or run on NPU yet. Never treat
these as supported when an actual candidate activates them.

A separate 40-pose CPU hull check has 22 C-confirmed overlaps and no presence
mismatch. Replacing CAD origin with vertex centroid changed none of these
outputs, so no production centroid change was made. Artifact/script are under
geometry-audit/g137-centroid.*. Deep penetration distances differ from C by up
to 6.15 mm; this does NOT establish C/PhysX contact-law equivalence.
CPU-only --box-depth-probe in decplm_contact_replay isolates the C 3.3.2 box-box
face path's half-depth convention; merely halving depths does not remove the
contact-response disagreement (max qacc difference ~771 -> ~638). This probe
NEVER changes production contacts. Reports stay separate in *-box-depth-probe.

Original RSL-RL runner, wrapper and finetuning config were read and hashed into
original-training-contract-audit.json: 52 actor / 104 centralized critic / 9
actions, agent-major batching, shared resets with per-agent timeout bootstrap,
24-step rollout, 5 PPO epochs/4 mini-batches. Actual original-runner training
adapter/updates remain UNIMPLEMENTED. Existing reset redundantly calls CPU
mj_forward before NPU reset; runtime training reset must address this. Original
domain randomization and batched scenes also remain unverified. Do not mark the
full goal complete from an evaluation rollout or any component pass.

Tests: 16 math/manifold checks passed before adding the triangle-corner
regression; latest manifold+hull suite is 5/5. Checkpoint+HTTP contracts 19/19.
FastAPI displays hull audit and the unresolved integrated candidate trace
regression, separately from the historical replay pass. Playwright had no JS
errors and showed live task state; screenshot dashboard-hull-eager-broadphase.png.
Owned service last PID 2583220 at port 8010 (may be restarted to load final
training-audit UI change; inspect service.json). Source service port 8000 is
unrelated and untouched.

Later in the same turn: policy-da951554220a4062 reached 229 controls/4.58 s,
916 completed physics steps at the last checkpoint. Box bottom 0.099097 m,
pads 29.58/17.06 N, lift hold 0.16 s (NOT the required 0.5 s); lift/move remain
false. It then stopped on legitimate conservative candidate g19. Independent
AABB recomputation matches every NPU pair/group bit; this is not another false
trace flag. Candidate g19 is sphere/box, 140 original pairs. It passes 6 native
cases including the actual stopped geometry (that candidate is narrowphase
inactive in that one snapshot, while generic overlaps exercise active contacts).

The 7-group compact CPU reference is ready (g0/g5/g14/g19/g26/g27/g137), and
export is finished. Native compact validation and full-world 8-step check are
currently orchestrated by unified exec session 20013. Its live driver was PID
2591728; poll the session/process before concluding anything. On success this
same driver POSTs to localhost:8010 to resume the 229-control checkpoint toward
750 controls, and writes the new run to decplm/latest-hull-rollout.json. Do not
launch a competing worker. The old policy-da951... process is terminal.

The original arm speed cap is 100 deg/s (1.745329 rad/s), configured in original
assets/go2_d1.py but not enforced by the current physics backend. Historical
actual NPU arm speed reached 3.617882 rad/s at control 124 (23 violating joint
samples in the resumed trajectory); C reference also exceeds this cap. Audit in
arm-velocity-limit-audit.json. Enforcing it needs a physical velocity constraint,
not silently changing the original policy target or clipping stored qvel. The
new rollout reports physics_configuration so this and other unverified PhysX
semantics are explicit. No production speed/depth adjustment was introduced.

FastAPI currently also exposes original_training_contract; the UI labels actual
training as unimplemented/unverified. Service last PID 2586591 (check service.json).
The current status code gained g19 logs after that start, so restart the OWNED
service when convenient to expose the new allowlisted logs. Workers are detached
and survive service restarts; do not touch unrelated source service on port 8000.

Final update for this turn: exec session 20013 COMPLETED successfully. Seven-group
compact export/native validation and connected original scene 8-step check PASS.
Actual FastAPI resume is policy-7a44defb67f843f6, worker PID 2596511, from control
229 toward 750. Last HTTP observation: RUNNING at control 229, no error; device
startup/trace preparation completed. Check its current process and status before
continuing. decplm/latest-hull-rollout.json stores the run ID. No outstanding
unified exec sessions remain besides this detached task worker. Owned web service
now PID 2596978, port 8010; g19 logs/training audit are loaded. All physics scope
limitations now appear in each NEW rollout's physics_configuration. The final
small reporter change also preserves the source control count during future
resume initialization; it has no physics effect. The full goal remains active.

## 2026-10-16 continuation: all recorded candidates, original RSL runner, fixed assembly

Previous goal turn was progress. Its live resume then genuinely stopped at 231
controls/4.62 s on g21; independently recomputed AABBs match EVERY candidate bit.
The g21 actual-state reference and native six-case run pass. g15/g16/g17/g18
also pass five native cases each. Compact 12-group CPU/export/native validation
passed (2394 slots / 7218 rows). Full-world preparation exceeded the original
512 MiB trace region (570818560 bytes requested). Default is now 1 GiB, configurable
with TT_ISAAC_TRACE_REGION_MB. The 1-GiB full-world 8-step check passed and launched
policy-83f49c3d296d4148 from control 231, original model/policies unchanged.

That actual task reached 274 controls/5.48 s, then stopped on real candidate g25.
All broadphase bits match independent AABBs. g25 (box/mesh 13, 30 pairs) has CPU
reference including the actual geometry, and six native fixtures pass. Its
addition gives compact 13 groups / 2514 slots / 7578 rows, all CPU/export/native
checks passed. The episode had pinch, payload bottom ~0.128 m, hold only0.18 s;
lift/move remain false. Do not replace the strict .5 s both-pad hold criterion.

Performance evidence: 40 new controls in the 12-group run took ~342 s and its log
contained 216 TRACE_CAPTURED lines. Changing active group patterns repeatedly
released/captured all programs because dynamic concat shapes created persistent
cache buffers. NpuWorld now defaults to FIXED contact assembly. Segment boundaries
and inactive defaults are cached before capture; every live-output layout
conversion is warmed. All original7757 slots stay present; only active shape
groups execute. Concat shapes/arity no longer change with flags, so active-pattern
changes do not recapture. TT_ISAAC_FIXED_CONTACT_ASSEMBLY=0 preserves the old
path for diagnostics. Program.captures and trace_captures_by_program are recorded.

New decplm_assembly_probe tested20 patterns at actual failed NPU geometry: none,
actual, all13 supported groups, every singleton, alternating subsets, none/actual
again. Every original slot/default exactly matches the native output buffers,
and captures stay unchanged. Report component-fixed-assembly-metal.json is PASS;
this proves assembly, not geometric narrowphase accuracy or task success. Native
connected world8 with fixed assembly also PASS. The broadphase remains eager
native NPU by default; its trace bug is UNRESOLVED. The legacy replay probe now
explicitly opts into TT_ISAAC_TRACE_BROADPHASE=1 so it can reproduce that bug.

Actual HTTP resume policy-b1b22639345740f9 from274 used fixed assembly. Its log
has only28 initial captures and no recaptures through286. It nonetheless costs
~8.8-9.5 seconds per .02s control, so do not claim fixed assembly established an
end-to-end speedup. It stopped at286/5.72s on real g24 (box/mesh12,30pairs), with
1146 actual integrated physics steps but checkpoint1144 (last full control).
Both candidate masks exactly match independent AABBs. Payload bottom0.136m,
latest forces0/8.86N, lift/move false. Worker2648218 is TERMINAL. g24 CPU reference
includes this actual geometry, export and six native fixtures PASS.

Next box/mesh family ports: g20(box/cylinder20,84pairs),g22(box/mesh10,28),
g23(box/mesh11,28). Exec session96131 sequentially references/exports/runs them.
Last observation: g20 andg22 all PASS; g23 CPU reference done, export/run still
pending. Check authoritative handle/process/log. CPU compact reference for all
17 groups started in exec session95020. Poll that handle/current ps. Its log is
compact-box-mesh-family-reference.log. Desired IDs:
g0,g5,g14,g15,g16,g17,g18,g19,g20,g21,g22,g23,g24,g25,g26,g27,g137.
Do NOT run a new world until matching compact export/native checks pass. Then
rerun fixed assembly/connected-world checks for this expanded layout and resume
from policy-b1b22639345740f9 toward750 via FastAPI.

A concrete next performance target is recorded in pair-culling-opportunity.json:
at actual control274 geometry,31 positive AABB pairs triggered710 full-group
narrowphase pairs. Eight-consecutive-pair blocks would require at most98 pair
computations at that snapshot. No culling code has been implemented and this is
NOT a measured speedup. Full NPU broadphase must still inspect all2402pairs;
never discard any positive pair or use CPU geometric culling. A possible native
implementation: NPU-reduced per-block UINT32 dispatch flags; same8-pair kernel
selects static pair indices on device and scatters all outputs into the original
full group slots. Keep inactive defaults, exact material metadata, graph hashes,
complete active-manifold reference checks and a bounded flag-only CPU dispatcher.
It should avoid another full compact-solver recompile because output slot layout
stays unchanged. Current full-group SAT wastes most work on separated pairs.

Original training execution is now implemented (not full randomized training):
- decplm_rsl.OriginalRslVecEnv matches original agent-major batching, centralized
  104-dim critic,9actions, shared scene reset and per-agent timeout bootstrap.
- TrainingNpuEnv reset reuses the ORIGINAL source reset AST, removing exactly its
  CPU mj_forward and discarded observations; all sampling/assignments remain.
  NPU reset/FK supplies actual frames. Runtime guards reject all CPU physics.
- decplm_train imports original rsl_rl_demarl.OnPolicyRunner/PPO/storage, preserves
  original24-step rollout,5epochs x4minibatches etc. Learner AND upper sampling
  explicitly run on Torch CPU, frozen lower policy/controller/physics run TTNN.
  This is NOT all-NPU PPO. CPU sampling/coordinate transforms are declared.
- Original CUDA-tagged checkpoint is materialized with map_location='cpu'
  without value changes, then loaded by original runner.load(strict=True),
  including optimizer. Source files are untouched. Original Gitman pins RSL2.3.0;
  installed rsl-rl-lib2.3.0,GitPython3.2.1,tensorboard2.21.0 in .venv. Optional
  requirements-rsl.txt records them. RSL's unused ONNX export dependency is not
  installed; ordinary learning imports/workflow work.
- Native runner-native-reset-01 did96physics steps and20optimizer updates but
  FAILED while logging because inherited cfg required run_name. That historical
  failure is retained. Added run_name, progress callbacks and reset count.
- runner-native-reset-02 FINISHED:24controls/96NPU physics steps,20original PPO
  updates,1real timeout/reset,last world counter88 (reset after8physicssteps),
  finite changed parameters,maxdelta0.0011504348; learned model_latest.pt exists.
  CLI args --nominal-init --no-random-episode-clock --initial-episode-steps748
  intentionally exercise reset early. This is a NOMINAL-reset diagnostic, not
  original domain-randomized training equivalence or task convergence.
- original-training-contract-audit.json records this exact scope with
  training_execution_verified=True but original distribution/backprop on NPU,
  batched scenes, arm speed cap, long-run task learning remain unverified/missing.
  Training did NOT overwrite original policy weights or evaluation graphs.

Five CPU adapter tests pass: original-wrapper timeout oracle for64 patterns,
agent ordering, original reset qpos/ctrl/observations/RNG equivalence, initial
clock without physics, original runner/actor/critic/optimizer load and CPU physics
rejection. Combined checkpoint/HTTP/RSL24tests PASS. CPU learner source inputs and
physics scope are explicit in status; no fake rollout or optimizer loop replaces
original learning. New policy_control_wall_seconds in task status measures policy
and observation work too; do not call it pure NPU kernel timing.

FastAPI now exposes actual training runs, fixed-assembly evidence, and detailed
scope in the UI. Owned web service lastPID2648196 at8010. Current latest task is
terminal policy-b1b22639345740f9, not an active run. Current development.json is
stale from earlier in this turn; update after next actual launch. Source service
port8000 and other31devices untouched. No subagents. No goal completion: full
pinch/lift/move, original training distribution, NPU backprop, speed-limit/PhysX
semantics and remaining collision coverage still need work. Goal remains active.

Later same turn: g20/g22/g23 and g24 native ports ALL PASS. All box/mesh shape
groups of the original model are now implemented; total prepared set is17:
g0,g5,g14,g15,g16,g17,g18,g19,g20,g21,g22,g23,g24,g25,g26,g27,g137.
CPU compact17 reference and export succeeded (3194 slots / 9618 rows).
Original metadata tests/CPU reset and original-runner contracts total24PASS.
Actual saved model_latest.pt from runner-native-reset-02 was reloaded: all13
parameter tensors' changes exactly match in-memory report, every restored Adam
step counter advanced20. saved-checkpoint-verification.json records SHA and
scope. No JS errors in dashboard-original-runner-fixed-assembly.png.

IMPORTANT NEW NUMERICAL FINDING: compact17 native validation intermittently
failed g22 efc_aref (first maxerror82.203506, later0.4070206). J exactly matched
and D differed only7.6e-6. Saving failing arrays BEFORE assertions now preserves
constraints-contact-g22-actual.npz. Rerunning old code once passed but a3-repeat
check failed again, so do not claim a single pass solved it.

Runtime audit v8 now replaces emitted deallocate(variable,force) with conditional
`del variable` in generated functions (consteval helpers and frozen _main), so
Python/native ownership preserves live aliases. retain_activations=True still
keeps all references. Two CPU ownership regressions test same-object aliases,
constant-cache survival and the static-slice rewrite. This is a separate ownership
improvement; it DID NOT by itself eliminate g22's intermittent error. Do not
present alias lifetime as the established cause of that reduction failure.

The error was isolated on actual g22 J(9618x54) and qvel. Independent float64
row7522 dot is -.3943333205534, including -0.001933324 from payload vz and
-.3923999965 from robot vz. Native rank3 [9618,54,1] pairwise middle-axis reduction
failed8/20 repeats, sometimes dropping the small term, sometimes duplicating a
term in rows7525/7526 (maxerror0.3904666725). A mathematically identical 2D
[9618,54] product/column reduction passed50/50 (maxerror1.2223609e-8).
Small AND9618-row sentinel pad probes returned exact zero padding, so no pad
workaround was added. Evidence summary matrix-vector-reduction-diagnostic.json.
Tool logs contain raw standalone output; the short probes were not saved as CLI.

jax_linalg.pairwise_sum_rows now calls the flattened2D reduce_sum with the SAME
FP32 sum tree. Large one-free-side dot_general directly builds2D products,
avoiding rank3 trailing unit padding. Added large54-term batched matvec CPU test;
math/manifold suite18PASS. Existing small-contract unrolling remains.
Compact constraints/Newton/expand were reexported for17 groups. Native validation
then passed ALL15 active contact-array cases THREE times (45 comparisons), all
row force scatter and3Newton reference cases. Report runtime_audit_version8,
constraint_fixture_repeats3. New ownership/RSL/checkpoint/HTTP suite26PASS.
Other preexisting exported graphs were not all reexported; do not assume every
older dot lowering was regenerated. Runtime ownership v8 applies to each loaded
module; actual task should still be checked over long integrated execution.

One accidental standalone probe omitted TT_VISIBLE_DEVICES and UMD briefly
opened all32 PCIe devices while executing a1x1 mesh. It closed normally; user was
explicitly informed. Subsequent probes hard-set TT_VISIBLE_DEVICES=0 before TTNN
import. Do not repeat that omission; no device reset was issued. All intended
workers remain chip0 only. Source project/port8000 untouched.

ACTIVE ORCHESTRATOR: exec session44475, driverPID2695031. It exported compact17
flat-dot graphs, passed repeated native checks, then passed fixed assembly24
patterns at actual saved geometry with no recaptures. Last confirmed child is
NpuWorld --steps8 PID2700300, 8 STEP lines alreadyPASS against C at17:31:54UTC;
process was still live doing cleanup, so do not restart based on lack of output.
On clean subprocess exit the SAME driver POSTs to8010 to resume from terminal
policy-b1b22639345740f9 (control286) to750, writes new ID in
outputs/tt_isaac/decplm/latest-hull-rollout.json and prints RESUMED. Poll handle,
process/status authoritatively. All earlier unified exec sessions are terminal.
A later exact NativeWorld/HTTP result may supersede this entry.

Status module now has fixed-assembly, matrix/vector and pair-culling evidence;
new v8 logs are allowlisted, but server needs restart to load latest Python status
fields. Last owned serverPID2648196,8010. It is safe to restart it while detached
workers run; avoid racing the orchestrator's pending HTTP POST. Current
Development.json remains stale17-group-prevalidation text; update once actual
resume/newstatus is confirmed. Goal still INCOMPLETE, especially physical
pinch/lift/move success, original domain randomization/batched training, native
NPU backprop, and arm speed caps/PhysX equivalence. Do not mark complete.



## 2026-10-16: conservative pair batches and effective source actuator audit

User NPU usage question verified live worker/chip0 only, mesh1x1; utilization
not measured, no distributed physics. Previous turn was a verified wait on live
worker2701971. Continued original rollout from286 to365 controls/1460 physics
steps/7.30s. Explicit HTTP cancellation at a completed policy boundary preserved
checkpoint and all79 newly integrated control states. No success: pinch seen,
lift/move false. No CPU physical fallback.

New decplm_chunks compiler/reference/native path preserves all2402 candidates
and original7757 contact slots. Static8-pair batches, including padded final
batches; CPU88fixtures across16supported groups PASS. Every AABB-positive pair
is retained, omitted contacts outside conservative margin. Binary-coded masks
exercise all409dispatch outputs in15patterns. Initial slice-dispatch version
passed native15patterns +6g15calls, archived as native.previous.json.

Current dispatch uses a static409x2402 FP32 membership matvec and current flat2D
lowering, avoiding hundreds of slice launches. CPU15patterns PASS, native15
patterns PASS; warmed native dispatcher ~3.8–6.0ms (first ~1.26s includes JIT).
No end-to-end speed claim; current path is NOT integrated into NpuWorld.
Added13diagnostic overlap fixtures, one in every originalg15pair-ID batch.
Native changing-ID execution passed21comparisons (3repeats) before FAIL at
pair-ids-005: distance4.2e-9m, contact position.014m and frame.0602 mismatch.
Failure arrays saved BEFORE assertion. Gate remains original1e-4; no tolerance
relaxation. Added CPU checker tests rejecting duplicate/missing contacts and
nonfinite inactive entries. Combined checker/HTTP tests15PASS.

IMPORTANT: Existing WHOLE104-pair nativeg15 at the identical failed fixture
produced output EXACTLY equal to the8-pair kernel (all three max errors0), and
also differs from CPU. Thus this failure is not introduced by batching.
Deep centered symmetric overlap suggests tied SAT axes / FP32 selection, but
that causal diagnosis is unproven. whole-group-tie-diagnostic.json records it.
No production contact law changed, no task physics state was scripted.

Effective original finetuning SceneCfg.__post_init__ overrides asset limits:
arm150deg/s (2.61799rad/s), torque9.8Nm, PD200/25. All12compiled actuators
already match effort/PD; prior100deg/s audit was an obsolete asset baseline.
New source AST audit includes source/model hashes and explicit unsupported
velocity constraint. Actual286→365 recorded qvel max.410811rad/s, no samples
exceed150deg/s; this does NOT prove within-substep/global speed enforcement.
Source project untouched. Native CPU learner route remains limited as before.

Original task resumed via HTTP as policy-98341817b4704923, PID2734766, from365
toward750; verify authoritative process/status before further actions. Owned
FastAPI8010 nowPID2736042; source service8000 untouched. Dashboard has current
CPU88, failed native batching gate, effective150deg/s/9.8Nm audit; browser no JS
errors, screenshot dashboard-chunk-actuator-audit.png.

NEXT IMPORTANT CHECK: Existing broadphase source still contains rank3 membership
[185,2402,1]; it was NOT reexported with the2D dot lowering that fixed compact
constraints this session. legacy-reduction-audit.json records exact graph hash
and observed shape; no causal claim about trace corruption. Regenerate current
2D broadphase and run native bits + all-program/long integrated trace tests
before restoring capture. Also audit other old exported graphs for the same
legacy reduction. This may matter more than batching for both fidelity/perf.

Goal remains ACTIVE and INCOMPLETE: full pinch/lift/move success, speed-limit
constraint, original randomized/batched training, NPU backprop, full Isaac Kit
and PhysX equivalence remain unresolved. Do not declare completion from these
isolated diagnostics.


## 2026-10-16: regenerated flat-2D dynamics and corrected lift evidence

Previous turn classified PROGRESS: conservative chunk tooling, native
comparisons, source actuator audit and actual NPU trajectory advance.
At turn start policy-98341817b4704923 PID2734766 was authoritatively live.
It advanced to405, then stopped explicitly at a completed control boundary
for native backend work. Physical state was preserved.

Added isolated flat2d broadphase/pipeline/implicit directories and explicit
variant gates; legacy programs stay intact. Full original2402pairs/185groups
and7757contact slots remain. Broadphase CPU5fixtures include actual prior
trace-failure53 and contact286 states, independently checked against AABBs.
New export has no legacy[185,2402,1] membership shape; native50checks PASS.
Static audit also found legacy rank3 reductions in fwd_velocity, fwd_actuation,
fwd_acceleration and implicit. All8pipeline stages reexported with current
2D lowerings. First native attempt stopped on missing source-profile CPU
reference files BEFORE numerical execution; driver automatically resumed
original task as policy-b359e87255254c9e. Generated NEW source-profile CPU
references for3conditions plus implicit from the current model, not copied
old-profile arrays. Original task reached417/1668physicssteps/8.34s.

Restarted gates after references were complete: all8pipeline stages in each
of3conditions PASS against CPU/C and force balance (residuals9.88e-8,3.26e-7,
2.56e-7). Implicit native PASS. Flat2D connected8physicalsteps PASS, maximum
position2.126e-8m and velocity1.082e-6, all8native broadphase bit audits exact.
All-program kinematic retained trace replay100cycles PASS, including every
prepared collision/Newton/policy/controller program between checks. Native
full task resumed417→439 as policy-76c47a1a671f4d38, with88actual physics
steps independently audited. This is not a213step integrated proof yet.

New read-only BroadphaseOracle caches static metadata and rejects any wrong
NPU bit BEFORE contact assembly. It never substitutes CPU bits or computes
physics results for the engine. Physics no-readback guard remains around
both native portions of each step. API permits experimental BP capture only
with flat2d plus explicit audit. Normal launch defaults now flat2d dynamics/
broadphase, BP UNCAPTURED and audit OFF. Native model/graph SHA gates and
3case/implicit validation apply to selected variants.

CRITICAL TASK METRIC FIX: source env.state_summary mislabeled body-root Z as
box_bottom_height. Static independent C geometry at real417 NPU qpos showed
pad gaps.185–.256m, only floor/payload contact, and true lowest point
-3.189e-5m, despite reported root height.190468m. Native generalized payload
contact force z9.79952N also supports resting on floor. The payload had tipped
90deg. Thus previous statements about raised bottom height were incorrect;
no task completion was ever declared and lift/move flags were still false.

New decplm_task_metrics measures collision box's LOWEST world-space corner
from synchronized NPU geom poses. Transport uses its CENTER, excluding
root movement caused only by rotation. CPU transform is read-only evaluation,
not CPU physical integration/FK. Success contract now
payload-box-lowest-corner-and-center-v1. Legacy physical checkpoints resume
without state changes, but old lift/move success credit/hold timer are discarded;
pinch evidence can remain. Historical web records are labeled origin height,
new ones lowest point. Added rotated-resting-box and all8corners/randomrotation
regressions plus legacy-credit migration tests.

Actual worker now policy-52c48d2d5c8e4b3f, PID2776094, resumed439→750 with
flat2d dynamics/broadphase, BP trace+independent diagnostic audit. Last seen
449/8.98s, true bottom-.000210m, root.190297m, pads0/0, no lift/move. Verify
authoritative status/PID before acting; do not restart a live process on timeout.
Owned FastAPI8010 PID2776061 needs reload only for latest default changes,
not workers. Source service8000/source project/other31NPUs untouched.

PhysX official pinned reference sources fetched at commit
b97365c6ddb32fda8469bc788ec18024862b0368 to outputs/tt_isaac/physx_reference.
Original SDK version parity not established. Source velocity limiter computes
an impulse using reciprocal articulated response and propagates it through
links; simply clipping qvel would omit coupling. No speed solver implemented
yet. Record velocity-limit-source-audit.json. Still incomplete full physical
pinch/lift/move, original randomized/batched learning, velocity constraints and
PhysX/Isaac application scope. Goal stays active; no completion claim.

Latest authoritative check: worker2776094 live, 502 controls/10.04s, 252 CONSECUTIVE actual physics-step native broadphase checks passed in this worker (past old213step trigger count, different pose/graph context; not universal proof). True bottom -0.00005147m, root 0.191271m, pads0/0; no lift/move. Physical worker continues to750. Final combined CPU gate31PASS, browser current lowest-point label/100trace result/no JS errors PASS. Web8010 nowPID2785834; API defaults confirmed flat2d/flat2d with BP capture+audit OFF for ordinary launches. Current worker explicitly retains BP capture+audit ON. No goal completion.


## 2026-10-16: coupled native joint-speed constraints

Previous goal turn was PROGRESS. Confirmed physical worker2776094 live at504
controls, then let it run to750/15s without restarting it. Terminal result
policy-52c48d2d5c8e4b3f: task_success/lift/move FALSE, pinch TRUE; true payload
lowest point -2.766e-5m, root.190983m, pads0/0. The object is resting on its
side. Successful kernel gates did NOT imply original task success.

New jax_velocity_limits.py implements the constrained kinetic projection
min (v-v_free).T M (v-v_free)/2 with36 authored joint-speed bounds. The source
finetuning arm override is150deg/s, leg motor bound30rad/s. Inverse articulated
mass response propagates internal joint impulses through all54generalized
velocities, including floating bases. Dual-coordinate sweeps relax old row
impulses, check a complementarity fixed point, and reconstruct velocity from
the fixed free velocity to avoid accumulated spurious momentum. Initial
18DOF conservation test exposed incremental-rounding drift; fixed reconstruction
and correct FP32 input/reference typing resolved it without relaxing its gate.
CPU analytic/coupled/BVLS/energy/inactive tests3PASS. No source project edits.

CPU full original model3cases PASS, including ACTUAL recorded native velocity
excess3.617882rad/s at oldcontrol124. Output2.617993832rad/s; independent
BVLS agreement2.01e-8. Multiple-active stress11.397rad/s→sourcebound within
1.43e-6,29sweeps. Position integration checked independently with C
mj_integratePos. CPU references and native programs include original implicit
velocity prediction, need flag, inverse mass response, dual sweep, advance and
reaction/qacc recording. Runtime physics uses only emitted native TTNN graphs;
only UINT32 branch/loop flags reach host. Warm samples are identity/selector
arrays, never runtime physical mass/velocity substitutions.

NPU native3cases PASS. Actual-excess velocity oracle error4.61e-8, relative
force balance1.43e-8; stress oracle error1.43e-6, force balance3.73e-6. Active
advance fixtures match independent CPU poses/impulse reactions, maximum
position error1.19e-7. Source, graph and model hashes plus source-authored limit
values guard loading. Original implicit with inactive limits is preserved.
Connected8NPUphysical steps PASS, compared with C and read-only broadphase
oracle; initial test has ZERO active speed clamps (do not overclaim it proves
live active contacts). Native isolated actual-excess/stress fixtures exercised
active impulses. All joint-speed reactions are internal generalized impulses;
payload state is never scripted.

IMPORTANT SCOPE: this is a POST-IMPLICIT mass-metric impulse projection. It
does not interleave speed constraints with PhysX contact/drive iterations.
That simultaneous-solver equivalence remains FALSE/unverified. Policy name
coupled-mass-metric-joint-speed-v1; tolerance5e-6rad/s. Do not claim exact
PhysX/Isaac Kit compatibility from these gates.

Checkpoint physics contract now includes joint_speed_limits; old absent field
means none. Continuing an old-law trajectory with speed constraints (or vice
versa) is rejected. Added boundary regression. API joint_speed_limits defaults
FALSE and requires its own connected gate; fresh experiment usesTRUE.
Evaluation metadata reports actual optional speed policy/counters. Source
DecplmNpuEnv file was NOT edited, preserving original source provenance.
CPU HTTP/checkpoint/true-height/read-only-audit suite25PASS; CPU JAX3PASS.
Native fresh evaluator and base pipeline still use same original policies.

Owned supervisor decplm_velocity_validate PID2809857/session18284 waited for
the confirmed live750-control worker to finish, then waited for its actual
process cleanup. It would stop on cancellation/failure (no surprise replacement
after user cancellation). It exported5native programs, passed native +connected
gates, and HTTP-launched FRESH policy-8582c1620d3643aa, PID2818949, controls0→750.
Supervisor is TERMINAL/validated. Old worker2776094 is terminal. Latest known
fresh71controls/1.42s, cap enabled, active_steps0 (not yet exceedingbound),
no runtime error, full task success unverified. Verify actual status/PID before
acting. Sole compute chip0. Source service8000/other31devices untouched.

Owned FastAPI8010 PID2813296 loads current API speed field/gates/status. Browser
shows150deg/s applied, native PASS and no JS errors, screenshot
dashboard-speedlimits-fresh.png. New audit joint-speed-implementation-audit.json
keeps current implementation separate from older source-reference snapshot.
Goal ACTIVE/INCOMPLETE: actual pinch→lift→move still not achieved.

Authoritative later observation: fresh worker2818949 remains LIVE, 134 controls/2.68s, no error. Speed projection has ACTUALLY ACTIVATED in 61 physical steps; 170 sweeps total, maximum 24 per activation. At127 both wrists measured -2.617993832rad/s in actual checkpoint, not only reference fixtures. Last force/bottom: [85.78264001538211, 119.10636242865914]N, 0.17250484m. Full task success remains False. Current web8010PID2813296; supervisor2809857 is terminal, active experiment PID2818949. Continue this handle; goal not complete.


## 2026-10-16: g107 at actual speed-constrained lift onset

Authoritative correction to the previous live observation: worker2818949 is
TERMINAL/failed, policy-8582c1620d3643aa at134 completed controls/536 physics
steps. It rejected the newly active original shape group g107 before the next
physical integration. Complete134 checkpoint preserves the exact observation
histories and0.02s true-height hold. Lowest payload corner0.172504843m, pad
forces85.78264/119.10636N. Independent read-only C FK on actual NPU checkpoint
yields0.172504840m (3.142e-9m error). This verifies true height, NOT sustained
lift or movement success. Runtime speed limit activated61steps/170sweeps, max24.

g107 contains all3 original Head_upper/Link5 mesh pairs (12contact slots).
Actual AABB broadphase and independent oracle agree. Actual SAT has no contact
for these candidates; we still implement the complete group, never skip pairs.
Six CPU/native fixtures PASS. New compact solver18groups/3206slots/9654rows
passes native fixture validation. Actual-pose fixed assembly PASS: all7757
original slots exactly match each active narrowphase buffer or inactive default,
including individual/all/alternating/actual group patterns; no recapture.
Driver2832800 is live, world8-step child2843807 live at last inspection. Driver
will resume134 only after that gate passes, with speed law unchanged and
read-only broadphase auditing. It will stop on any gate failure. Sole open
compute device verified /dev/tenstorrent/0, TT_VISIBLE_DEVICES=0.

Owned web8010 nowPID2838351. Source8000 untouched. Full goal remains ACTIVE,
including original randomized/batched training and unverified PhysX contact/
drive/speed simultaneous equivalence. No Isaac Kit/RTX execution claim.

## 2026-10-16: actual control135 failure, manifold v2 and Newton convergence

Previous resource-status turn was a VERIFIED WAIT: live world child2843807 used
TT_VISIBLE_DEVICES=0 and only /dev/tenstorrent/0 was open. This goal turn is
PROGRESS. g107 driver2832800 finished all seven gates, including full exact
assembly and8 connected physical steps, and HTTP-resumed134 as
policy-130b6055916e4543/PID2845583. That process is now TERMINAL/terminated at
135controls/540physicssteps, NOT a successful task. True lowest corner0.3088958m,
final pad forces0/23.8701N, maximum continuous elevated pinch0.02s. Both robots'
pad/head self-collision triggered the original termination. No termination or
candidate filtering was disabled. Old134 checkpoint remains immutable.

New decplm_trajectory_audit.py audits every saved control and complete resume
prefix with independent C kinematics/eight corners and recorded native pad
forces. It checks continuous hold, commanded displacement, finite states,
control clocks, early termination, authored control-boundary speed limits, and
reported success. Actual135-control audit PASS for record consistency and
FAIL for task/lift/move (pinchTRUE); height error3.97e-8m, maximum observed speed
excess1.43e-6rad/s. It is NOT an independent force solve or full-substep speed
check. JSON records original v1 physics contract. Three meaningful CPU tests
cover sideways-root false lift, interrupted holds, command direction and broken
control continuity. Artifact/status/download available in FastAPI.

Web resume now preserves selected execution_configuration, including speed law,
flat2d variants and audit. Previously it silently omitted the speed field and
would get422 on a speed-limited checkpoint. Read-only Playwright intercepted the
POST and verified correct arguments; no task was launched by that UI test.
Audit display/download and no page errors PASS. HTTP/checkpoint/audit suite24PASS.
Latest owned web8010PID2881961, source8000 and other31NPUs untouched.

New decplm_failure_probe.py replayed actual parent134 through exactly one original
policy control, with native physics guard, and stored every537:540 native
substep's narrowphases, full forces, compact Newton inputs/outputs and body-pair
forces under failure-probe/policy-8582c1620d3643aa. Its final qpos/qvel were
BIT-EXACT to actual terminated135 checkpoint. No scripted motion, host physical
stepping or task success credit. Probe PID2850040 TERMINAL/recorded.

Offline decplm_failure_reference.py checked every active group and last solver
iteration. Most ports matched; g14/g21 had mismatched duplicate-point counts.
The apparent1.9mm contact-position mismatch was a different repeated endpoint,
not a1.9mm vertex transform error: clipping the same endpoint differed by
~1.5e-8m and sometimes depth/frame few ulps, defeating exact equality.
Independent C distances also confirmed the actual pad/head overlap. Old force
solver540 declared convergence with independent relative force residual5.6e-4;
its CPU-last-iteration counterpart also had a large gradient. Full diagnostic
reference FAILED and remains preserved. Standalone flat2d-only reexports of
those groups also failed, proving reduction flattening alone is insufficient.
Those failed candidate graphs are NOT integrated.

jax_manifold now uses POLICY unique-fp32-points-v2, comparing position, depth
AND complete friction frame within8FP32eps at per-coordinate scale(minimum1),
about0.954micrometers in this scene. This explicitly changes physical checkpoint
contract; MUST start a FRESH task after native gates, never resume v1 state.
Tests preserve5micrometer-separated points/distinct depths/frames and eliminate
actual rounded duplicate endpoints. Six manifold unit tests PASS. Initial
problematic g14/g21 groups each PASS all9 native cases (including four actual
substep geometries). NpuWorld also now checks box/box manifold policy, not only
meshes. Old source/graphs/metadata archived history/pre-fp32-manifold-v2. Note
archived jax_newton.py was the first experimental delta revision; actual old
runtime baseline is the archived compact/newton emitted graph and native arrays.

jax_newton POLICY stable-objective-delta-balanced-v1 preserves the elliptic
cone law/Hessian, but evaluates candidate objective differences using direct
J@step and factored quadratic differences. For middle cones, norm differences
use expanded squared-length increments, avoiding cancellation. A first delta
implementation still failed real cases and was replaced; do NOT treat its old
reference log as a pass. The corrected current CPU probe passes537:540 in5/6/6/6
iterations with independent force residual1.20e-6/3.09e-6/1.45e-6/1.36e-6.
A flat objective cannot stop unless relative force balance<1e-4 (same existing
physics gate). Two line-search/cone-potential unit tests PASS, including an
improvement lost by subtracting large FP32 energies. Offline float64 dense
Newton diagnostics at actual systems match current CPU qacc within0.0057 and
forces within0.00056; original540 qacc error0.43 drops to0.00188. Float64 results
are diagnostics only and never enter runtime. Current CPU probe source hash is
6f9a4931ddf7168c8cb2400c164a6fd444d54106c90bfed41a940693c33e0a7c.

LIVE regeneration driver2865521/session59480 is exporting/validating all17
changed narrowphase groups (g5 sphere group unchanged). File
source_nominal/decplm/manifold-v2-repair.json records every child/exit. At last
inspection it reached g24 export (34 completed stages). Verify actual child PID
and source status before acting. It STOPS on any failed gate; do not loosen
criteria/drop groups. Source .decplm_collision now supports isolated flat2d
candidate directories and --recorded-probe CPU fixtures; default runtime path
is being regenerated with v2, while failed flat2d-only variants stay separate.

LIVE integration supervisor2881791/session51970 actually polls the live upstream
PID (last confirmed2865521) and waits for narrowphases_validated. File
manifold-v2-integration.json tracks its verified wait/child. It will sequentially:
compact CPU reference/export/native3repeats; actual four-step Newton native
probe; exact fixed assembly; connected8 with speed limits ON and OFF; only then
HTTP-launch a FRESH750-control original task with speed limitsTRUE, flat2d both,
read-only broadphase auditTRUE, BPcaptureFALSE. It updates latest-hull-rollout.
It stops on ANY failure and never auto-resumes old physical law or terminated
135 state. All exports/runtime remain sole chip0. Compact and API now require
current manifold/solver policy tags alongside native graph hashes; stale
connected gates cannot approve a new physics law. decplm_newton_probe.py has
CPU/native CLI and rejects a changed CPU solver source before native tests.

Dashboard now exposes manifold repair/integration and actual Newton gate,
plus previous true failure/audit. Development JSON documents fresh-run
requirement. Full goal ACTIVE/INCOMPLETE: actual sustained pinch/lift/move still
unachieved; simultaneous PhysX contact/drive/speed equivalence, original
randomized/batched learning and NPU learner/backprop remain unverified. Kit/RTX
not running. Current CPU rendering uses actual NPU geometry.


2026-10-16 20:53 UTC — coupled endpoint drives integrated; fresh original task live
Previous goal turn classified verified wait/evidence: actual loaded trace process
2970955 was inspected live and chip0-only descriptor/environment confirmed. It
subsequently finished successfully (all4 loaded contact matrices PASS).

All17 manifold-v2 groups/151native cases, stable-objective Newton actual537:540,
compact3repeats, fixed7757slot assembly and original initial8 capsON/OFF passed.
Fresh v2 legacy task policy-e357b11e0015436e still TERMINATED135controls/540steps
by pad/head selfcollision: truecorner.30881561m, pads0/22.2686N, hold.02s,
pinchTRUE lift/move/taskFALSE. Independent full trajectory audit consistent.
Therefore numeric repair alone did NOT solve task. Never resume terminated run.

Separate CPU PhysX0.6.3 reference (original read-only scene/assets/policies,
nominal1kg,seed42,no noise, commandheight.2 then vx.15after5s) completed750/15s
in26.39wallseconds: reference_task_successTRUE, held11.16s, finalcorner.14379182m,
transport.5138911m. This is GOLDEN REFERENCE ONLY; NPU/IsaacKit successFALSE.
Native-state/next-native-action PhysX probes128/133/134 start<3e-7m errors, show
large one-control differences:134→135 native selfcollision vs CPU no collision.

Actual v2 native implicit force reconstruction finds47.5268Nm effective motor
torque despite9.8Nm source cap: old MJX clips instantaneous drive then applies
full implicit kd even while saturated. New jax_implicit_drive + jax_coupled_drive
solve bounded implicit endpoint drives, elliptic contacts,36joint speed bounds
simultaneously. Primal full54D Hessian box QP replaces failed dualGS. Stable
Huber/cone objective deltas, independent residual gates remain strict.
Policy coupled-contact-implicit-drive-speed-v1. All4 real537:540 CPU/NATIVE PASS,
torques<=9.80000019,speedexcess<=2.38e-7,forces~1e-6relative. TT proposal ABI
prunes free input: contract selection[0,1,2,4,5,6,7,8,9] required.

NpuWorld optional TT_ISAAC_COUPLED_DRIVES=1 requires speedlimits andflat2d.
Runtime guards graph/source/model hashes. Independent connected8step C mass,
forces,Jacobian,contact targets/weights,position integration comparisons PASS;
initial8unloaded, actual4matrices separately cover loaded behavior.
Full-world loaded trace gate PASS pid2970955, allocation trackingON. Earlier
probe failed because test fixture GPU uploads after capture overlap scratch;
FIXED by releasing traces, retaining all4fixture tensor sets, recapturing.
Never disable allocation tracking/corruptible scopes. No runtime physics CPU
fallback; only flags/scalars read inside solver. Fixture matrices grant NOtask
credit. Contact law remains MJX elliptic, NOT PhysX TGS. Maxdepenetration1m/s,
payload contactoffset1e-5 and material combine equivalence remain unmapped.

Checkpoint contract now rejects legacy/coupled continuation in either direction.
API coupled_drives flag validates current connected+loadedtrace gates, requires
caps/flat2d. extra=forbid rejects misspelled fields. Owned8010server restarted
and OpenAPI checked BEFORE launching new experiment. Source8000 untouched.
LIVE fresh task policy-c20d28a06f59491a PID2973600, requested750controls, render25,
coupled_drivesTRUE,joint_speed_limitsTRUE,flat2d both,auditTRUE,BPtraceFALSE.
No old-state continuation. Verify actual PID/status/log before any action.
Latest-hull-rollout updated. Dashboard now selects coupled path by default,
explicit legacy comparison option, gates and per-run law shown.30 CPU HTTP/RSL/
checkpoint/comparison tests PASS. All work remains soleNPU0. Original protected
project files unchanged. Full goal ACTIVE: NPU actual task still unverified;
randomized/batched learning/NPU backprop/IsaacKitRTX incomplete.

2026-10-16 20:58 UTC — live coupled trajectory and read-only boundaries
Task policy-c20d28a06f59491a PID2973600 actually running128controls, original
selfcollision ON, full model and originalpolicies. No pad forces yet (oldlegacy
pinched116): bounded drives change actual approach timing. Native logged
CPUfallbackFALSE, coupledsteps512, allworldprograms traceexceptBP/audit.
Read-only boundary watcher PID2977147/session86741 preserves actual atomic
checkpoints starting43 to run/boundaries/control-N.npz, reportsboundary-audit.json.
Currently86samples43:128 with torquepeak9.8000001907Nm andspeedexcess0.
No independent substep force claim; missingcontrols1:42 stay explicit.
New tt_isaac.decplm_boundary_watch never openshardware ormodifiestaskstate.
Updated physx_state_probe --run reads these native snapshots, requiresadjacent
controls/samerun/currentmodel and records input hashes/newpolicy. CPUprobe60→61
passes stateassignment1.5e-7; no contacts orfailure; maxqposdiff.00617inlegs,
maxqveldiff.06041. NoNPUcredit. SDKadapter zeroes legstiffness/damping and
applies original explicitDCtorque eachsubstep: USD authoredlegdrive notactive.
Latest8010PID2978310 exposes boundeddrivegates, boundaryaudit summary and
physicalbackendselector. BrowseractualPASSnoJSerrors; screenshot
dashboard-coupled-drive-active.png. GUIcoupledselected,disabledwhiletasklive.
Original source8000 untouched; all31otherNPUsunused.

2026-10-16 21:05 UTC — FIRST actual native pinch→lift→move predicates achieved
LIVE fresh coupled original task policy-c20d28a06f59491a PID2973600 running333
controls/6.66s (still targeting750/15s). Firstpinch129/2.58s, lift25consecutive
controls criterion at176/3.52s, firstmove297/5.94s: true lowestcorner.21963108m,
padforces24.679/24.311N, liftedhold2.92s, commanddirectionprojection.10117123m.
At333 corner.20289587m, projection.19225656m, liftedhold3.64s. No termination.
Original model/weights/commands, both policies+PD/contact/dynamics on soleNPU0;
selfcollision ON, no scripts/physicalstateinjection/physicsCPUfallback. This is
actual task evidence, not a fixture or the separate CPU reference.

Do NOT yet claim stopped full750 trajectory audit or full goal achieved.
states.npz is written at terminal; all-control independent C geometry/success
audit must run after worker PID is actually terminal. Globalstatus deliberately
waits stopped matching trajectory-audit, rather than live flags orCPUreference.
New verified_nominal_runs() helper +2 meaningfultests reject CPUbackend,live,
failed,mismatchedrun/counters/physicslaw/shape/rootheightcredit. full_npu_task_ready
remainsFALSE, learning/Isaacfeatures stillincomplete.

Actual native saved-boundary watcherPID2977147/session86741 remainslive (first43,
missing1:42explicit, then consecutive). Peakmotor9.8000001907Nm,speedexcess0
through291(all249sampledPASS). These recordedforces are actualmotorforce,
notreconstructed oldeffective torque. A read-only Cgeometry window43:201
PASS (159poses,heightmaxerr6.56e-8m,liftedhold1s), stored at
rollout/live-lift-window-audit.json. This PARTIALwindow grants nofullruncredit.
CPUPhysX same-native-state134→135 diagnostic newcoupled: initialerrors<2.2e-7,
nativepads8.579/8.574N vsCPU1.398/3.015N, noCPUcollision, qposdiff.03253,
qveldiff2.6196. Therefore task improvement doesNOTestablishPhysXequivalence.

Ownedweb8010nowPID2984249 (source8000untouched). Real browser noJSerrors,
liftwindowevidence+boundaryJSONdownloadPASS. Addedactualobservedpinch/lift/move
line; currentframecaption saysconditionsfulfilled instead ofunearnedfullyaudited
success. NewtasksuccessglobalrequiresstoppedoriginalNPUrun+matchingfullaudit.
README documentsnewbackend, bounded9.8Nm,CPUgoldreferenceandremaininggaps.
Next: inspect actualPID2973600status/log before any action; let750attemptfinish.
Ifterminal, run TT_ISAAC_DATA=.../source_nominal .venv/bin/python
-m tt_isaac.decplm_trajectory_audit --run policy-c20d28a06f59491a, inspectall
controls/corners/hold/projection/speedbounds. Do notresume ifterminated. Watcher
willfinishonceactualworkerexits; do notkillactiveworker/restartonobservationtimeout.
GoalremainsACTIVE: originalrandomized/batchedtraining,NPUlearner/backprop,
PhysXdepenetration/contactoffset/materialTGSfidelity,Kit/RTX remainincomplete.

2026-10-16 21:16 UTC — original learner tensor port prepared while full evaluation continues
Previous goal turn is PROGRESS: original native task first achieved all three
predicates, newcoupledbackendintegrated, actualcheckpoints saved, webupdated.
This turn revalidated exactworker2973600 live (no timeout/restart), original
sourcepolicy/livecoupledtrajectory still nativechip0. Atlatestinspection 493
controls, projection 0.6478988667194301m, liftedhold 6.839999999999942s.
Newactiveg26/g137 convexgroups raise walltime~7s/control (allpairsinactivegroup
stillcomputed); solveriterations remainnormal, noCPUphysicsrollback. DoNOT
restart or count a slower observation as terminal. Source8000 untouched.

New LearnerCapture records actualoriginalPPO minibatches, clippedgradients,
parameters andAdam moments/counters, preservingoriginalgenerator/backward/
clipping/optimizer. decplm_train --capture-learner-batches opt-in, records
execution_configuration/newcoupledmetadata, requirescurrentconnected/loaded
gates. Sourcehashincludesrecorder. NoNPUenv/provenancecodeeditedduringliveeval.
OriginalPPO recorder-vs-unrecorded test verifiesbitexactparameters,Adammoments,
lossesandTorchRNG across20updates; nativeRSLtests+recorder6PASS (log
learner-capture-contract-tests.log).

Newjax_ppo dynamic54547parameter actor52→128²→9 /critic104→128²→1 andstd9,
PPOclippedloss/logprobs/entropy,backprop,per-paramnormglobalclip,Adamstates.
decplm_ppo reference/export/run gatesimplemented. NativeexportREQUIRES actual
originaltrainingonNPUphysics+CPUgradient/Adamcomparison; cannotuseoffline
observations toclaimtraining. Nativeexport/kernel NOT executed yet, device0busy.

Read-only offlinefixture native-observation-ppo-01 usesactualnative saved
observations297:321 andoriginalcheckpoint/optimizer; originalPPO samplednew
actionsDONOTdrive those recordedstates: OFFPOLICYNUMERICALFIXTUREONLY. It
executesoriginal20PPOupdates forindependentCPUJAXgradient/Adamgate,all20PASS.
Largesttestedclippedgraderror~1e-5, paramupdateerrors~3e-8. Source_is_native_
trainingFALSE,parenttraining_execution_verifiedFALSE. Exportguardverified
rejectsthisfixture. NO nativelearner/trainingcredit. ActualonpolicyNPUphysics
trainingcaptures arestillrequired. Maincpu-referencefile:
source_nominal/decplm/learner-fixtures/native-observation-ppo-01/learner-capture/reference.json.

LIVE sequentialfollowthrough supervisorPID2996144/session85211 is waitingon
CONFIRMEDactualevalPID2973600, recordsobservedPID/control every5s in
source_nominal/decplm/coupled-followthrough.json. It neverrestartsworker.
Afteractualevalexits, it runsfulltrajectoryindependentCaudit, requiresfinished
750controls+tasksuccess+auditPASS, THENlaunchesoriginalRSLrunner
runner-coupled-startup-01 withnewcoupledphysics+caps+flat2d+audit+allocation
trackingallON,1iteration24rolloutsteps/20updates, sourceadapterstartup/noise
sampling/default randominitialepisodeclock, capturelearnerON. No nominal-init
or748counter-resetdiagnostic. StillexplicitTorchCPUlearner/sampler; native
physics/lowerpolicy/controller/FK. DRphysicalproperties/batchedscenesmissing.
Itthen runsactualPPOCPUreference via.venv-mjx. ANYfailurestops; inspectlog.
DoNOTlaunchcompetingnativejobwhileevaluation/trainingactualPIDlive.
Ifsupervisorstatechecked, nativePPOexport/run areNEXT (supervisordoesnotyet
launchthese): use.venv-mjx python -m tt_isaac.decplm_ppo export --capture
.../training/runner-coupled-startup-01/learner-capture, then.venv python same
module run. Onlyafteractualnative20casesPASS connectlearnerbackprop/Adam.

Owned8010webnowPID2999819 exposesfollowthrough/offlinePPOCPUgate/actualfuture
nativelearnergates. GoalremainsACTIVE/full_npu_task_readyFALSE: full750eval
notyetclosed/audited; originalrandomized/batchedtraining,NPUlearnerconnection
andGAE/sampling,PhysXdepenetration/contactoffset/materialTGS,KitRTXremain.

2026-10-16T21:33:38.849119+00:00 — connected learner adapter prepared; full native evaluation remains live
Previous goal turn classifiedPROGRESS (actualCPU PPOport/recorder/gates and
sequential originaltrainingdriver), andactualeval/supervisor revalidatedlive.
Thisturn implements decplm_native_learner: originalrunner/storage/GAE retained;
PPOUpdateLoop usesoriginalminibatchgenerator/order, adaptiveKLschedule, exact
discarded Normal.sample CPU RNG consumption,20updates andoriginalmetrics.
IndependentCPUJAXengine comparescomplete20updatesequence againstoriginalPPO: 
params/moments/losses within1e-4,learningrateequal,RNGbitexact. Recorderstill
bitexactunchangedoriginalalgorithm. Native/gate/loop/RSL/HTTPsuite23PASS;
latestgate+loop4PASS aftercomplete-Adam/physics-backendconditions.

NativePPOEngine requiresactualnative-training gradient/Adamcombined+split20case
gates; rejectsrecurrent/RND/teacher/aux/symmetry/distributed/unrecognizedAdam,
weightdecay/amsgrad/frozenparams orchangedconfig/order. BlocksTorch.backward
andautograd.grad duringupdates. Nativegrad+Adam onsharedphysicalworld device0;
explicitCPUcomponents:rolloutsampling/storage/GAE/scalarLR/checkpointmirrors.
Persistentlearnerbuffers allocated onlyafterreleasingphysicstraces; recapture
aroundalllivebuffers withallocationtrackerON. Eachupdate preservesactual
physicaltime/qpos/qvel/stepcounter bitexact (nativechecknotrunyet).

jax_ppo nowexports separate gradient/Adam aswellascombinedupdate, unchanged
math. decplm_ppo export/run verifiesall3graphs andactualoriginal-training
fixtures. Offline20reference rerunPASS aftersourceschange. NativeNONEexecuted
yetdevice0stillbusy. NewCLI --learner-backend native-ttnn
--native-learner-capture PATH isGATEDbeforephysicalworldopens; defaultoriginal
CPUlearner remainsunchanged. Nativeactualupdateinput/outputrecords savedunder
training/native-learner-updates, decplm_native_learner_audit postrunindependent
CPUJAXcomparesall20updates andbitexactparams/momentscontinuity. Onlystopped
native-physics+native-learner withmatchingfullaudit earnsNativelearnercredit.
NocreditfromCPUorwrongrun/counters. FullNPUtrainingnotclaimedyet.

Actualeval policy-c20d28a06f59491a PID2973600 stillLIVE, last 605/750.
Importantlatebehavior: continuouslift7.18s through510, losesleftpad511, both512,
briefregrip518/523/531, payloadfallsbelow8cm535andrestsgroundby~550. Prior
297movecriteria remainlatchedTRUE, butlong-termholdingfailed. Needpreservethis
infulltrajectoryaudit/report; doNOTdescribeascontinuousfull15slift.
Nativeclosed-loopruntime~8–13s/controlwithmanymeshgroups g15:g19/g24/g26/g27/
g137 broadphaseactive; full-task statefinite, capscheckerALLsampledPASS, noCPU
physicsfallback. Remainsolechip0; noother31chipsused.

Read-only CPUPhysX same-native-state/action probes510→511and511→512 complete: 
initialstateerrors<3e-7; CPUlosesbothpads(0/0N)too, Native0/3.514then0/0;
CPUbottom.177524/.175267m. Thisisolateddiagnosticcannotestablishcauseof
long-termtrajectorydrift/PhysXfrictionmemoryequivalence. NoNativeinjection.
Webnowexplicitlyseparates '실행 중 달성한...' latchedpredicates from
'현재 양 패드로 들어올림 미유지'. CPUprobes exposed; noJSerrors, browserPASS
screenshotdashboard-native-learner-wait-and-contact-loss.png.

LIVEoriginalfollowthroughPID2996144/session85211 waitingonexacteval2973600.
New LIVENativelearnerfollowthroughPID3018306/session69760 verifiesupstream
2996144actualcmdlinealiveevery5s; file native-learner-followthrough.json.
WhenupstreamCHECKED(i.e.750eval/CgeometryauditPASS +runner-coupled-startup-01
actualoriginalCPUlearner/NPUphysics24step20updates+actualPPOCPUgate):
Nativefollowthrough sequentiallyexports3PPOfunctions(.venv-mjx),runsall20
Nativekernels(.venv),requirescombined+splitPASS,THENrunsneworiginalRSLjob
runner-native-learner-01 usingNativePPOEngine1iteration,THENindependent
CPUaudit(.venv-mjx). ANYfailurestops andpreservesevidence; neverautomatically
restartsaneval orskipsagatedpredecessor. AllNPUsubprocesses0onlyphysicalmutex.
Log names coupled-actual-ppo-export/native.log,connected-native-learner-
training/audit.log; current actualhandles/JSON beforeaction.

Ownedweb8010PID3018721; source8000/projectfilesuntouched. READMEupdatedto
documentgatednativelearnerscope. GoalACTIVE: full750eval/auditpending,
nativekernel/connectedlearnerstillunverified, CPUrollouts/GAE/sampling,
originalphysicaldomainrandomization/batchedscenes, learned-policyNativeeval,
PhysXdepenetration/contactoffset/material/TGS,KitRTXremainincomplete.

2026-10-16T21:53:03.309943+00:00 — learned-checkpoint native evaluation path prepared
Previousgoalturn=PROGRESS (Nativelearneradapter,CPUsemanticgates,physXsame-state
probes,guardedsequentialNativeworkflow). Thisturnrevalidatedallactualprocess
handles, nojobtimeout/restart. Originaleval2973600 stillLIVE 707/750, task
predicateslatchedTRUE, payloadcurrentlyground/pads0/0. Preservecontactloss511
andmaxhold7.18s; nofulllongholdclaim. ActualSourceNPUenvcodeSHAmatchese621...
unchanged. Source8000/projectcodeuntouched, allNN/deviceworksolechip0.

Addedjax_dynamic_policy: sameoriginal52→128²→9 ELUactor withlivepacked54547
actor/critic/stdparametersinput. CPUreference3PASS (maxerr9.54e-7/3.81e-6/
9.54e-7) versusoriginalTorch model onactualsavednativeobservations: published
checkpoint,actualearlierlearned runner-native-reset-02 checkpoint, anddiagnostic
finalbias+.25 provingliveweightbinding. DiagnosticisNNfixtureonly,no task
credit. Nativecodegen/inferenceNOTexecutedyet(device0busy), Nativegate requires
actualGPUstorageandall3cases/biasdelta. Filesunder source_nominal/decplm/
dynamic-policy; kernel sourcehashesjax_dynamic_policy.py/jax_ppo.py.

LearnedPolicyNpuEnv (newmodule, notmodifyingprotecteddecplm_env) retainsfull
scene+originalNativephysicalstep/controller/lowerpolicy, overridesonlyupper
policy_step. Loadselectedoriginal-runner learnedcheckpoint, constructdynamic
NPUactor asadditionalProgram, releasetracesbeforepersistentparameter/input
slots, capturearoundallbuffers, initialactualselectedNNcomparedtoTorchonce
beforephysicalstep, verifyphysicaltime/qpos/qvel/stepcounterunchanged. All
runtimeupperactionsNative/CPUfallbackguarded; noCPUshadowactionsused. Actual
executionNOTvalidatedyet. ExistingfrozenupperProgramremainsunused/captured,
separatelearned_policy_runtime reportsactualdynamiccalls/graph/selection.

TrainingselectionrequiresfinishedactualoriginalNPU-physics training, supported
ELU/noempiricalnormalization/nooutputboundscale, existingimmutablemodel_latest.
NativelearnertrainingalsorequiresindependentconnectedlearnerauditPASS.
Descriptorrecords trainingID/checkpointSHA/parameterSHA/NativegraphSHA/adapterSHA.
Checkpointsaveoptionalpolicy_override, loadanddirectrestorerejectbaseline↔
learnedormismatchedcheckpoint/params/graph. Trajectoryauditalsoenforcesreport/
checkpointandresumeancestrypolicymatching. BaselineoldNonepolicyunchanged;
currentlyliveevalusesoldimportedcheckpoint/runfunctions anditsprovenance
remainsintact. FakeHTTPtestloaddouble initiallyrejectednewNonekwarg; fixed
productionbaselinepath toomitoptionalpolicykwargwhenNone. 28CPUcheckpoint/
learnedgate/trajectory/HTTPtestsPASS, includesactualsourcecompatibility.

CLIrollout --policy-training-run TRAINING_ID, HTTPpolicy_training_run, webactor
selectorimplemented (defaultoriginalpublished,learnedchoicesdisableduntil
Nativekernelgate). ResumepropagatesselectedpolicyID. Ownedweb8010nowPID3040506;
OpenAPInewfield+extraForbidverified, browserPASS noJSerrors, originalselected,
learnedoptiondisabled, activelaunchdisabled. Screenshotdashboard-learned-policy-
gated.png. fullNPUtaskreadyFALSE/nogreenNativelearnercredit.

LIVElearned-evalfollowthroughPID3034998/session46109 waitsactualNativelearner
supervisor3018306; file learned-policy-followthrough.json, verifiedliveowner
every5s. OnlyafterNativelearner+independentCPUauditCHECKED: exportdynamicactor
(.venv-mjx), Native3cases(.venv), HTTPfresh750controloriginaltask withactual
runner-native-learner-01 selectedcheckpoint, waitactualworker, independentfull
trajectoryaudit. Reportslearnedpolicyexecutionseparatelyfromtasksuccess and
fullgoal. Anyfailurestops; neverrestart/swapphysicalstate/silentlyuseoriginal
weights. Pendingchain: eval2973600→originaltraining/capture2996144→Native
PPOexport/gates/connectedtraining3018306→liveNNexport/learnedfulltask3034998.
DoNOTopencompetingdevice0jobwhilechainlive. InspectactualPIDs/JSON/logsnext.

Read-onlypotentialobservationcausecheck: PhysXActorObservation(profile=none,
pose_mode=continuous) returnsclean.copyunchanged, so CPUgoldcontinuouswrapper
doesNOTexplainNativeholdingloss. Noobservationlawchanged. PhysXlaw/TGS/
depenetration/contactoffset/materialequivalence remainsunverified. Fullgoal
ACTIVE: full750/auditpending; Nativelearner/learnedNativeevalunrun; original
physicaldomainrandomization/batchedscenes/CPUrollouts/GAE/KitRTX incomplete.

2026-10-16T22:05:17.064248+00:00 — FULL750 native evaluation audited; original training reveals missingg138
Previousgoalturn PROGRESS: dynamiclearnedupperkernel,checkpointpolicybinding,
API/selector,CPU3casesand28tests,actualsequentialpipeline. Thisturn VERIFIED
WAITonlive2973600 untilactualterminal (no restart), thenimportantNEWevidence.
Originaltask policy-c20d28a06f59491a FINISHED750controls/3000physicssteps/15s,
wall4066.062455s. Fulltrajectory-audit PASS750actualstates: pinchat129/2.58s,
lift176/3.52s, move297/5.94s atcorner.219631074m/projection.101171229m.
Maxhold7.18s, firstsupportloss511/10.22s, below8cm535/10.70s, firstground
540/10.80s (mincorner-.001862689m), finalcorner-2.737e-5m,pads0/0. Final
XYdisplacement.8534387m/projection.7724624m ISNOTcontinuouslysupportedtransport.
IndependentCcornermaxerr7.64e-8m,center3.23e-8m,speedexcess0,holdtimer6.48e-14s.
Newretention_events/final_lift_supported/lift_retained_to_episode_end fields
explicitlyseparateeverachievedtaskcriteria fromlateholdingfailure; 4audittests
PASSincludingearlierachievement+laterdrop. APIglobaltask_success nowTRUEfor
auditednominaleval; full_npu_task_readyFALSEandgoalACTIVE. NoPhysXTGSclaim.

Supervisor2996144 launchedactualoriginalRSLtraining runner-coupled-startup-01
PID3051217 afteraudit, withnormalstartup/noise/randomclock andoriginalPPO.
ItFAILED0completedphysics/0updates: initialrandomizedpose activates mesh-mesh
g138 notported. error MissingCollisionProgram:g138. Childactualprocessclosed.
All3followthroughcontrollers2996144/3018306/3034998 nowTERMINALFAILED, no
NativePPOfixture/exports/learnedevalexecuted. PreservefailureJSON/logs, never
silentlyskipcollision/nominalizestartuporfall backCPU.

g138 types[7,7],data_ids[12,15],3pairs×4slots,fullcontactstart7377:7389.
g137 existing12,14 occupies7365:7377. Compactcurrently18groups3206slots/
9654rows (36limits), excludesg138; needs3218slots/9690rows afteradd. Full
model7757contactslots/23307constraintrows/MJBunchanged. Neednarrowphase
CPU/nativePASS plusactualtrainingfailuregeometry, thencompactconstraints/
expand+coupleddrivegraphs/gates regenerated fornewlayout,connected/loaded
checks,thenFRESHoriginaltrainingresume(withnewID). Previousfull750proof
remainsvalidhistoricalevidence; doNOTrerun750merelybecausewatchtimedout.

Addedtrainingexceptdiagnostics actualgeom/qpos/qvel/ctrl/actions error-state
NPZ+required_collision_groups+failedstep. Originalrun01beforepatchhasNOerror
NPZ. Liveexactoriginaltrainingreproducer runner-coupled-startup-repro-01
session28393 is preparingworld (sameflags/seed42). It shouldfailg138 andsave
actualNativegeometry; inspectrealPID/log/statusbeforeaction, don'trestartlive.
Logcoupled-training-g138-repro.log. InparallelCPUg1385baselinefixtures
reference session24615/logsource-g138-reference.log islive. New
decplm_collision reference --recorded-training ID appendsactualstoppednative
trainingerrorgeometry; requiresfailednative/nofallbackreport. Nextappend
reproactualgeometry, export/nativeg138 onlyafterdevice0free.

Webstartupreservation nowchecksactiveoriginaltraining statusbeforeeval and
physicalmutex; UIevaluation/resumebuttondisabledforactiveTraining. read_training
validatesactual/proc/cmdlinemodule+ID torejectdead/reusedPID. Needrestartowned
web3040506 forupdatedbackend aftertests; source8000untouched. READMEleadnow
authoritativefull750success+retentionfailure, noearlier135legacyaslatest.
GoalACTIVE: alloriginaltraining/Nativelearner/learnedpolicyexecutionstill
unverifiedafterg138failure; newlayoutportsmustnotloosentestcriteria.

2026-10-16T22:15:45.724957+00:00 — g138actualnarrowphasePASS and expandedcompactintegrationLIVE
Trainingdiagnosticpatch initiallymissednumpyimport; exactrepro01failedg138
butdiagnostic_error=name'np'notdefinedandNOerror-state. Fixedimportplainly.
Repro02session78978/PID3061357 actuallyTERMINALfailedg138 atphysicsstep1,
error-state.npzNOWSAVED, diagnostic_errorNONE. Allfulloriginalsource/seed42
startup same; noCPUfallback. Actualg138pairs: robot0/Link2↔robot0/Link5,
robot0/Link2↔robot1/Link5,robot1/Link2↔robot1/Link5. ActualinitialAABB
positives havenopenetratingcontacts (0withinmargin), nevertheless needfull
Nativecontactsupport forfuturepose/contactstates.

g138CPU5baseline+1actualNPUtraininggeometry6fixturesPASS; exportsession4041
terminalsuccess; actualnative6session10731TERMINALPASS. Inactivepointposition
error1.4267m inactualcaseisnotaphysicalpointcomparison: distancesexact,
normalframes~1e-7, zeroactivecontacts; actualactivefixturesstrictcriteria
unchanged. reportcomponent-contact-g138-metal.jsonpassedTRUE6cases.
Logs source-g138-reference/export/actual-reference/actual-native.log.

Preservedoldcompact227MB/coupled81MBunderhistory/pre-training-g138, exact
18group recorded-layout savedcoupled-drive/recorded-contact-layout.json.
Newdecplm_contact_layout extendsactualhistoricalQP byoriginalglobalcontact
slotidentity, preservesALLoldJacobian/weight/target/frictionrows exactly and
addsidenticallyinactivezero rows; refusesremoved/relabelledslots, duplicate/
unsortedgroups, badrowcounts. Meaningfulrow-preservationtestPASS.
Coupledreference usesmappingonlywhennewncon differsfromactualold537:540
fixtures; thoseunportedgroupswerebroadphaseinactiveintheoldruntime. No
changedphysicsorforceinjection. Newg138adds12slots/36rows→3218/9690.

LIVEintegrationdriverPID3068360/session50689 (.decplm_g138_repair), report
training-g138-repair.json. Lastactualcheckphase compact-native.
19groupcompactCPUreferencealreadyPASS, exportchild3069965CONFIRMEDLIVE.
Itsequentiallyrebuildscompactreference/export/native3repeats; newcoupled
CPU/export/native4realQPcases; fixed7757slotassemblyatACTUALtrainingfailure
geometry(newassembly --training),connected8record/independentCPUcompare,
full-worldloadedtrace. Allocationtracking/diagnosticBPauditON,coupled+caps
+flat2dboth; allhardware0only. ANYfailurestops; inspectactualchild/report/log.
NoNativephysicaljobiscurrentlytraining; thisisbackendvalidationonly.

AfterALLgatespass, driverpreservesterminalfailed3controllerJSONsandlogs in
history/pre-training-g138, verifiesoldPIDsnotlive, removesonlyarchivedcurrent
reportpointers, launchesfreshcontrollerchain: coupled-followthroughwith
SAMESTOPPED/AUDITED750trajectory(nohourlongreplay) andNEWtrainingID
runner-coupled-startup-02; thenNativelearnerfollowthrough; thenlearnedeval
followthrough. ConfirmsnewactualPIDrecordbeforestartingdependent. Previous
failuresstayvisibleintrainingIDs01/repro01/repro02/history. Allfreshtraining
usesoriginalstartup,noinitialnominalization/skipcollisions.

API/GUIalsoreserveexecutionpathforliveoriginaltrainingbeforeGPUinit and
forliveg138repair. read_training checks/proc/module+ID forliveowner; meaningful
real-processCPUtestverifiesstartupreservationandterminaldetection. Combined
HTTP+retentiontests19PASS. Browserfull750auditedstate+10.22/10.80events+
trainingbusyPASS noJSerrors; screenshotdashboard-full750-audited-late-drop.png.
StatusactualPPOcapturepathnowtracksfollowedtrainingIDdynamically(instead01),
repairprogress/logsexposed. Owned8010webnowPID3070806(needbrowserverifynew
repairrow); source8000/projectsourceuntouched.
GoalACTIVE/fullreadyFALSE, onlynominaltaskpredicateexecutionverified: long
holdingfailed; originaltrainingstoppeduntilg138integration; Nativelearner/
learnedpolicyunrun; physicalDR/batching/CPUrollouts/GAE/PhysXTGS/Kitremain.

2026-10-16T22:20:53.107117+00:00 — expanded g138 constraints/native coupled solver verified; full learned-evaluation gate fixed
Live repair owner3068360 proceeded through compact CPU/export/native and coupled CPU/export/native without fallback. Expanded compact19groups/3218contactslots/9690rows passed51native contact-fixture comparisons (17x3), including g1383times and exact expansion of every force row into23307fullrows. Coupled native4actual537:540cases PASS with independent force balance<1e-4, endpoint arm torque/speed bounds and independent position integration. Actual full model SHA0534343551b29198c70fce5eb7db6f5fe3d4c6c0ca6d6e9572d4bb8067a8f36c unchanged54bodies118geoms/nq57/nv54/nu36; originalenvSHAe621d44e1b44054abdad414f8aff823de602adf3213fad3ab6d55a4293dd1893 unchanged. Current fixed-assembly child3079583 confirmed live on actual training failure geometry; no training02 yet. All repair child environments restrict TT_VISIBLE_DEVICES=0; checked actual device FDs only0 (tt-smi separately opens32 for monitoring).
Found and fixed learned-policy followthrough accepting a valid audit of a stopped prefix as evaluation_execution_verified. New verify_full_evaluation requires finished750controls/requested750/3000native physicssteps, native physics+policy/noCPUfallback, independent750controlaudit of matching run, exact selected-checkpoint descriptors across status/audit/runtime, preflight native inference PASS,>=751actualuppercalls, unchanged physics during attachment. Execution credit remains separate from task_success (a full failed-task evaluation can be honestly reported). CPU gate tests10PASS including failed/terminated/short/CPU/wrongcheckpoint cases. Followthrough not yet launched, so no active worker source changed; mathematical kernels/originalsource unchanged. Screenshot dashboard-g138-repair-and-full-eval.png inspected; repair row and full-eval late-drop state visible. Goal ACTIVE/fullreadyFALSE; actual originaltraining/nativelearner/learnedeval still pending remaining gates.

2026-10-16T22:27:04.025176+00:00 — g138 integration ALL10stages PASS; fresh original startup02 live
Repair3068360 TERMINAL state training_restarted after compact-reference/export/native, coupled-reference/export/native, fixed-assembly, connected-record/compare and loaded-trace all exit0. Actual initial failed-training geometry flags[g0,g24,g26,g137,g138] assembled exactly; ALL7757slots/26activationpatterns exact, captures unchanged. Expanded8connectedsteps pass independentC mass/smooth forces, pointJacobians/distances, scalar impedance, CPUcoupledsolve and independentpositionintegration. Loaded fullworld4actualQPcases PASS113.26s, maximum independent forcebalance2.79e-6 and qposerror7.86e-8m; torqueboundnoexcess/speedexcess2.38e-7. No tolerances weakened/fallback introduced.
Oldfailed3controllerJSON/logs archived history/pre-training-g138. NEW livecoupled-followthrough3087458, nativelearnerfollowthrough3087460, learnedpolicyfollowthrough3087462. Fresh actualtraining runner-coupled-startup-02 child3087466 confirmedlive initializing, originalseed42/normalstartup/capturelearnerbatches. Do NOT restart it on observation expiry; nextinspect actualPID/status/log. Existingfull750auditednominaltrajectory reused, no replay. All0 only. Nativelearneractualstillpending predecessor.
New learned-evaluationfull750/3000gate additionally preserves audited partial evidence before rejecting incompleteexecution, and handles absentpolicydescriptor. UIlearnedframecaptionnow namesselectedlearnedvsreleasedcheckpoint; learnerstatususesindependentactualverificationinsteadpermanentunfinishedtext. Browserreal8010PASS/noJSerrors, startdisabledrepairlive, nominaltaskTRUE/fullreadyFALSE, retentionloss10.22s/ground10.80s; screenshotdashboard-full-evaluation-gates.png. Originalsource/8000untouched. GoalACTIVE, fullIsaac/PhysX/DR/batching and nativelearner/learnedeval requirements remain.

2026-10-16T22:35:38.957455+00:00 — original coupled training02 COMPLETE; actual native PPO20gates PASS after packed-vector AD fix
runner-coupled-startup-02 PID3087466 TERMINALfinished, originalnormalstartup/seed42/1iteration, 24controls/96NPUphysicssteps,20originalTorchCPUoptimizerupdates, noresets, wall297.375s. training_execution_verifiedTRUE, physics_cpu_fallbackFALSE, nativelearnerFALSE. Actualparameters changed, maximumcriticweight~.00103.20realon-policymini-batches captured, independentJAXCPUreference20PASS. Originalfollowthrough3087458 TERMINALchecked. Model/envsourceunchanged;actualtrainingdeviceFDonly/dev/tenstorrent/0 andTT_VISIBLE_DEVICES0.
FirstactualPPO NPUattempt TERMINALfailed0cases at generatedupdate line8418 ttnn.pad(stdgradient9,[[0,54538]]) -> MeshBuffer too small tiledview. OriginalcpuNNresults20unchangedpreserved. Native+learnedfollows3087460/3087462 TERMINALfailed, noactualnativelearnertraininghadstarted. ArchivedCPUreferences/NPZ/all3graphdirs/nativefailure/contract/oldjax_ppo/controllerJSON+logs under training/runner-coupled-startup-02/learner-capture/history/packed-vector-gradient-v1 BEFORE edits.
Fixedjax_ppo gradientAD overoriginalparameterpytree thenexplicitflattenconcat, instead AD of packed-vectorslices causing13fullvectorzero-pads. Loss/clipping/Adam/config/tolerances unchanged. NewjaxSHA7fc5e3de61ae72f14f33d6baae10e5f64da728c7ff6467ece17990155694f193. Actual20Torch-vsCPUcomparisonsPASSagain (coupled-actual-ppo-reference-v2.log); all3nativegraphsexportedagain and combined+splitnative20casesPASS11.69s. Lastgradientmaxerr2.66e-6, parammaxerr2.98e-8, metricsrel1.30e-5; zero kernelhosttensorreads. NoCPUfallback. NewliveNativefollow3098477/learnedfollow3098480 fromsamecompletedoriginaltrainingcapture. Nativefollowpassedgatesandstarted runner-native-learner-01 actualchild3099947 now initializing. NextinspectactualPID; doNOTrestartlive. NativeexecutioncreditawaitsactualNNupdates+independentaudit.
API/GUI reservesexecutionthroughliveNativelearnercontroller, includingCPUreference/exportgaps, checksactualPID/moduleandterminalstate; releasechecked/failed/deadowners so subsequentlearnedevalcanlaunch. Newreal-processreservationtest +fulllearnedevalgates26PASS. UIcurrenttrainingheadline derivesactualcompletedcoupledtraining and independentnativeaudit; no staticunverified/CPUlabelafteractualnativeproof. BrowserPASSnoJSerrors actualfinished96/20 +Nativevalidationreservation409; screenshotdashboard-original-training-pass-native-learner-active.png. Webrestartmistake usedsymlink-resolved/usr/bin/python lackinguvicorn, immediatelycorrected tovenvpath; owned8010PID3098171healthy. source8000untouched. GoalACTIVE/fullreadyFALSE; physicalDR/batching/PhysX/Kit/lateholdingandnativelearnedevalremain.

2026-10-16T22:46:12.021295+00:00 — connected native learner COMPLETE and independently verified; actual learned750evaluation LIVE
runner-native-learner-01 PID3099947 TERMINALfinished24controls/96NPUphysics/20NPUgradient+Adamupdates, wall328.723s. Torchautogradblocked, kernelhosttensorreads0, physics_trace_recaptures2, unchanged_physics_state_audits1. Physical/NNsourcesunchangedduringrun. New independent checkpoint check verifiesmodel_latest policy/Adamfirst/secondmoments/counters EXACT tofinalactualNPUoutputs. Initialpostrunauditcomputed20comparisoncasesbutfailedcheckpointreader: independent.venv-mjxhasnoTorch. Plainlyacknowledged/fixedusingruntimeTorchreader viaprojectvenvsite onlyfordeserialization; independentJAXCPUmathunchanged. Oldfailure/failedcontrollerJSON/logsarchivedtraining/runner-native-learner-01/history/checkpoint-reader-missing-torch.
Nativefollowthroughnew --resume-training auditsONLY anunchangedcompleted, stoppednativejob withmatchesofactualsourcehashes/graphs/originalcaptureconfig; neverrepeatsphysicaltraining. Newcontroller3108076 TERMINALchecked; auditALL20PASS andcheckpointmirrorPASS SHAee642736359a27c8fc29eaefff749679a310216234abf2b01c260a8c6eee56ee. read_training nowrequirescurrentcheckpointSHA andexactmirrorflagbeforegrantingNPUlearnercredit; testrejectsstalechangedcheckpoint. NewTorchcheckpointnegativecasescoverweights/moments/counters,6nativegatetestsPASS; fullHTTP+native+learnedgates32PASS; updatedindependentCPUoriginalRSLlooporder/LRschedule/RNGregression1PASS.
Learnedactorinitialexportcorrectlyrejectedstalejaxsourcehashafterpytreefix; addingreferencealonerejectedstaleinputfixtures. Preservedbothfailuresin dynamic-policy/history/pre-ppo-pytree andpre-native-trained-fixtures. FollowthroughnowregeneratesfixturesusingACTUALauditednativelearnercheckpoint+itsOWNactualrolloutobservations(input.5 fromnativeupdate1), thenCPUreference/export/native3cases (released,actualNPUlearned,controlledbias+.25). All3nativeactorcasesPASS. Nohashgatesweakened/nophysicalrerun.
LIVElearnedfollowthrough3110613 launchedviarealHTTP8010 fresh750controleval policy-a9aaf9433c6f4002 actualworker3111285 withpolicy_training_runrunner-native-learner-01; currentlyinitializingwholeworld, finaltaskoutcomeUNVERIFIED. readonlyboundarywatcher3112873 live(noNPUopen/noinjectedstate), archivesactualcontrolboundaries. Owned8010service3111510healthyandupdatedstrictcheckpointcredit; originalsource8000untouched. Nextinspectactualworker3111285 andinitiallearnedinference/steps; donotrestartliveonobservationaltimeout. GoalACTIVE/fullreadyFALSE; originalphysicalDR/batching, longholding/PhysXTGS/Kitfidelity andlearnedtaskoutcomeremain.

2026-10-16T22:47:10.205524+00:00 — actual learned checkpoint attachment and physical execution verified LIVE
policy-a9aaf9433c6f4002 worker3111285 confirmedlive staterunning 47actualcontrols. SelectedNativecheckpointSHAee642736359a27c8fc29eaefff749679a310216234abf2b01c260a8c6eee56ee matchesauditedfinalNPUparameters/Adammirror. LoadedselectedcheckpointnativevsTorchpreflightPASS maxerr1.78814e-7, physicalstateunchangedduringattachmentTRUE; actualruntimeupperinferenceNPUcallsadvancewithcontrols. ActualdeviceFDonly/dev/tenstorrent/0. Readonlyboundarywatcher3112873 recording47boundaries, boundsPASS=True. Noclaimlearnedpinch/lift/moveuntilfull750+independentaudit; wholegoalACTIVE/fullreadyFALSE. Continueobservingsameliveworker(no restartonobservationexpiry). BrowserlatestrealNative20audited+learnedevalrunningselectedcheckpoint/newcaption/disabledstart/noJSerrors screenshotdashboard-native-learning-pass-learned-evaluation-running.png.

2026-10-16T23:07:09.884495+00:00 — mutable complete-scene core and four-scene CPU dynamics validated; native property gates queued after live learned eval
Previous goal turn PROGRESS: full original CPU/NPU learner and actual on-policy checkpoint/audit verified; this turn revalidated live learned worker3111285, controller3110613 and readonlyboundaries3112873. Latest learnedworkerstaterunning controls435. Keepactualworker; no restart onobservationalexpiry. GlobalfullreadyFALSE/goalACTIVE.
Added mjx_parameter_partition.ParameterizedStage: exactdependencyDCE over named floatingmodelarrays plus fullMJXData; structure/geometry/indexingunchanged. Runtime input fields mass/inertia/subtreemass/invweights/actuatorgainbias; only actualusedfields retainedperstage. Nativecallablecore.eval_jaxpr requiresnoCPUmathintermediates. Eightoriginalarticulatedstages validated onactual original54bodies118geoms/nq57/nv54/nu36. Pose from actualNPUbaselinecontrol297, velocity/control perturbed only in independentnumericfixtures (not currenttask). OriginalsourceASTprovidesLEG_BODY_NAMES/ARM_BODY_NAMES selection, USD/scene/sourceprojectunmodified. Fourpropertycases: nominal, .75robotmass/.1kgpayload,1.25robotmass/2kgpayload,andseed42randommass/gainbounds. Armkp/kdscaleinputs[.75,1.25]; legDCgain, materials/contactweight/intervalforces/eventsnotintegrated. CPUfixturemj_setConst andCforward are independent reference/setup only; originalDR/RNGequivalenceFALSE.
Initial strictcomponent accelerationcomparisonofseparatelypropagatedFP32chains failedmax.23059rad/s². Preservedhistory/separate-input-chains-v1 +log. Correctedisolatedstagecomparison usesIDENTICALliveDatainputs; serialandfullbatch4pipelinesbothindependentlycheckedagainstCmass/smooth/bias/actuation andaccelerationforcebalanceunchanged1e-4. Thischeckexposesamplificationinillconditionedmassmatrixwithoutusingunweightedaccelerationasphysicalerror. All8stages/fourpropertysettingsserial+batch4PASS; maxCmassmatrixerror3.70e-6, maxrelativeforcebalance3.614e-7. Nonzeromassmatrixeffectnorms[0.0, 9.680843353271484, 9.715675354003906, 3.3247838020324707]. Sealed76NPZfixturehashes; source/modelhashesbindlaternativegates. parameter-core-reference-sealed.log authoritative; CPUreferencepasseddoesNOTgrantNPUparameter/runtimeDRcredit.
Added decplm_parameter_native export/run batch1and4: strictCPU/source/model/fixture/graphhashgates, chip0mutex; actualNPUstageoutputfeedsnextstage, missingproducedleafcannotfallbackCPU. Everypropertycasecheckedincludingbatch1all4; independentCmatrix/forces/accelerationforcebalanceafterall8native stages; nohiddenhosttensorreads allowed. Newlyprepared nativepath NOTEXECUTED yet. Added decplm_parameter_followthrough owner3133522 actualconfirmedlive statewaiting_for_learned_evaluation; waitsexistingactuallearnedcontroller3110613 andrequirescompleted750auditbeforeusing0. Serial export/nativebatch1then4; anyfailurestops. Neverpreempts/replayscurrentphysicaltask. NumericcomponentgatescannotgrantwholeDR/trainingcredit. Newtamperedfixture/unvalidatedCPUguardtests2PASS; HTTP+newgates18PASS; syntaxchecksPASS.
ReadonlyCgeometry/timer/speedauditactuallearnedboundaries1..418PASS, heightmaxerr7.21e-8m, center1.56e-8m, timer7.99e-15s,speedexcess0. Firstpinch129/2.58s pad8.913/8.910N; sustainedlift175/3.50s lowestcorner.14103m; commandedmove294/5.88s corner.2355766m projection.1013383m pads19.496/19.378N. Maxcontinuouslift4.50s; firstsupportloss376/7.52s, left4.066N/right0; below8cm384/7.68s; ground386/7.72s. Finalobservedprefixgrounded. Savedlive-lift-window-audit.json observed_task_predicatesTRUE/full_evaluation_verifiedFALSE; final750auditnotdone. Cannotattributedropdifference vsoldbaseline solelytolearning: compactcontactlayoutalsoexpanded18→19groupsbetweenruns.
API/GUIparameterized_core exposesCPUref, pendingnativebatch1/4, reallivequeue andfull_randomized_training_readyFALSE; liveprefixretentiontimesdisplayedwithoutfullauditcredit. Owned8010webnow3138355healthy, source8000untouched. Browserscreenshotdashboard-property-core-waiting-learned-live-retention.png pendingtoolresult recordedseparately. ModelSHA0534343551b29198c70fce5eb7db6f5fe3d4c6c0ca6d6e9572d4bb8067a8f36c andoriginalenvSHAe621d44e1b44054abdad414f8aff823de602adf3213fad3ab6d55a4293dd1893 unchanged; actualdeviceFDonly0. FullgoalremainsACTIVE: actual learned750outcome, nativeparametergates andfullcontact/drive/DCgain/event/DR/batchedtraining/IsaacPhysXKitfidelity remain.

2026-10-16T23:10:29.115027+00:00 — strengthened batch fixture independence, source/geometry preserved
After firstsharedposeCPUgate, strengthenedall4propertycases toDISTINCTactualpublished-policyposes129/176/297/350 withdistinctqvel/ctrl. Thiscatchesaccidentalbroadcastingofoneenvironmentkinematics/stateintoeverybatchrow. Preservedpreviouspassedsharedposefixtures/reference/sourceunderparameterized-core/history/shared-pose-v2. Newdistinctscene8stageCPUchecks and8independentCserial/batchcasesPASS, maxmassmatrixerror3.6952e-6 andmaxrelativeforcebalance3.6644e-7; sealed76fixturesand4posesourcehashes. Thisiscompleteoriginalmodelcorecomponentvalidation, NOTbatchedcontact/DRtrainingcredit. parameter-core-distinct-scenes-reference.logcurrent. Parameterqueue3133522sameactualprocesswaitingactualevalcontroller; itsstrictreferencegatewillrecheckcurrentnewsourcehashesafterexistinglearned750audit. No taskrestart/noextraNPUuse.
Browserreal8010PASS/noJSerrors: actuallearned427controls, liveCprefixaudit1..418,7.52supportloss/7.72grounddisplay, CPUproperty8CcasesPASS/nativepropertypending, queueactualownerlive, full_randomized_training_readyFALSE/full_npu_task_readyFALSE, actualevaluationstartdisabled. Screenshotdashboard-property-core-waiting-learned-live-retention.pngverified. Latestactuallearnedstaterunning controls455; sameworker3111285confirmedlive. GoalACTIVE; nativepropertygates, contact/DCgain/coupleddrive/events/reset integration, fullbatched/randomizedtraining, learnedfinal750auditandIsaac/PhysX/Kitremain.

Finalowned8010deploymentPID3145811healthy; APIcurrentdistinct4poseCPUreferenceandliveNativepropertyqueueverified, distinctscenereferencelogHTTP200. Mainlearnedworker3111285unchanged.


2026-10-16T23:52:31.078458+00:00 — full learned750 outcome, mutable native operators and first connected runtime/reset implementation
Previous goal turn was a VERIFIED WAIT/status check: actual mechanics worker3186371 was live with TT_VISIBLE_DEVICES=0 and only /dev/tenstorrent/0 open. This turn PROGRESS changes code and authoritative execution evidence; goal ACTIVE/fullreadyFALSE.

Learned evaluation policy-a9aaf9433c6f4002 and controller3110613 TERMINAL evaluated. Actual 750controls/3000physics/15simseconds completed, wall2672.320424s. Independent trajectory-audit.json PASS750/task_successTRUE. Selected actual native-trained checkpoint ee642736359a27c8fc29eaefff749679a310216234abf2b01c260a8c6eee56ee matches audited final native learner outputs; loaded native inference maxerr1.78814e-7, unchanged physical state during attachment,751uppercalls. Pinch129/2.58s; lift175/3.50s; move294/5.88s projection.1013383m. Maxcontinuouslift4.50s; supportloss376/7.52s, below8cm384/7.68s, ground386/7.72s; lift_retained_to_episode_endFALSE. Full audit—not live prefix—is authoritative. No inference of speedup or causal learning improvement: prior published run used different compact layout18vs19.

Mutable complete-model core native serial and batch4 PASS all4 distinct property/pose cases and8stages. Core firstowner3133522 failed export after5graphs because the zero-spring compatibility rewrite pruned an input; archived history/export-abi-v1. Corrected semantic input selection permits only subsets of validated CPU inputs, identical output ABI and strict four-case CPU rewrite comparisons before export. Newowner3171099 TERMINALchecked, bothbatch1/4 native max independent C force residual2.664648925e-7. qacc component sensitivity remains explicit; no per-coordinate accuracy claim from force-balance gate.

New jax_parameter_mechanics and decplm_parameter_mechanics CPU16controller+16coupled cases PASS, source motor23.5Nm/30rad/s leg envelope and arm9.8Nm/150deg/s unchanged. New decplm_parameter_contacts CPU16cases PASS using actual native recorded contact systems and changed inertial weights, independent C Jacobians/scalar impedance/alljointlimitrows; initial NumPy-int JSON serialization failure preserved. All CPU sources/fixtures/model/layout hashes sealed. decplm_parameter_operators validates native6gain/controller/projection graphs and constraints with explicit pruned ABI; core-follow owner3175234 TERMINALchecked at23:44:24. Native16contact+16controller+16coupled PASS, no hidden kernel tensor reads. These numeric gates alone do NOT grant original DR/training/task credit.

New decplm_parameter_world.ParameterizedNpuWorld connects all8mutable articulated stages, weighted constraints, original controller/DC envelope and bounded coupled drive solver to the full54body118geom/nq57/nv54/nu36 world. Parameters live in persistent device state and are used by step, reset AND observation synchronization. BoundProgram supplies gain tensors to calls and trace preparation with checked ABI; set_gains updates full forward-actuation arrays plus leg and coupled arm buffers in place, without trace recapture. Mass-derived arrays are CPU asset setup, before stepping; materials/interval wrenches/batched physics remain absent.

New decplm_parameter_connected record/compare uses actual full native broadphase/narrowphase/constraints/coupled integration, startup randomized mass/inertia and mid-run reset/gain change. First actual record3193341 TERMINAL native_recorded8,132.375s incl128.153s prepare, reset_verifiedTRUE and trace captures unchanged. Independent comparison reached first sync check but rejected C flattened geom_xmat(118,9) vs native(118,3,3). Preserved all first native/model/NPZ/failedCPU/source/log evidence in parameterized-connected/history/compare-matrix-layout-v1. Corrected comparator only reshapes corresponding C matrix entries. Because recorder seals its complete source hash, launched fresh recording3198572; do NOT restart it while actual /proc handle lives. No physical equations/tolerances changed. Separate CPU comparator checks C mass/smooth forces, all constraint rows, signed distances/completeness, endpoint torque/force balance/speed bounds, CPU coupled solve/integration and synchronized COM/geometry.

New decplm_parameter_env.ParameterizedTrainingNpuEnv connects original observation/reward/reset/locomotion with startup robot masses .75..1.25 and payload .1..2kg, plus independent reset leg/arm gains .75..1.25. Original reset sampler is reused without CPU forward. RNG bitwise Isaac equivalenceFALSE; this is explicitly partial physical randomization. decplm_train --physics-profile mass-gains uses this environment in the actual original RSL runner, with native gradient/Adam selection, source binding, actual startup MJB/property metadata and final device input snapshots. Nominal adapter/original project source untouched. Native actual training NOT yet claimed; connected independent gate must pass before opening its world.

New live controller3199282 decplm_parameter_training_followthrough waits the specific confirmed-live3198572 recording, then runs CPU connected compare, original normal-startup runner-mutable-mass-gains-01 (24controls/96physics/20nativeupdates) and independent20update/checkpoint audit. Any failure stops. It never replays completed learned750. Full DR/task success flags remainFALSE. Need inspect controller /proc/status/child/log before progressing; do NOT restart live owners. All hardware remains chip0 only; source8000 PID2382163 untouched.

API read_parameter_validation_owners checks actual modules/PIDs for core/operators/connected/training owners, protecting startup/export/CPU gaps. UI exposes current core native1/4, native contacts/gains, connected integration and partial training state; start/resume disabled while live. Real-process reservation tests cover operator and connected terminal/dead release. HTTP+parameter+fulllearnedeval+nativelearner guards40PASS; initial test stub arity failure after adding profile was corrected and rerun, no safety gate weakened. Browser before final deployment PASS/noJSerrors, learned750actualframe and disabledstart verified; screenshot dashboard-mutable-runtime-live-full-learned750.png. Final owned8010 deployment3200848 healthy, status exposes connected+training live owners and full_npu_task_readyFALSE. Need final browser inspection after current connected/audit transitions.

Remaining: actual connected independent PASS and actual mutable original training/audit; full materials/contact law, scheduled local-body wrenches, full randomized task750 eval, batched complete physics/training, sustained holding/PhysX TGS fidelity, Isaac Kit/RTX/unsupported functionality. Whole objective stays ACTIVE.

2026-10-16T23:53:49.214769+00:00 — mutable connected8 independent PASS; actual partial-randomized original native training launched
Second recording3198572 TERMINALnative_recorded8, reset/gain updates preserve all trace captures. CPUcompare3201483 TERMINALexit0/checkedPASS8 after matrix-layout correction, with original tolerances/equations. Max independent force residual 3.1066315127676023e-07, positionerror 5.98654150696376e-08m, velocityerror 5.420297384262085e-07; synchronized C COM/geometry and complete contact checks PASS. Source/model/hash gate checked_connected now PASS; native report immutable and bound by validation SHA.
Controller3199282 confirmedLIVE state mutable-native-training; actualchild3202748 confirmedLIVE initializing runner-mutable-mass-gains-01, originalseed42/normalstartup, physics_profile mass-gains/native learner with actual original on-policy gates. Do NOT modify train/env/world code during this run, because training seals them. Next inspect actualPID/status/log; no restart on observation expiry. Still no partial-training success or wholeDR credit until actual finished+independent20audit.
Additional original RSL/reset/learner ordering/schedule/RNG tests7PASS, combined47PASS with earlier40. Browser after final3200848 deployment PASS/noJSerrors: full learned750actualframe, native core/contact/gain statuses, connected/queued training rows and startup reservation verified. Screenshot dashboard-mutable-runtime-and-original-training.png visually inspected. All0only/source8000untouched/fullreadyFALSE/goalACTIVE.


2026-10-17T00:16:37.779353+00:00 — original mutable native training audited; persistent body-local interval forces integrated and full learned evaluation live
Previous goal turn PROGRESS (mutable complete-scene runtime + independent8 gate and actual training launch). This turn PROGRESS: original mass/gain native training completed/audited, new nonzero force native+connected evidence, source-derived event scheduler, physical checkpoint protocol and actual750force evaluation launched through FastAPI. GoalACTIVE/fullreadyFALSE; no shrink to numeric gates.

runner-mutable-mass-gains-01 actualchild3202748 TERMINALfinished24controls/96nativephysics/20nativePPOupdates, wall363.9212205s. Controller3199282 TERMINALchecked after independent20update/checkpoint audit. read_training native_learner_execution_verifiedTRUE. Actual startup48selectedrobotbodymassscales in[.75,1.25],payload1.945906466kg; originalseed42/normaltraining startup, no nominal initialization or scripted state. CPU sampling/storage/GAE remain explicit; noCPUphysicalfallback. Exact actual native-trained checkpoint SHA b77a63788148527c3526abea1cd72776d47f44c92793543e837f590a7f3ffc60; parametersSHA a0a3cacb6c7cdc55706bd0d68172514c17cb6f586e682732b2fd030839c00867. Original domain randomizationFALSE (materials/interval/batching absent in THAT training).

Read original moving/finetuning AST and pinned official IsaacLab v2.1.1 events, EventManager, rigid object/articulation and RLstep sources (URLs+SHA in interval-wrenches/upstream-v2.1.1/sources.json). Three wrench terms: payload local[1,1,1]N;robot0/1 base+ContactPad localuniform[-2,2]N;torques0;interval5..10s independently, per-control timers, applied persistently until nextevent and cleared atreset. Explicit pinned-reference scope; no wholeIsaac/CUDA RNG bitwiseequivalence. Original scene/project source unmodified.

New decplm_interval_events ASTvalidates actualranges/bodyselection/clonedrobot; F32countdown/1e-6 threshold matches pinned EventManager; CPU RNGexplicit. Snapshot/restore preserveslocalbuffers, timers, RNG,event history/profile hash. decplm_interval_audit executes actual original apply/reset/apply_external_force_torque methods on controlled identical random tape,1200controls/tworesets PASSexacttimers/localforces/eventorder; additional800control serializedcontinuationPASS. First harness lacked _mode_term_names and forceCPUstage tuple/listJSONABIcheck rejected; archivedinitialsources/logs under interval-wrenches/history/initial-cpu-harness-v1 and fixed harness/JSONnormalization; noequations/toleranceschanged.

New jax_external_wrenches +decplm_wrenches CPU12full54bodycases: fouractualnativepinch/lift/moveposes/properties ×zero/authoredlocalforces/arbitraryasymmetrictorques. IndependentC rotations, mj_applyFT generalizedforces and accelerationforcebalancePASS. Native actualforceoutputfeeds existingmutablefwd_accelerationgraph directly; all12PASS/nohiddenkernelhostreads. Firstnative attempt failedbeforemath because constant-free exported graph has no consteval__main. Preservednativefailure/generatedgraph/contract/oldruntime/log under history/constant-free-runtime-v1. generated_runtime version9 legitimately accepts missing initializer only with emptycache, retains view/lifetime/static-slice protections. Alloldconstant-bearinggraph pathunchanged. Meaningful constant-free alias regressionPASS +actual native12rerunPASS; no fakeconstants or output replacement.

New decplm_wrench_runtime WrenchWorld composes ParameterizedNpuWorld; accelerationdecorator rotatespersistentlocalforce/torque using THISphysics substep's xmat after existingkinematics andbeforefwd_acceleration; noCPUphysics/noextraduplicateFK/nointegrationskip. Force buffers updateinplace; attachmentphysicalstateunchanged. New decplm_wrench_connected actualnative3215097 TERMINALnative_recorded8 atpublishednativecontrol297LIFTpose (numericfixtureONLY), activeg5/g14/g27,changedforcesafterreset,capturesunchanged andexact8transportcalls. Separate CPUcompare TERMINALcheckedPASS8: independentC frames/generalizedforces/mass/allconstraintrows, CPUcoupledcontact-drive-speed solve, Cpositionintegration, endpointtorque/speed andforcebalance. Maxresidual4.409469056e-6,position1.001358032e-7m,worldwrencherror1.084323268e-6. No task or original event execution credit from thisfixture.

New decplm_wrench_env IntervalTrainingNpuEnv connects originaltaskobserv/reward/locomotion/propertyreset withsourceintervalterms; IntervalRslVecEnv defers events untilafter originalwrapper'sterminalreset, matching inspectedRLstep ordering. LearnedIntervalNpuEnv MRO reusesexisting exact selected-checkpoint nativeactorattachment overthisforceworld. This new forceprofile has NOTtrainedwithactualintervalevents; the audited mass/gain training above is its actor source.

FastAPI/rollout physics_profile mass-gains-events exposed in web's 물성·외력 selector, requires independentlyvalidatednativeforce+connected+originalscheduler andtracedcompactcoupledbackend. APIvalidatesexplicit source_nominal root withoutglobalDATA mutation; workerrechecksfulllocalCPU/nativegatesbeforehardware. Actual fresh750control run policy-0e2d617e4e554a99 launchedviarealHTTP202; worker3223995 confirmedLIVE withTT_VISIBLE_DEVICES0 andONLY/dev/tenstorrent/0. Selectedactualmutable-trainedcheckpointB77 above. Currentstate running,96controls atthisentry; loadednative-vsTorchpreflightPASS max2.980232239e-7, unchangedphysicsduringactorattachment,actualuppercallsadvancewithcontrols. Actualphysicalparams+events/forcecalls recorded; noactualintervaltrigger yet atthisentry. Do NOT restart a live worker onobservationexpiry or alterphysical adapterfiles duringthisrun.

Version3 physical checkpoints nowcaptureallmutablemodel/gaininputs, propertyRNG,startuppropertyidentity,reseteventcount,events/RNG/timers/pendinglocalforces,actualpreviousworldappliedforce and actualnativeforceprograminputframes/localforces. Restore checksprofile/source/massidentity before gains, restorespost-resetforces and RNG; loadedcontrolsteps targetunderlyingworld. CPUregression provespendingnewlocalforce cancoexistwithpreviousappliedworldforcezero; changedstartupmass rejected. Nominalv1/2resume retained; noactualnewprofileNPUresumeclaimyet. Trajectoryaudit checksprofile andancestrypropertyidentity whilepreservingoldnominalmissingfieldcompatibility.

Read-only boundarywatcher3224976 LIVE and evaluationcontroller3224977 LIVE waitsameactualworker, noNPUopen/noinjectedstate. Controller requiresfinished750/3000+nativeactorpreflight/751calls, then independentgeometry/taskaudit andnewdecplm_wrench_trajectory_audit. EventauditorreplaysactualRNG/timers/pendingforcebuffers, checksnativewrenchinputbodyframes against independentC reconstructedpre-finalsubsteppose (inverseCpositionintegration), andactualappliedforces. Grantsfulleventexecutiononlyfinished750withallthreeactualtermsobserved/3000transportcalls. Initialactualprefix1..9 PASS,currentmaxbodyrotationerror5.231198482169575e-07;full_evaluation_verifiedFALSE/event_execution_verifiedFALSE,forcesstillzeroasauthoredbeforefirst5..10sevent. Prefixproof is NOTfulltaskorDRcredit.

HTTP/checkpoint/property-protocol/nativelearner/fulllearnedeval/geometry/runtimeguards58PASS. Two newHTTP tests initially hitrealbusy0lock409 duringlive750; isolatedONLYthoseprelaunchrejecttests' lockdirectories, productionexclusionunchanged; rerun58PASS. Earlierconstant-free lifetime3PASS. Browser realdeployed8010PASS/noJSerrors: newprofile+auditedNPUlearnedcheckpointselectable,actualtwo-robotframe,newforce/scheduler/connected gates, initialprefixauditandzeroeventcount, startdisabledwhilelive. Screenshots dashboard-original-interval-evaluation-live.png anddashboard-original-interval-gates.png; firstvisuallyinspected. Finalowned8010PID3226608healthy; original8000PID2382163untouched. CoremodelSHA0534343551b29198c70fce5eb7db6f5fe3d4c6c0ca6d6e9572d4bb8067a8f36c andnominaladapterSHAe621d44e1b44054abdad414f8aff823de602adf3213fad3ab6d55a4293dd1893 unchanged.

Next: inspectactual3223995/3224976/3224977; preservefullrun untilactualtermination. Originalmaterialrandomization/static-dynamicfriction/multiplycombination,contactauthoringoffset/depenetrationcap/PhysXTGS,sustainedholding,fullbatchedphysics/trainingandKit/RTXfidelity remain. CanprepareindependentnewmaterialCPUcodewhilelive; allNPUexport/nativejobsmustwaitphysical0lock/currentowner. Do NOTeditparameter_env/world,wrench_env/runtime,interval_events,property_checkpoint orothercurrentmathfileswhile750live: checkpointidentitybindsthem. GoalACTIVE, NOTCOMPLETE.


2026-10-17T00:37:35.270415+00:00 — source-exact full-scene material preparation; actual full-task prefix and two live external events independently verified
Previous goal turn PROGRESS: native mutable training+force world/event integration, actual750 learned-policy force evaluation launched. This turn PROGRESS adds original material samplers/shape mapping, pinned C++ coefficient/projection oracle, complete-scene CPU gates and queued native operators, plus independent live geometry/event evidence. Goal ACTIVE/fullreadyFALSE; material solver integration and complete evaluation are not replaced by component success.

Actualworker3223995 and read-onlywatcher3224976/evaluationcontroller3224977 revalidated from/proc; stillrunning samepolicy-0e2d617e4e554a99, now439controls. No restart/preemption/sourcephysicsedits. TT_VISIBLE_DEVICES0 and actualFDonly/dev/tenstorrent/0. Parentforcequeue stillwaitingactualfull750/audits. Current newCPU/materialsourcefiles are outside checkpoint's pinned physical adapters. OriginalmodelSHA0534343551b29198c70fce5eb7db6f5fe3d4c6c0ca6d6e9572d4bb8067a8f36c andnominaladapterSHAe621d44e1b44054abdad414f8aff823de602adf3213fad3ab6d55a4293dd1893 remainunchanged; originalproject/source8000untouched.

Actualfirst payloadlocal[1,1,1]N event259/5.18s. Secondrobot1base+pad event401/8.02s observed. Thirdrobot0term stillpending9.48s atlatestcheck. decplm_wrench_trajectory_audit read-only prefix1..416 PASS, including nonzero payload and robot1 body-local forces; actualsavedprograminputframes comparedtoCpre-final-substep reconstruction, pendinglocalbuffers/RNG/timers/exactonecontrolcausalitymatch. Full_evaluation_verifiedFALSE/event_execution_verifiedFALSE untilactualfinished750+allthreeevents+3000nativecalls. No kernel/step injection.

Added reusable decplm_live_audit: requires actualliveworker/id and every saved prefixboundary, immutablephysical/policy/propertyidentity; independentCgeometry/timer/speedaudit with actualstartupMJB; separateobserved_task_predicates, NEVERfull-evaluationcredit. Actualprefix1..416PASS. Pinch27/0.54s; sustainedlift256/5.12s (before firstpayloadforce259); move318/6.36s centerprojection.101670693m. Maxcontinuouslift1.76s; below8cm/supportcriterionloss320/6.40s whilebothpadforces~20.99/21.09N; ground392/7.84s withpadforces0. This is before robot1force401, so that event cannot cause the already-observeddrop. No attribution solelytolearning, mass orpayloadforce withoutmatchedcomparison. Final750stillpending.

Inspected originalmaterialevents +effectivefinetuningUSD +terrain default semantics, not the independentCPUreference's chosenmaterialdefaults. Fourstartupterms: whole-robotstatic.3..1/dynamic.3...8/restitution0, each64buckets, pluspad50/50/0overridesforeachrobot; make_consistentFalse preservesrawinputtables. Parsed self.sim.physics_material=terrain.physics_material and originalcube/padboundmaterials. Newdecplm_materials maps all70robotcolliders EXACTLY viaUSD/conversionauditlabels, plusfloor/payload (72physicalcollidersamong118geoms). Sourcebinding/defaultmodes allmultiply2 forfriction ANDrestitution. Visualshapepropertiesneverreceivephysicalrandomization. OriginalSDKshapeordinal/CUDARNGequivalenceFALSE; no claimofSDKshape-orderbitexactness.

NewMaterialBuckets separates4tableconstructorphase from4startupassignmentcalls, draws IDs forall35shapesperasset evenwhenonly2padshapesoverwrite. Fullsource/shape/bucketstate recorded. SamplerCPUaudit executes ACTUAL pinnedIsaacLabv2.1.1 randomize_rigid_body_material class __init__/__call__ usingexplicitshape-labeledarticulationviewfacade andidenticalunit/integerRNGtapes. All4x64x3tables andfinal70shapeproperties EXACT. CPUJAXenvironmentinitiallylackedTorch; added runtimeTorchsite onlyfor originalCPUreferenceclass, notNPUphysics. Missinglibraryfailure recordedinlog/output; noequationchange.

PinnedPhysX5.4.2 sourceURLs+SHA saved materials/upstream-physx-5.4.2 (PxsMaterialCombiner.h,DyTGSContactPrep.cpp,DyTGSDynamics.cpp,DySolverPFConstraints.cpp). InstalledindependentovphysxSDKheaderis5.11; pinned5.4.2 equationoracle doesNOTclaiminstalledSDKbinary/full-engineequivalence. Newphysx_material_oracle compilesUNCHANGEDoriginalPxsCombineMaterials header overzero-flag/normal-material scalar datafacade; executesactualextractedarticulationTGS two-tangentimpulseprojectionblock usingFloatVscalarfacade. Initialfacadegetterstypeint causedcompilerEnumrejection; fixedgetters tooriginalEnumtype, retainedstrictcompiler(no-fpermissive). Fullsource/licensekeptwithartifacts; bridge/facade/librarySHAandcompilercommandrecorded. Importantcombinedstatic=max(rawstatic,max(rawdynamic,0)) happensAFTERmodecombination; rawmaterialsamplerdoesnotpreclamp. Sourceprojectionradialstaticthresholdthenmovingcoefficientclamp; noadhoctangential-speedthreshold.

Newjax_materials paircoefficients +friction_pair validatedCPU againstthat ORIGINALC++source: all7757contactslotsand3218compactslots,5complete-modelcases (nominal+3sourceRNGprofiles+1syntheticmode/restitutioncoveragecase). Auxiliarycase verifiesall16pairprioritycombinations independentlyforfriction/restitution andnonzerorestitution; notDR/taskcredit. Allcoefficientmaxerrors0;maxcombinedfriction2500from50x50pads. Originalsourcefrictionpairprojectionall3218rows matchesCPU(C++),including3-4-5exactstaticboundary,dynamicclipping,zeroforce/normal;3209sticking/9sliding numericalpairs. Derivedrecordednativeforceimpulsescale fromforcedconnectedstep0onlyasnumericinputfixture, NOTactualPhysXTGSpatchmemory. No dual-friction/contact/TGSruntimeintegrationclaim.

CurrentsealedCPUreport materials/reference.json PASS5+projection+sampler; log materials-reference-sealed.log. Sources/model/schema/initialcontactpairlayout/compactlayout/recordedscaleinput+7NPZfixturessealed. Newdecplm_material_native export/run preservesexplicitprunedABI and testsnativefull/compactcoefficients+sourcefrictionprojectionwithkernelCPUreadbacksblocked; nativeoutputsseparatedfromCPUfixtureseals. These graphs have NOT exported/runyet. Actualqueue3244292 decplm_material_followthrough confirmedLIVE waitingexistingforcefull-evalcontroller3224977 withactual/proc heartbeat, noNPUFD. Aftercompleted750ANDindependentgeometry/eventaudits it exportsthenruns on0; anyfailurestops. DoNOTstartanothernativejobon0whilecurrentevalexists. Queuingdoesnotgrantmaterialexecution/trainingcredit.

NewnegativeCPUgatesrejectmissing/tamperedmaterialreferencesBEFOREnativeimports/deviceopen; actualprocessreservationtest coverswaitingmaterialqueueandterminal/deadrelease. HTTP+checkpoint+parameter+material+generatedruntimeguards41PASS. Fixednewtestregexrawstring (warningonly); focusedmaterial+HTTP23PASSagain. SyntaxchecksallnewmodulesPASS. API/UI exposesactualmaterialCPUproof,pendingNPUqueueandfull-friction-solver-unimplemented; startup/resume reservedthroughactualqueueowner. Owned8010restartedPID3252459healthy; currentphysicalworker3223995unchangedandlive. RealbrowserPASS/noJSerrors: actuallearnedNPUframe8.02s,source-materialCPU7757/64bucketproof,NPUwaitingqueue,liveprefixretentionanddisabledstart. Screenshotdashboard-material-source-gates-live-evaluation.png; needoptionalvisualinspectionofsavedfile, browserassertionsalreadyPASS.

Remainingtowardfullobjective: finishesameactual750/audit; materialnativeoperators(afterqueue), fullfrictionpatchprep/persistentanchors/coupleddualfriction/TGSruntime, material-randomizedoriginaltraining/evaluation, fullbatchedphysics/training, holding/PhysXdepenetrationcap/contactoffsetandKit/RTXunsupportedfeatures. DoNOTmodifyparameter_env/world,wrench_env/runtime,interval_events,property_checkpointorcurrentmathwhile750live. NewindependentCPUbackend/material/TGSworkcancontinuewithouttouchinglivehashes. GoalACTIVE, NOTCOMPLETE.


2026-10-17T00:56:23.081561+00:00 — complete-scene persistent friction-patch port and tensor/C++ evidence; actual three force terms verified
Previous goal turn VERIFIED WAIT: immediate device-use question answered from actual live3223995 environment/FDs and global owner inspection. This turn PROGRESS implements necessary full-scene patch memory/preparation, source oracle, tensor backend, native recurrent validation adapter/queue and web evidence. Whole original-task goal remains ACTIVE, not complete; no component gate substitutes for original runtime success/fidelity.

Actual full750 evaluation policy-0e2d617e4e554a99 still confirmedLIVE3223995, 627controls at this entry. Same original mutable-trainedB77 checkpoint, unchanged physical adapters/equations/checkpoint identity; no restart/preemption. Worker TT_VISIBLE_DEVICES0 and only actualFD/dev/tenstorrent/0. Existing watcher3224976, full-evaluationcontroller3224977, materialqueue3244292 all confirmedLIVE. Materialqueue has no NPUFD. Other31devices untouched; global tt-smi monitor opens all device nodes but this simulator does not. Original8000PID2382163 unchanged.

Read-only actual native prefix1..602 interval audit PASS: all three original force terms observed at payload259/5.18s, robot1base+pad401/8.02s, robot0base+pad474/9.48s. Local input, independent timer/RNG/saved-buffer replay, actual NPU wrench inputs/applied forces vs C pre-final-substep reconstructed bodyframes match. Max frameerror7.895088875997658e-7, worldwrencherror2.1905873381911078e-7. all_original_wrench_terms_observedTRUE; full_evaluation_verifiedFALSE/event_execution_verifiedFALSE until actual finished750/3000+all final guards. Audit log wrenches-live-three-events-audit.log. Independent live geometry/speed audit1..602 PASS, maxhold1.76s; pinch/lift/move predicates observed but lateholdingFAILED, final supportedFALSE. Earlier supportloss320/6.40s and ground392/7.84s still precede robot1/0forces; no causal attribution without matched runs. Log wrenches-live-task-window-current.log. That read-only audit was slow because it rehashes MJB inside every boundary, but finished without modifying or restarting the live worker.

New source algorithm files physx_friction_patches.py and physx_patch_oracle.py. Pinned PhysX5.4.2 source+URLs+SHA and original licenses retained under tgs-contact/upstream-physx-5.4.2: DyFrictionCorrelation.cpp, DyFrictionPatch.h, DyCorrelationBuffer.h, DyContactPrepShared.h, PxcNpContactPrepShared.h. C++ oracle compiles original patch structs/headers and UNCHANGED extracted init/create/correlate/grow/get/pointsAreClose/isSeparated routines with explicit scalar foundational math/data facades. Includes actual PXC_SAME_NORMAL=.999 constant. Complete SDK ABI/engine/PhysX narrowphase equivalence remainsFALSE. Facade/bridge/library/source SHA and strict compilercommand retained in reference.json/cpp-oracle (O2,ffp-contractoff). No ad hoc speed threshold replaces strong friction.

Port preserves per-manager64contacts/32patches, normal-only separation with strict correlation threshold, broken/disableStrong invalidation, first-normal consecutive contact grouping (laterflags intentionally do not split), first matching cached patch, prepended contact-patch traversal, material identity, two local COM anchors and farthest-anchor growth/rebuild rule. Retains the source's cached-one-anchor behavior. TGS only writes current-contact patches to the next cookie and clears on zero contacts; stale cached patches remain in preparation but never gain runtime/task credit. Normals A=geom2/B=geom1 match native frame convention; independent C xipos/ximat COM frames, not actor poses.

New decplm_patch_reference CPU source PASS80 behaviorcases incl separation inside/equal/outside, tangential spring retention, broken/material/pairdisabled flags, one/twoanchor persistence, clusteredanchor rebuild, strict frictionoffset+rest, changedcoefficients, no contacts, nonconsecutive/listorder, rotatednormals, actual32patchoverflow and30random64contactcases plus their independent cached followups. ALL2402original shape-pair managers/7757native manifoldslots checked over8 recorded full-model physical steps, independent C++ cookie state advanced from its own outputs/reset atstep4; maxabsCPUvsCPP5.960464477539063e-8. Active managers6/4/3/1 repeated afterreset. Source input is the existing native forced connected8 lift-pose numeric fixture, NOT a new original-task/TGS run. Contact selection uses recorded native signed separation<1e-5m authored offset; PhysX narrowphase equivalenceFALSE. Parent model/layout/materialcoefficients/recordings and own sources/fixtures hash sealed. Source report reference.json PASS; helper checked_reference rejects changed inputs/fixtures before native import.

New jax_friction_patches implements SAME patch prep with fixed tensors, full32slot cache and all original managers' observed max4manifoldslots; batch128 means SHAPE-PAIR MANAGERS, not128robot environments. Stable cache compaction via fixed selection matrices; no data-dependent host patch operations/dynamic gather/sort. Complete fixed tensor outputs include source contact membership/order, metadata, anchors, 32slotvalidity, sparse cookie mask and separate28field native cookie. All8*2402 managers through19batches/step plus31applicable behavior/cachecases PASS against original independent C++ state, including sparse compaction and full inherited32patch overflow with4new contacts. No claims about unsupported64-slot native manifold ABI: original fullscene never needs more than4slots permanager; CPUreference covers64source capacity separately. 153 tensorfixtures saved and sealed (behavior+152fullscene batches), reports/source/model current. CPU JAX only; native_execution_verifiedFALSE. Exact discrete-field comparisons retained with original numerical tolerances. checked_tensor_reference enforces contiguous complete manager coverage for every8steps, all unique fixture names and hashes. Logs tgs-patches-reference.log, tgs-patches-tensor-reference.log.

New decplm_patch_native export/run are guarded BEFORE hardware imports by original-source+complete tensor references. They preserve pruned ABI, validate current source/export/graph hashes and lock physical0. Planned native test uses actual previous native device cookie tensors across6recurrentsteps*19batches=114calls, with source resetsteps0/4; host output reads are comparison ONLY, never cache inputs. Device-only context rejects kernel host tensor reads, Program owns input/output clones. Requires all153fixturecalls and114recurrentcalls before nativeproof. NO export/native run has happened yet; actual queue3271429 decplm_patch_followthrough confirmedLIVE waiting exact materialcontroller3244292 and has no NPUFD. Queue rechecks current gates after predecessor actually exits checked; anyfailed full-eval/material/export/native gate stops. No silent restart/fallback. Path tgs-contact/followthrough.json; log tgs-patches-followthrough.log. Do not start competing NPU0 job or alter live checkpoint-bound physical adapters.

API owner exclusion and frontend startup/resume reservation include actual/proc-confirmed patchqueue. New source_profile.friction_patches reports CPU80/2402+tensor31/full8/nativepending separately and keeps patch_task_runtime_verifiedFALSE/complete_physx_tgs_verifiedFALSE. Owned8010 deployed PID3273439; live3223995 unchanged. API CPU/tensor/queue fields/liveflags PASS. Browser real page PASS/noJSerrors, actual native frame601 (then live~617controls), disabledstart, visible explicit contactsolver-integration-incomplete and actual queue state. Screenshot dashboard-original-friction-patches-live-evaluation.png visually inspected; qa/friction-patch-dashboard.json. Initial browser harness exacttitle selector failed because title+value share one div; corrected .check filter. Second attempt raced async frame load; added actual naturalWidth/preview-visible wait, no product behavior/tolerance changed. Final browser PASS.

Missing/changed source, modified fixture and missing final-scene-batch gates plus real-process queue ownership/API regression:29PASS. Syntaxchecksnewmodules PASS; existing Starlette/httpx deprecation warning only. README updated actual partial scope. ModelSHA0534343551b29198c70fce5eb7db6f5fe3d4c6c0ca6d6e9572d4bb8067a8f36c and nominalenvSHAe621d44e1b44054abdad414f8aff823de602adf3213fad3ab6d55a4293dd1893 unchanged.

Next: revalidate SAME actual750 worker/watcher/full-evalcontroller and both queues; do not restart on observation expiry. Finish actual750 final independentgeometry/events audits, then materialoperators, then new native recurrentpatch prep gates. Continue original-source full TGS normal/friction row prep+solve and drive/speed integration: current live MJX contactlaw has NOT been replaced by these components. Original material-randomized full-task training/evaluation, sustainedholding, full batched physics/original4096training, authored contactoffset/depenetrationcap and Kit/RTX scope remain incomplete. Pinned TGS source investigation identified COM frames, self-articulation prep response without cross terms,4positionmicrosteps, improvedpatchfrictionscale, invsubstep versus invtotalstep distinctions; CFM/solverOffsetSlop SDK bindings remain to establish explicitly rather than guess. Whole goal ACTIVE, NOTCOMPLETE.


2026-10-17T01:17:55.694210+00:00 — actual full interval evaluation + native materials/patches complete; original SIMD TGS row tensor chain runs on NPU
Previous goal turn PROGRESS (persistent patch CPU/tensor/backend/queue implementation). This turn PROGRESS: same full750 completed and audited, actual native material and recurrent patch gates pass, full54body TGS normal/friction preparation/iteration tensor chain implemented and52actual native checks pass. Whole objective ACTIVE/NOTCOMPLETE; no original-task replay, injected success, CPU physics fallback, other31device use or reduced benchmark substitution.

Same policy-0e2d617e4e554a99/worker3223995 TERMINALfinished750controls/3000nativephysicalsteps/15simseconds, wall3280.429391719983s. Original audited mass/gain native training runner-mutable-mass-gains-01 actorB77 used throughout, unchanged live physical code/model/checkpoint identities. Read-only watcher3224976 and finalcontroller3224977 TERMINALchecked. Independent C geometry/timer/speed-boundary audit750 PASS: pinch27/.54s, lift256/5.12s, move318/6.36s; all three task predicatesTRUE. Maxhold1.76s, supportloss320/6.40s, ground392/7.84s, final_lift_supportedFALSE; late retention remains failed. FinalgeometryAUDIT does NOT prove every physics-substep speed or independent force solve. Do not attribute drop to later robotforces401/474. Actualfinal750state finite, truncatedTRUE, pads0, lowestcorner~-3.04e-5m.

Final intervaleventaudit750 PASS, full_evaluation_verifiedTRUE/event_execution_verifiedTRUE/all_original_wrench_terms_observedTRUE, exact actual3000NPUwrenchtransport calls. Events payload259[1,1,1]N, robot1base+pad401, robot0base+pad474, payloadagain690; alltorques0. Native saved local-force inputs/buffers and scheduler/RNG match source replay, actualNPUworldforce against independentCpre-final-substep frames matches. Maxbodyframe7.895088875997658e-7,worldwrench2.3944179616819383e-7. Controller3224977 evaluation_execution_verifiedTRUE/interval_event_execution_verifiedTRUE. Existingactual upperNN calls751/preflightPASS retained. OriginalfullDR/trainingwithmaterial+actualintervalevents stillFALSE.

Materialqueue3244292 TERMINALchecked, actual native combination/projection fivefull7757+compact3218cases and3218frictionprojectioncases PASS on0/runtimeaudit9/nohostkernelreads. Sourceequation/model/sampler proofs unchanged; actualmaterial_task_runtime_verifiedFALSE/completeTGSmissing. Logs materials-export/native/followthrough.log, materials/native.json. No rerun of completedfull750 or completedmaterialstages.

Patchqueue3271429 TERMINALfailed beforemath: custom TT lowering registered before JAX backend discovery. Preserved contract/logs/exactoldadapter source in tgs-contact/history/export-platform-registration-v1. Fixed initialization order only. Retry3290538 TERMINALfailed on unsupported stablehlo.gather caused by combining static slicing/indexing with a newaxis in JP indexing. Preserved fullfailednative-program/contract/logs/exactnative+JAXsources in history/static-contact-slice-v2. Equivalent contiguous slicing followed by separate expansion removesALLgathers, retains original math, all32cache/full2402manager coverage and original tolerances. CPUStableHLOpreflight checkedzero gathers (patch-preflight.stablehlo.mlir), completeCPP/tensor153fixtures rerunPASS. Logtgs-patches-static-slice-reference.log. decplm_patch_followthrough now supports retry after a TERMINALchecked materialpredecessor only after currentsealedmaterialreference/export/graphs/actual5+1nativeproof ANDactual750geometry/eventaudit verification. Real livepredecessor waiting path preserved. This does not restart upstream completed work or bypasshardwarelock.

Actual finalpatchcontroller3293259 TERMINALchecked, export3293481exit0, native3294160exit0. All153nativefixturebatches PASS, all2402managers/7757slotsthrough8steps,114recurrentnativecache calls (6steps*19batches) with actualnativecookie+validmask outputs feedingnextcall. Metadata/IDs/membership exact; kernelhosttensorreads0. Same existingCPU/C++sourcegates, allnumericerror tolerances unchanged. Patch runtime/fullTGS/taskflagsFALSE. Actualsourcegeometry/pose fixture not original-taskTGS execution. Finalreports tgs-contact/native.json/followthrough.json; no need rerun these on nextturn.

Cloned official PhysX tag106.1-physx-5.4.2 at third_party/PhysX-5.4.2, exactHEAD19542b61c4fee8e5aaa97f10455933488383d092. Fulloriginalheaders/source retained withlicenses. Sourcefindings now established: SDK articulationcfmScale default.025, offsetSlopdefault0 (PxvDynamics.h); linkCFM scales maxlinearspatialresponsediagonal (DyFeatherstoneArticulation/ForwardDynamic); pairusesmaxbodyCFM; ScShapeInteraction combinesoffsetSlop bymax; ScScene negates positive configured bounceThreshold (thus -.5 tosolver for.5m/s cfg). SDKmaterial default flag eIMPROVED_PATCH_FRICTION=4, giving .5frictionscale withtwoanchors; earlierzero-flagmaterial/projection/patch component fixtures remain explicitlynumeric, notfullSDKequivalence. Kit/USD actualparameterbindingstillUNVERIFIED; do not treat SDK defaults as established originalKitoverridevalues. Relevanttask/USD sources show no direct CFM/slop override, but that alone does not proveKitbinding. OriginalfullUSD has nestedarticulationiteration attrs; cfg4iterations precedence/effectiveSDKbinding needs faithful treatment at integration.

New jax_tgs_rows.py: fullworldCOMbodyJacobian from cdof/subtreeCOM/xipos/staticancestor mask; full-chain spatialresponse JM^-1J^T; CFMfromlinearresponse; exactnoncompliant TGSnormalsetup andnormalrowiteration incl pre-slop angularrelativevelocity for bounce, scaledslop/strictcomponentthreshold, invTotalDt vsinvSubDt, restitutiontarget, kinematicadjustments, maximpulse and NEGATIVE maxPenBias cap. Frictionprep uses original velocityprojected/fallbacktangentbasis (.0001/.70710678 thresholds, fallback2[-ny,nx,0]),COMlocalanchors/error, .8invSubDtstrongfrictionbias eveniflowerbiasCoefficient, p8/response+CFM, improvedfrictionscale. friction_step uses source two-tangent radialstaticthreshold/dynamicclipping, accumulated/broken flags, positionaldelta-motion/target terms, source bodyspatialvelocityupdates. These isolated rows do not solve allcontacts/drives jointly or advanceTGSphysicaltime.

New physx_tgs_row_oracle.py compiles UNCHANGED original setupExtSolverContactStep and solveExtContactsStep, original frictiontangent/rowblocks and complete original frictionpairiterationloop; ORIGINALfoundationSIMDmath, CmSpatialVectorV and originalsolverrowstruct declarations. Explicit dense6x6articulationresponsefacade suppliesphysicalworldCOMresponses; payload is exposed as equivalentfree6DoFbody, notfullSDKrigidpreconditioning ABI. Negative restitution/compliant branch rejects before C++ entry (stubabort unreachable), originaltaskrest0. CompilestrictO2,-DNDEBUG,-ffp-contractoff; actualrepoHEAD+375headers/sourcefiles+bridge/library SHA recorded, includingCFM/default/bounceprovenance files. Initialbridge compile mistakes (V3StoreU expectsPxVec3ref; BAllTrue4returnsBoolV) fixedonlyownbridge tostore3helper/BAllEqTTTT; originalmath untouched. No permissivecompile/tolerance relaxation.

New decplm_tgs_row_reference.py requirescurrentfullpatchsourceproof and seals original54body118geom54DoF model/layout/actual8nativeconnectedforcedrecordings/properties/materialcoefficients/allnewmath/helper/sourcefiles+SDKheaders. IndependentCbodyCOMJacobians/maxerr9.52e-8; fullCmasssolve/response checks maxrelativeimpulseforcebalance6.604e-6 on CPUfixtures. Full8*7757normalrowssetup+isolatediteration and actual8/8/6/1anchors repeatedafterresetwithSDKflag4/.5scale (fullpose numericfixture only) match originalSIMDoracle. Added64numericalbranchrows coverrestitution/kinematics/separation/slop/zeromassresponse/previousimpulses/nonzeromotion/limits/strongdisabled. 18sealedNPZs, CPU PASSnormal/frictionprep/iteration. Initialnormalsettings maxPenBias=-1forall numericrows demonstratecap, notcompleteper-bodyoriginalauthoring binding; allIsaacbinding/fulltask/TGStimeintegratorflagsFALSE. InverseM is an independentCPU numericfixture, notnativeinverseexecution. Report tgs-rows/reference.json, logtgs-rows-reference.log. Reportperfieldabserrors float32largeangularresponses up to~.0006, normaliterphysicalvelocityerrors~1e-6; relative/originalnumericgatesheldfixed.

New jax_tgs_scene_rows.py links actualdevice54bodyJacobians->bodyresponse/CFM/COMvelocities->percontact/frictionrows using fixed tensorselectors/matmul, nounsupportedgathers orhostphysics. FullCPUchain independentlymatchesCPPall8cases. Scene/rowequations explicitly usephysicalworldCOMspatialbasis, not SDKbinaryABI. New decplm_tgs_row_native.py exports14shape-specificoriginalscene+branchgraphs after currentCPU/sourcegates, CPUStableHLOpreflightnogathers, prunedABI/graphsourcehashes. Actualnative52cases=6stages*8fullstates+4branchstages, allPASS. DeviceJacobianactualbuffers feed nativebodyresponse/velocity, those actualoutputs feed normal/frictionsceneprep, then their actualrow/velocity outputs feed normal/frictioniteration. Hostreads arecomparisonsONLY; kernelhostreads0/runtimeaudit9. ExplicitCPUfixtures supplyinverseM/contactgeometry/anchorlevers, so nofullTGSstep claim. Raw52nativeNPZoutputs+SHA savedunder native-outputs. MaxnativeJacvsCPU5.96e-8,bodyresponse.0009765625 (largeangularterms),normalscene.0006103515625,normaliterationvelocity1.5497207641601562e-6. No numericalgate/tolerance changes duringactualnativevalidation.

Actualrowcontroller3301245 TERMINALchecked, export3301274exit0/native3302276exit0. ChildenvTT_VISIBLE_DEVICES0/actualFDonly/dev/tenstorrent/0 confirmedlive; allother31untouched. Rowproof native_original_scene_tgs_row_chain_verifiedTRUE, full_scene_steps8/cases52; tgs_task_runtime_verifiedFALSE/complete_physx_tgs_verifiedFALSE/original_isaac_parameter_binding_verifiedFALSE. decplm_tgs_row_followthrough checks currentactualcompletedfull750/material/153patch+114recurrence proofs beforehardware; rejectsstalesources/headers/fixtures. It never opensnewhardwarewithoutphysical0lock.

Webowned8010 deployedfinalPID3306371; originalsource8000PID2382163untouched. read_parameter_validation_owners now actual/procconfirmsnewtgs_rows owner; existingstartup/resumeexclusionpreserved. source_profile.tgs_rows showsCPP/CPU/native/owner separately, nofullTGS/taskcredit. Material/patch rows actualnativePASS, intervalfull750auditcomplete shown, actualfinalframe750loads. BrowserrealpagePASS/noJSerrors, enabledstartafterallownersfinished, newrow: originalSIMDCPP PASS/full7757/NPU PASS/actualcontact+driveintegrationincomplete. Screenshot dashboard-tgs-native-rows-and-full-interval-evaluation.png visuallyinspected, qa/tgs-row-dashboard.json. APIall3material/patch/TGSoperatornativePASS andfull_npu_task_readyFALSE verified. README/current_scope correctedtocompletedfullintervalandactualoperatorproofs; nofictionalnewphysicalsolverexecution.

Missing/staleinput/SDKheader/fixtureguard tests + material/patchgates andrealprocessrowownerreservation/APIregression34PASS; syntaxchecksPASS. ExistingStarlette/httpxdeprecationwarningonly. ModelSHA0534343551b29198c70fce5eb7db6f5fe3d4c6c0ca6d6e9572d4bb8067a8f36c andnominalenvSHAe621d44e1b44054abdad414f8aff823de602adf3213fad3ab6d55a4293dd1893 unchanged. Newmath/helpermodules separatefromcheckpoint-boundoldphysicaladapters; completedoldrecordingsremainvalid.

NEXT: do not replayfinished750/material/patch/rowcomponentjobs. Revalidate currentterminalproofs/currentCPU+nativehashes. Implement REALnative TGS/contact runtime integration: persistentpatch outputs→rowprep→sequentially/coupledallcontacts+implicitdrives/jointspeed/limits and spatial/generalizedimpulsepropagation→4positionmicrosteps/posemotion/timeintegration, with native mass-factor/response solves (replace inverseM fixture input inactualruntime), realNPUcontactgeometry/COMframes/anchorlevers instead ofCPUfixtures. Whole-articulation cross coupling on impulseapplication must be preserved even though sourceprepunitresponse sums separatebodyresponses. Sourcecontactoffset/speculativecontacts mustuseeffectiveper-shapepair offsets, notuniform1e-5 selection fromthenumericfixture; originalrobot/cubeoffsetandmaxdepenbindings notyetcomplete. Materialcombinedflags/restitution andSDKdefaultimprovedpatchfriction mustpropagate; sampledmaterialintegrationandactualmaterialrandomizedoriginaltraining/evaluation remain. Existingmass/gaintraining24controls/20updates has noactualintervaleventtraining (eventsstart5s), so do notclaimfullDRtraining. Fullbatchedphysics/original4096envtraining, sustainedholding/SDKbinding/KitRTXscope remainunverified. CanaddnewTGSWorld/Env ratherthanmodifyoldsource-boundadapters andinvalidateproofs. No goalcompletion/blocked audit satisfied; goalACTIVE.


2026-10-17T02:11:38.791643+00:00 — full-scene native coupled TGS integration and continuous runtime bring-up
Previous goal work completed the coupled source-row systems; the subsequent device-use question was read-only. This goal turn makes concrete progress on the actual continuous full original scene, without changing the goal or granting task-success credit. Only physical chip0 is authorized for this work. Actual /proc FD inspection confirms chip0-only computation; tt-smi opens all 32 for monitoring. Original project/API8000 remain untouched.

Implemented jax_tgs_island/manager/broadphase, original pinned SIMD contact and original force-drive/limit C++ helpers, whole-manager spatial impulse propagation through the full native 54x54 inverse mass from the real qLD factor, all36 hinge constraints and four pose advances. Full-scene CPU8 systems and actual native8 systems/556calls pass, with raw output SHA files. Native inverse identity residual around1.4e-6 and whole-frame impulse residual around1e-6. These eight systems are independently initialized recorded scenes, not a continuous task. Existing native material/patch/52row-chain proofs remain intact.

Pinned PhysX uses TGS biasCoefficient=2*sqrt(1/positionIterations)=1 for the authored4iterations; normal/friction prep independently caps its coefficient at.8. Source force-drive impulse cap uses maxForce*totalDt, not subDt. Source joint speed impulses include CFM and sequential coupling, so measured excess around.0245rad/s is explicitly retained; strict_all_joint_speed_bounds_verified=False. Source pre-frame scaling reduces all18 hinge velocities in each articulation by one common ratio, leaving free-root velocities untouched. SDK recursive scheduling, Kit parameter binding and separated-witness completeness remain unproven. No hard posthoc clip was added.

New decplm_tgs_world connects original native kinematics/narrowphases/dynamics/controller, sampled native materials, persistent32slot patch caches, global contact+joint impulses, native pose/time advancement and native body contact impulses. Host dispatch reads binary flags only. New connected recorder starts from actual control318 of full750 policy-0e2d617e4e554a99, actual startup properties, persistent local wrench and real recorded319/320 commands. Eight consecutive new physical steps feed their own computed poses into the next native collision query. This is a numeric counterfactual command replay, not adaptive policy task success. Independent comparison owns a C shadow trajectory and original C++ impulses, with shared native narrowphase witnesses; it also audits all2402 AABB pair bits/185 group bits and total impulse balance. Raw NPZ SHA gates and new task-entry tests reject stale evidence before device open.

First continuous attempt3360006/3360013 terminated on genuinely missing newly active narrowphase groups g4 and g113. Preserved under tgs-island/history/connected-missing-g4-g113. Added read-only recorded-geometry fixture input to decplm_collision, then compiled and actually validated full g4/g113 on chip0, including failing geometry and independent overlaps. Expanded geometry audit passes CPU/native comparison through.04m range, without SDK witness completeness credit. Repair controller3364521 reached record, whose worker3369242 terminated on native concat TILE-layout mismatch before any completed step; preserved under history/connected-concat-layout. Both original runtime source bytes restored from exact reverse patch and hashes match recorded failures. Fixed runtime concatenation with the existing device TILE concatenation helper; no CPU material/contact computation was introduced. Omit captures of unused legacy solver traces in the new connected core factory, while retaining native eager fixed-slot execution. Current controller3374167/record3374170 are live; do not restart on an observation timeout.

New decplm_tgs_env and decplm_tgs_task prepare the original52/45/104observation and two-policy path, original rewards/termination, startup mass/gains/materials and original interval events. Pair-filtered force observations reduce actual native solved impulses and check their sum against all54 native body contact forces. Historical solver checkpoint/resume ABI is explicitly unsupported by the new profile. Task entry requires complete current connected native+C++ comparison and sealed outputs. The new worker and original runner adapter are not yet executed; they earn no training/evaluation credit. New task followthrough can launch the full750 adaptive episode only after that gate. New FastAPI owners/progress rows expose actual process state and reserve startup/resume while validation runs. Browser live progress row/no JavaScript errors/disabled launch checked. Focused current coupled gates+HTTP reservation tests32PASS; previous row gates also passed. Whole goal ACTIVE, not complete.


2026-10-17T02:30:05.584539+00:00 — continuous4 native states and full g33 collision repair
Corrected TILE concatenation permits four real connected native steps from the actual control318 scene. qpos feeds next native kinematics/collision, with no state injection after start. Raw NPZ and momentum-prefix-audit under history/connected-missing-g33: all four finite; total momentum relative residuals3.5e-7..4.7e-7. Before fifth step the new broadphase truly activates g33 (30 original full-hull mesh pairs/120slots), so execution stops instead of skipping it. This prefix is not the required full8 independent C++ shadow proof and earns no task success.

Full g33 export initially OOMs on17,557,585,920B tiled repeat. large_repeat_runtime keeps oversized static-shape broadcasts row-major on device; this removes that OOM and matches initial three native fixtures, but exposes actual overlap contact-point error. Preserved raw OOM under history/g33-repeat-oom and original six full-group references/program under history/g33-expanded-gather-mismatch/original-g33. No geometry simplification, pair culling, tolerances or success conditions changed.

Selected-edge diagnostics over the full30pair geometry show best_edge_idx51043 correctly matches CPU. CPU edgeA index13 endpoints are expected; native expanded A-coordinate lookup instead returns original edge233. B endpoints match. This isolates the failing expanded-coordinate selection path, without claiming which individual low-level repeat/gather/reshape kernel causes it. The compact-edge rewrite leaves all SAT tests and winning index unchanged, deriving A/B compact indexes with float32 floor/remainder and selecting original compact edges by native one-hot matmul before the unchanged closest-segment routine. All six complete original g33 CPU fixtures are bit-for-bit unchanged (all three output arrays zero error); report compact-edge-cpu-equivalence.json. The corrected full30 native group now passes all six fixtures, including actual failing geometry and both deliberate overlaps. Native active-position error0 in overlap3/4; normal error~1.2e-7. SDK witness/parameter equivalence still false.

Native g33 variant is explicitly component-contact-g33-compact-metal.json. Historical component-contact-g33-metal.json says requires_layout_adapter/passedFalse so legacy worlds cannot silently load a graph requiring the new layout adapter. New eager TGS core validates graph, compact-selection source and layout-adapter SHA before device construction; installs the adapter before any core warmup and includes g33 in exact fixed contact assembly. Original asset/mass/gain/reset/event setup is retained via a constructor factory binding in the isolated new TGS worker. All historical physical files/proofs remain unchanged. New TGS task profile still blocks hardware until full8 continuous proof and SHA-sealed raw outputs pass.

Diagnostic failures are preserved: dense gather consteval OOM from inspect.getsource accidentally seeing original, unrevised source; single-pair diagnosis hits a different L1-slice path. Fixed probe AST capture to use the actual existing edge-expansion transform; full30 diagnostics then complete. First post-repair record was intentionally SIGINTed BEFORE any physical step so variant publication could be bound before core construction; history/connected-variant-publication/orchestration-interruption.json records this, not a physical/numeric failure. Current controller3404094/record3404112 have current variant bound and are live; preserve their handles. New step8+C++ comparison and adaptive original policy execution remain pending. Do not rerun finished component proofs or original750.

Focused full-scene/stale-source/raw-output/graph guards and FastAPI process-exclusion tests37PASS, syntax checksPASS. Owned FastAPI8010 is3388388 before final redeploy; original8000 remains2382163. Need final current-state check/browser screenshot and update this PID after deploy. All native activity remains chip0 only. Whole goal ACTIVE and unachieved; full original adaptive TGS evaluation/training, sustained hold, complete SDK binding/witness behavior and batching remain.

Final web redeploy of this interval: owned8010 PID3406459, original8000 PID2382163 unchanged. Real browser PASS/no JavaScript errors, launch disabled during actual live connected owner, g33 native30pairs/6cases PASS and CPU equivalence PASS visible; screenshot qa/tgs-compact-g33-native-and-continuous.png and qa/tgs-compact-g33-dashboard.json. Current connected worker3404112 confirmed TT_VISIBLE_DEVICES=0 and only /dev/tenstorrent/0 FD. First post-repair physical state recorded, with SHA identical to preserved original native first step. Full8 comparison remains pending; preserve controller3404094/worker3404112.


Continuous native8 and independent proof completed; actual original adaptive task running
The completed native recorder has8 consecutive physics steps/32pose substeps, all15 new kernels actually called, no CPU physics fallback. Original monolithic comparison failed at free-shadow step1 on one0.002728N transverse-force component. Rather than increase tolerance, measured all8 independently evolving C states: original pose/velocity/momentum assertions all pass (max position3.1605362893483147e-6, velocity0.00025653839111328125, native momentum7.741548430832368e-7). Intermediate force/smooth torque comparisons between already different states show the tiny feedback magnification; the initial failed validation remains preserved.

New decplm_tgs_same_state_audit replays all8 actual before-state inputs with independent C kinematics/mass/control/wrenches, original C++ contact+joint helpers and persistent source patches. Every original component assertion passes unchanged. New decplm_tgs_connected_audit composes these strict same-input equations with the unchanged free-running state/continuity assertions, sealing both reports, original template/validator sources and all8 raw outputs. Canonical connected/validation.json PASS explicitly retains original_intermediate_shadow_force_gate_passed=False and the discrepancies. Source SDK collision witnesses are still shared; no SDK/Kit equivalence claim. This corrects comparison context, not numerical tolerances, and no reference state feeds NPU stepping. TGS task entry now requires BOTH audits with exact input/source closure and actual8output hashes. Missing free trajectory, modified reference and changed raw state reject before hardware. Focused gates/HTTP/process tests39PASS.

Actual new750-control original adaptive evaluation policy-tgs-c68af4b4841248a9 launched after completed new gate. Controller3415603 / physical worker3415637, chip0 only. Worker INITIALIZED in137.656s and completed first actual control /4physics steps: full original actor(1,2,52), critic(1,2,104), lower checkpoint45, control36, original reward/termination, all-native new contact physics and pair-filtered force sensor cross-check, finite, no termination. First control19.945wall seconds for.02sim seconds, not a performance/speedup claim. Native learned upper+frozen lower are active; no recorded-action replay is used in this actual task run. Actual render frame/status/continuous per-control NPZ and original CONTROL log format are published to existing FastAPI. No full-task success yet, no TGS training credit yet; old checkpoint resume is explicitly unsupported.

Preserve live task/controller handles and do not rerun8/material/patch/row/g33 proofs. Independent task audit follows actual episode end; if a genuinely new group activates, preserve failure and compile/check that original geometry before a fresh task run. Source binding/separated witnesses/fullrecursiveSDK dynamics/batching/training/sustainedholding remain whole-goal work. GoalACTIVE, not complete.


2026-10-17T03:26:08.933777+00:00 — source defaults, live-prefix/web integration, and variable full-scene TGS CPU implementation
Previous device-use response is classified as VERIFIED WAIT: actual live worker3415637 was inspected via /proc and its physical FD0, with42 committed controls. This goal turn is PROGRESS: implements variable phases/advancement, executes original SDK scheduling, verifies eight complete numeric source-scene systems, and deploys corresponding actual web evidence. Goal remains ACTIVE and incomplete.

The preceding implementation interval added an immutable-prefix audit and observer: decplm_tgs_live_audit snapshots the committed control boundary, ignores an uncommitted N+1 trajectory row, checks exact per-control hashes and full original state/action/observation dimensions, and independently computes payload geometry/hold predicates with C kinematics. decplm_tgs_live_watch3425510 observes exact worker3415637 and never restarts physics. Currently native task policy-tgs-c68af4b4841248a9 is running at 51/750 controls, prefix audit PASS through 51; maximum corner-record error 4.7411644832351385e-08. Pinch/lift/move remain False/False/False. A prefix is not a complete episode or strict joint-speed proof. Physical NPU worker3415637/controller3415603 remain unchanged, TT_VISIBLE_DEVICES=0 and actual FD only /dev/tenstorrent/0. All other31 unused by this work. Existing original API8000 PID2382163 untouched.

FastAPI now supports a new source-tgs episode via decplm_tgs_web_launch/web_run with a selected verified learned upper checkpoint, current sealed continuous-proof preflight, shared physical lock and owner exclusions, fresh episode/<=750 controls, child-owned status/launch.json race protection and a CPU episode audit after native exit. Old physical resume is rejected. No extra hardware worker was launched; live-owner duplicate POST returns409. Pending launch histories are visible without overwriting status. Prefix audit JSON downloads and observer liveness are shown. Current prototype still4position/0velocity, cannot claim full original Isaac settings.

Pinned IsaacLab-v2.1.1 HEAD90b79bb2d44feb8d833f260f2bf37da3487180ba is cloned. decplm_tgs_source_bindings executes its real traversal/setter functions on actual original USD session layers with an explicit attribute-access facade, not Kit PhysxSchema plugins. Robot root authored32/16 is overridden by task4/0, self-collision enabled, all26 bodies authored, None collision properties retained and source files unchanged. Actual Kit parser/version is unverified. Original payload leaves solver counts/damping/depenetration unauthored. Preserved official USD schema documentation declares payload16position/1velocity and angularDamping.05; auto contact offsets use a sentinel. This identifies a real inherited-settings gap relative to the current global4/0 prototype. Do not change original assets to fit the prototype. Source authoring, documented-defaults and component iteration reports are visible separately.

jax_tgs_iteration_plan + decplm_tgs_iteration_reference verify the full54DoF/57-position scene component masks and minimum requests against actual pinned SDK count-reduction lines, all8 topology patterns and all8 actual continuous-native frame topologies on CPU. These are minimum component counts, not proof of actual CPU/GPU batching; SDK may over-iterate disconnected groups. Existing actual continuous8 prototype proof is unchanged and does not establish16/1.

New jax_tgs_variable_frame implements runtime-input counts, subDt/bias/elapsed/phase flags, final velocity minPen=0 and pose/motion advancement only for positional iterations. Zero-dt velocity passes preserve original position/motion bits despite quaternion normalization. New physx_tgs_schedule_oracle executes UNCHANGED pinned DynamicsTGSContext::iterativeSolveIsland with recording-only body/constraint facades. Ten count/contact/no-contact cases check source phase ordering, elapsed time, exact position-advance counts and no advancement after saveVelocityTGS. Facade records scheduling only, no physical SDK solve claim.

New decplm_tgs_variable_reference uses an explicit whole-scene16/1 numeric batch across eight independently initialized FULL original54DoF scenes, original sealed mass/witness/material fixtures, source row preparation and unchanged C++ SIMD contact + source drive/limit helpers. All8 pass current preparation3e-5, impulse5e-5 and integration2e-6 gates. Maximum same-input manager velocity error 6.9360066774493134e-06; max C integration discrepancy 1.1900438945389169e-07; whole-frame impulse residual <= 3.3748454763778784e-06. Final velocity sweeps make nonzero velocity changes while qpos/motion/time/drive buffers stay exactly unchanged. Native iteration runtime, exact SDK recursive ordering/batching, original Kit default binding and task success remain FALSE. This is eight numeric systems, not a continuous policy rollout or new NPU run.

Precision investigation preserved two failures: separately rounded prep inputs amplified a manager comparison, so prep is independently checked and solver now compared at IDENTICAL prepared inputs. CPU XLA joint fusion still fails a captured16/1 case0/phase11 by0.0002269744873046875rad/s; fast-math-disabled compilation also fails, while separate float32 operations match all SIX original C++ output arrays bit-for-bit. decplm_tgs_rounding_diagnostic seals exact13input/sixoutput arrays and records all three execution modes. Original tolerance is unchanged. The CPU reference explicitly uses separate float32 joint primitives, consistent with the separate TTNN emission structure, but native rounding is still unverified and cannot be inferred from this CPU result. Failure sources/logs/reports/raw inputs retained under tgs-variable-frame/history. No original live solver or source-bound SDK/header/graph was edited.

Actual runtime-dispatch-profile.json verifies current graph SHAs and multiplies AST TTNN API sites by real program counters. At40controls it estimated1,917,862.75 API invocations/control, including2520 empty full manager preparations. This is static dispatch estimation, NOT measured device utilization, kernel count, FLOPs, CPU timing decomposition or speedup. It motivates future binary-empty filtering and capture/fusion but does not demonstrate a bottleneck or fallback.

Owned API8010 redeployed PID3468797. Real browser QA PASS/no JavaScript errors, source-authoring and inherited16/1 vscurrent4/0 gap visible, variable CPU10schedule/8scene PASS explicitly NPU-unverified, learned preset auto-select/<=750/full properties and active launch exclusion confirmed. Fixed the current TGS run being mislabeled as legacy physics: now explicitly TGS prototype4/0. Actual native frame41/.82s loaded and visually checked as original two Go2+D1 and payload. Evidence qa/tgs-variable-frame-and-source-gap.json/.png and qa/tgs-current-native-scene.png; duplicate POST409 and prefix artifactGET200. Local browser needed existing libcups library path; initial launch failure and async selection timing in QA were corrected without modifying the browser or app semantics. Focused web/live-prefix/contracts/island/trajectory tests51PASS; syntax checks PASS; existing Starlette warning only.

NEXT: preserve live750 baseline and observer handles; do not rerun completed component/native8 proofs or restart on observation timeout. Implement/export and actually verify the variable16/1 phase/integration path on NPU0 when its shared owner finishes, then integrate per-component/batch request handling in a NEW version rather than mutating live4/0 graphs. Resolve original payload angular damping/depenetration and automatic offsets with target Kit binding; actual SDK recursive articulation/separated witnesses remain missing. Full original adaptive success with retention, randomized TGS training/evaluation and original batched environments remain goal requirements. Completion is unproven; no completion or blocked update warranted.


2026-10-17T03:35:05.146658+00:00 — native variable-count pipeline and continuous-world adapter prepared
Previous goal turn classified PROGRESS: implemented variable phase/integration and full8 CPU/source systems, isolated CPU fusion rounding, deployed source-gap evidence. This turn is PROGRESS: adds actual native export/check programs, full native source-comparison execution pipeline, a continuous full-scene world adapter and a real queued supervisor. No new native success is claimed; goal ACTIVE.

New decplm_tgs_variable_native validates current source/SDK/raw8 CPU gates and the completed original native full-scene chain before TT backend use. It reuses14 sealed old programs (excluding fixed-dt integrate) and exports3 new programs: ordered phase outputs, contact minPen settings, and variable advancement. CPU/pruned-argument output equality and StableHLO no-gather preflight PASS for all3, with adapter SHA in preflight.json; no NPU was opened. Export obtains the same physical0 lock before publishing its contract or loading the TT backend. The full native runner is prepared to check all source-scene8 systems with real device inverse mass, patch preparation, manager/joint coupling,16position/1velocity phases, exact final velocity pose/motion/clock/drive preservation, final.005s clock, raw full-frame outputs and unchanged original C++ comparison/momentum tolerances. Exact failing input/actual/expected arrays are saved on component comparisons. This worker HAS NOT RUN YET. Actual Kit default binding/SDK recursive batching and task success remain false.

New decplm_tgs_variable_world.VariableTgsWorld connects original full54DoF kinematics/narrowphases/controls, real sampled material combination and persistent patches, all36 joints, native body impulses and next-state advancement to the new16/1 chain. It precomputes native phase descriptors, derives16/1 prep settings for every original manager, uses the positional or velocity minPen on device, and advances time/pose only during position phases. Construction rejects absent/stale actual native8/16/1 evidence BEFORE base construction. It has not been instantiated or physically stepped; continuous own-state validation must precede adaptive task entry. Fixed4/0 original runtime and live task source/SDK/graphs are unchanged. This is explicitly a numeric whole-scene batch, not actual minimum component scheduling or full Isaac/Kit fidelity.

New decplm_tgs_variable_followthrough checks EXACT /proc module/run identities for current worker3415637 and controller3415603, excludes zombies, and probes the shared physical0 flock. It waits for both live handles and the lock to clear, then rechecks immutable source/reference hashes before export/run. It never stops/restarts the predecessor or retries a failed stage. A first waiting-only supervisor3478897 was deliberately stopped BEFORE ANY CHILD OR DEVICE STAGE to add final native clock preservation/assertion. Its empty-step waiting report/log and explicit superseded reason are preserved in history/queue-before-native-clock-guard. This was a candidate guard edit, not an observation timeout or physical task restart. Re-ran current CPU/pruned ABI preflight; source SHA is current.

Actual final supervisor3480341 is LIVE, statewaiting, steps=[], predecessor={'worker_live': True, 'controller_live': True, 'physical_device_lock_busy': True}. Its actual /proc FD inspection shows NO /dev/tenstorrent descriptors. All existing computation remains physical0 only, worker3415637 actual FD /dev/tenstorrent/0 and TT_VISIBLE_DEVICES0. Current original adaptive baseline policy-tgs-c68af4b4841248a9 staterunning, 60/750 controls, independent prefix PASS through60, pinch/lift/move allFalse. Controller3415603 and audit observer3425510 remain live; no restart. API8000 PID2382163 untouched. No new full-task or training success credit.

Added variable candidate validation-owner reservation to decplm_jobs/read_parameter_validation_owners, so queued/export/native work participates in existing launch exclusion. Status includes actual preflight/native/followthrough separately. UI displays actual waiting supervisor and predecessor/physical-lock status, explicitly separates CPU8 from pending native8 and continuous policy validation, and keeps active4/0 task preset unchanged. Owned API8010 redeployed PID3480465. Real browser QA PASS/no JS errors, actual pending supervisor confirmed, no new native report falsely shown, prototype label/source16/1-vs4/0 gap and learned preset correct, duplicate POST409, prefix artifact GET200, actual native frame51/1.02s loads. Evidence qa/tgs-variable-native-queue.json/.png and qa/tgs-native-queue-current-scene.png. Source/API checks confirm physical worker continues.

Meaningful regression checks: incomplete CPU8, changed original source/raw fixture, occupied physical lock preventing contract publication/TT import, unverified continuous-world construction rejected before base construction, exact real child process identity and shared-lock state checked. Combined focused variable/web/prefix/contracts/continuous/trajectory suite57PASS, existing Starlette warning only. Syntax/current preflight/source-closure checks PASS. No completed native/material/g33/continuous8 or full old750 proof replayed.

NEXT: preserve current physical worker/controller/auditor and new waiting supervisor handles. Do not run a second hardware worker or restart on timeout. The queued pipeline will export/check native16/1 after actual predecessor completion and a free shared lock; inspect its actual child/log/result then, fix failures while preserving raw evidence. If it passes, record and independently replay NEW continuous16/1 own-state physics before exposing a new task preset. Resolve inherited payload angular damping/depenetration and automatic offsets/installed Kit schema; component/island scheduling and recursive SDK fidelity remain. Full original adaptive pinch->lift->move with retention, randomized TGS training/evaluation and original batching remain explicit goal requirements. Goal not complete or blocked.


2026-10-17T03:48:39.852416+00:00 — actual installed CPU SDK settings and complete shape-to-native parameter map
Previous goal turn PROGRESS: implemented native16/1 export/check pipeline, a gated continuous-world adapter and real queued supervisor. This turn PROGRESS: actually executes the installed CPU SDK parser/getters on the ORIGINAL USD assets, resolves missing settings at the SOURCE timestep, maps every collision shape to native inputs, and exposes the findings on the actual web. Full goal ACTIVE and incomplete.

New decplm_tgs_sdk_bindings uses installed ovphysx0.6.3 with its own shipped PhysX5.11 headers (encoded84606976) and official ovphysx_get_physx_ptr API. Small C++ shared getter bridge uses typed SDK virtual getters, not arbitrary memory reads or simulation substitutes. Actual Python loaded libovphysx SHA8f4a9f7a5e3edf7cbed9516c8dadf4c46e42a9dee86a36ccf236994ea3bd2a1b matches the SDK package library. runtime-provenance.json seals this. Schema plugins are REAL installed codeless schemas, not the earlier facade. Hard CPU-only mode is set before instance creation and checked. SDK warmup advances its documented minimal~1ns timestep; there is no policy/task rollout here, no CUDA/NPU runtime backend or fallback. Assets and pinned5.4.2 sources unchanged.

Owned scene references both complete original go2_d1_center_contact_pad_flat_corrected.usda robots and actual cube.usda with source scale[.5334,.381,.7], plus an infinite ground plane. Source robot rigid/articulation overrides, floating root/self-collisions, payload contactOffset1e-5/mass1 and source200Hz/gravity9.81/bounce.5/friction.04/.025 applied. Core physics:kinematicEnabled authoring is dispatched to the correct USD namespace; an earlier equivalent value was already false in the cube USD, and all resolved arrays remain bit-for-bit identical after correcting that redundant prefix. Native articulation flags2 means force drive limits enabled, fixed base/self-collision-disable bits0. Actual two articulations each26links/18DoF/4position/0velocity. All53 dynamic bodies and72 actual collision shapes are read. Same53 bodies/72colliders map one-to-one to original full54body/118geom/54DoF native model;46geoms are visuals, not missing collision shapes. parameters.npz contains mapped contact/rest offsets, body damping/caps/CFM/slop and actor requests[[16,1],[4,0],[4,0]]. NPU parameter integration remains FALSE; source nominal mass arrays must not overwrite a sampled startup model if integrated later.

Actual installed SDK payload: pos16/vel1, angularDamping0.050000000745, linearDamping0, maxDepen3m/s, maxAngular100.000038rad/s, maxLinear~1e16, CFM/slop0. Robots: CFM.025, slop0, maxDepen1, authored maxAngular1000rad/s. Floor contactOffset.02/rest0, payload1e-5/rest0, robot contact offsets span.0004905000096 to.0018799998797m at SOURCE200Hz, rather than current NPU prototype.02m. Source scene getter reports toleranceLength1/speed10/gravity9.81000042/bounce.5/friction.04/correlation.025/TGS1/GPU0/stabilization0. Original installed Kit version and binary equivalence to pinned5.4.2 remain unverified; do not flip original_isaac_parameter_binding_verified or complete_goal flags.

Important measured dependence: initial SDK query omitted source frequency and defaulted60Hz, producing uniform robot.005450001m; that full scene/report/library/log is preserved under history/60hz-no-ground, not accepted as source settings. Official Omni Physics collision documentation says auto-offset depends on scene gravity, timestep and geometry extent. NVIDIA maintainer source snippet gives max(2*dt^2*max(g,1),.02*min(AABBdimensions))+positiveRest. At200Hz direct getters and independently computed formula agree for ALL70 robot colliders; max error 7.450580603862722e-11m, unchanged2e-6/2e-8 comparison. Initial bounds getter handled box/sphere/capsule/convex-mesh but not SDK5.11 convex-core cylinders, so24 geometric checks were false despite valid parameter queries. Preserved history/200hz-unsupported-convex-core-bounds. Adding actual core cylinder height/radius/margin produces all70 PASS without changing any queried shape setting or tolerance. Other retained failures: unavailable pxr in MJX-only environment (no SDK run), and incorrect Stage.close cleanup after a partial53-body query; fixed to detach/destroy with cleanup errors recorded, then actual primary-environment query completes cleanly. No physics source/runtime proof was overwritten.

Primary references: https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/rigid_bodies_articulations/collision.html and https://forums.developer.nvidia.com/t/default-contact-offset-is-10cm/306623 . Installed SDK generated schema and native headers/library hashes are in the report. This establishes installed5.11 settings only, not the original unidentified Kit parser, SDK5.4.2 whole-engine equivalence, narrowphase witnesses or policy task success.

FastAPI status exposes concise SDK query/body/shape/version summaries, actual offset gap and payload damping/cap, all explicitly CPU-only/NPU-unapplied/Kit-equivalence-unverified. Added read-only allowlisted downloads reference.json, parameters.npz and runtime-provenance.json under /api/decplm/physics-bindings. Unknown scene.usdc download returns404. Browser real-page QA PASS/no JS errors,actual recorded QA74controls and74prefix (use qa result as authority), source200Hz/.000491~.001880 vsNPU.02 visible,53bodies/72colliders and5.11 version scope visible, download bytes SHA matches saved parameter arrays, all118/54 array dimensions and requests verified, active duplicate launch409. Evidence qa/tgs-installed-sdk-parameters.json/.png and qa/tgs-sdk-current-native-scene.png, actual native frame71/1.42s. Focused variable/web/live-prefix/contracts/continuous/trajectory tests57PASS, syntax/source checksPASS. Only existing Starlette warning.

Current owned API8010 PID3494274; original8000 PID2382163 untouched. Actual adaptive worker3415637/controller3415603 and prefix observer3425510 remain LIVE, no restart; taskrunning 75/750, pinch/lift/move False/False/False, prefix PASS through74. Actual worker FD only/dev/tenstorrent/0. Variable supervisor3480341 remains LIVE waiting for exact predecessor handles and physical0 lock; it has opened no NPU or validation child. No old native/component/full750 proofs replayed. Whole goal remains ACTIVE.

NEXT: preserve current task and queue. Full16/1 native systems will run automatically only after the actual predecessor and lock clear; then require NEW continuous own-state proof before adaptive task entry. Apply the now measured body/shape settings in a separate validated variant (including shape-specific broadphase/row offsets, payload damping/max speeds and depenetration cap), respecting sampled mass/gains/materials. Current queued16/1 variant still uses old numeric.02/cap inputs and cannot be called full original profile. Source5.4.2 recursive articulation/collision witness scheduling, target Kit version, original successful sustained pinch->lift->move and full randomized/batched training/evaluation remain required; no completion or blocked audit passes.


2026-10-17T04:03:52.075932+00:00 — resolved-settings full-model physics implementation and CPU8 proof
Previous goal turn PROGRESS: actual installed CPU SDK53body/72shape settings query, source200Hz offsets and full native mapping; active physics remained unchanged. This turn PROGRESS: implements source rigid preintegration in the full54DoF state, runs full8 numeric16/1 systems with resolved body/shape settings, adds a guarded full-scene runtime candidate, and publishes real CPU proof. Full goal remains ACTIVE, no native/Kit/task credit from this work.

New decplm_sdk_parameters loads only a complete current source-closed200Hz query, checks source/array/scene/original-input SHA,53body/72collision mapping and full54body/118geom identities. It rejects a different physics timestep. SDK NOMINAL MASS IS DELIBERATELY EXCLUDED from returned arrays; sampled startup/training mass, gains and material coefficients remain authoritative. Body parameters are CFM/max-depen/slop; payload settings include actual.05 angular damping and squared norm speed caps, with gravity disabled in this SECOND stage because the native free-force calculation already includes force/gravity acceleration.

New jax_sdk_rigid_velocity and physx_rigid_velocity_oracle implement/compare the UNCHANGED pinned5.4.2 bodyCoreComputeUnconstrainedVelocity from DyBodyCoreIntegrator.h with REAL pinned foundation headers and strict ff-pcontract-off compiler. Source order: gravity if enabled, nonnegative damping multipliers, squared-norm linear/angular velocity caps. The payload function uses its actual whole-scene native body COM Jacobian to get WORLD COM velocity, maps angular change through the actual rotation basis and adjusts origin linear velocity for COM offset, then applies ONLY the payload's6 generalized coordinates. Robots remain bit-for-bit unchanged. The full mass factor computes the additional generalized impulse for independent momentum accounting; there is no hard post-contact clip or sensor-force substitution. Recursive articulation/root caps and gyro equivalence remain unverified.

New decplm_sdk_tgs_reference CPU candidate uses actual source200Hz per-shape offsets/rest offsets and queried body caps/CFM/slop in ALL8 complete original54DoF/57position scene systems. Sampled property MJB, arm/leg gains and original material fixtures are retained. All2402 broadphase pair bits and185group bits per frame match independent double-precision geometry; new-offset manager coverage is checked against all7757 original contact slots rather than silently skipping unsupported pairs. Every C++ row preparation, coupled manager/joint update,16position/1velocity integration, C position advancement and final velocity no-pose/motion/time/drive invariant passes original tolerances. Maximum same-input manager velocity error 4.117078503895755e-06; maximum whole-frame impulse relative residual 3.3584786692772404e-06, including separately measured rigid damping/cap momentum. SDK-profile frame manager counts6/4/5/7/6/4/5/7. Nonzero rigid impulse norms~3.5e-6..5.6e-6 demonstrate actual adjustment. CPU reference is8 independently initialized full scene systems, NOT continuous own-state or policy execution.

A64-case exact source helper grid passes2e-6 relative/absolute comparisons, maximum absolute error 7.62939453125e-06 at large outputs; covers enabled/disabled gravity, damping saturation, zero/nonzero caps and stationary/tiny velocities with huge caps. Initial coverage inadvertently correlated enabled gravity with zero acceleration scale; corrected the grid and added an explicit nonzero gravity-effect assertion and exact disabled-gravity comparison. Preserved initial version under history/initial-branch-coverage. Replaced an arbitrary tiny-denominator floor with source-equivalent safe division. Then guarded inactive clamp lanes so cap/tiny-speed cannot overflow before tensor selection: denominator is squared speed only for an active cap, otherwise1. Two explicit zero/tiny1e-12 inputs with1e32caps were added. Preceding validated versions retained in before-zero-safe-cap-division and before-inactive-cap-overflow-guard histories; these were source/coverage/finite-intermediate improvements, no tolerance relaxation or NPU restart. Current reference/source hashes are sealed;9raw fixtures (64-case plus8full states) and3StableHLO modules contain no unsupported gather.

New decplm_sdk_tgs_world.SdkTgsWorld wires these settings to the COMPLETE native scene candidate: SDK-specific broadphase, pair-specific source offsets and rest, native CFM/depen/slop, payload COM damping/caps using actual current native mass factor/Jacobian, persistent native material/patch/contact/joint paths. It preserves sampled masses/gains/materials and accounts damping/cap equivalent smooth force separately from motors and contact sensors. Construction requires COMPLETE CURRENT ACTUAL NATIVE SDK-PROFILE EVIDENCE, exact graphs/source/SDK/raw CPU and native hashes, plus inherited actual16/1 gates, BEFORE any base constructor. That evidence DOES NOT EXIST YET, so the candidate cannot instantiate and has not been exported or stepped. New native exporter/validator and then new continuous own-state proof remain the next work; current waiting supervisor3480341 is for the earlier16/1 numeric profile with old.02 settings, not this SDK-settings profile. Do not conflate the two.

Six new meaningful guards cover excluding nominal SDK masses/preserving sampled models, changed SDK source or arrays, source200Hz requirement, full collider identity, and CPU-only evidence unable to reach the physical constructor. Combined focused SDK/variable/web/prefix/contracts/continuous/trajectory suite63PASS, syntax and original variable source gatePASS. Existing Starlette warning only. Original pinned source/header/runtime/graph bytes and current physical worker source remain unchanged.

FastAPI status now exposes sdk_profile reference/native separately and allowlists solver-reference.json download. UI labels full54DoF CPU8/8 plus64rigid cases, explicitly NPU-unverified and separate from original Kit/continuous task. Owned API8010 redeployed PID3510431; initial immediate QA connection refused during ordinary startup, confirmed same live PID and retried without another restart. Real browser QA PASS/no JavaScript errors, current source-closed proof downloaded, new result row visible, actual pending variable supervisor and prototype4/0 labels correct, duplicate physical launch409, actual frame81/1.62s loaded. Evidence qa/tgs-sdk-profile-cpu.json/.png and qa/tgs-sdk-profile-current-native-scene.png. Original8000 PID2382163 untouched.

Physical NPU0 ONLY: actual worker3415637/controller3415603 and audit observer3425510 remain LIVE, no restart. Current taskrunning 92/750 with pinch/lift/move False/False/False; last actual prefix PASS through90. Actual worker only/dev/tenstorrent/0 FD. Variable supervisor3480341 remains waiting on predecessor handles/shared lock, no hardware stage. Whole goal is open.

NEXT: preserve all live handles and existing physical evaluation. Implement SDK-profile two-program native exporter and full native8 checker (reuse current original/variable graphs, validate actual new broadphase and payload stage plus all resolved row settings), with deferred execution after actual variable predecessor completion. No extra physical device is authorized. Then NEW continuous own-state16/1+SDK-settings recording/independent replay, before exposing new adaptive task preset. Full original policy pinch->lift->move with sustained holding, target Kit binding/witness/recursive fidelity and randomized/batched native training/evaluation remain requirements. No completion or blocked audit satisfied.


2026-10-17T04:15:06.330154+00:00 — SDK-settings native pipeline queued; full-state zero-cap precision fixed
Previous goal turn was a VERIFIED WAIT/status response: actual original worker3415637 and controller3415603 were confirmed live at94/750, not merely inferred from JSON. This turn is PROGRESS: actual native export/check path implemented, full-state boundary failure diagnosed/fixed with preserved evidence, updated CPU full8 proof and compiler/64-state boundary preflight passed, second real guarded supervisor queued, FastAPI/browser updated. Whole goal remains ACTIVE; no new hardware/continuous/task/Kit credit.

New decplm_sdk_tgs_native provides source-closed CPU checks, independent compiler preflight, export and actual native checker. Export requires the current actual complete variable16/1 proof and shared physical0 lock before TT compiler use or contract publication. It reuses original full-model graphs plus the3 variable phase/settings/advancement graphs and exports exactly2 SDK-specific graphs: resolved-offset broadphase and full-state payload damping/caps. Export/reference/world/variable graph/source SHAs are sealed. Its prepared native checker runs64 actual generalized-state payload boundaries and all8 complete original54DoF/57qpos systems: actual native inertia/free/COM adjustment, all2402 broadphase pair and185group flags compared independently in double geometry, every new-offset contact manager checked against all7757 original slots, native body settings/preparation/contact/joint coupling/16position+1velocity advancement, final clock/pose/motion/drive preservation, source C++ same-input comparisons, separate rigid momentum and whole-frame balance. Actual device outputs feed subsequent native stages; host calculations are comparisons, not physical fallback. Raw native outputs and input/actual/expected or last-call failure context are preserved. It HAS NOT BEEN EXPORTED OR RUN ON HARDWARE.

Adding full-generalized-state cap-edge cases exposed a real precision problem not covered by the prior64 standalone COM-helper cases: mapping a large negative angular delta and adding it to a large old generalized speed leaves a small residue after a zero cap. Original64 full-state checks failed30 cases at unchanged2e-6; edge-diagnostics preserves raw arrays/report. Direct final COM-to-free-joint reconstruction removes that cancellation, and exact unchanged world angular velocity now keeps the original generalized angular velocity rather than round-tripping its basis. Exact whole-stage no-op and every robot velocity remain unchanged. A preliminary direct comparison still exposed3 tiny-delta discrepancies from representability: ideal double-precision delta is not the observable difference of two rounded FP32 states. The final check keeps independent C++ helper/6x6-solve comparisons of FINAL VELOCITY and before/after COM values at original2e-6, additionally requires generalized delta to equal the EXACT actual FP32 state difference, and checks its impulse against independent full mass multiplication at2e-6. It does not relax tolerances or substitute helper outputs into simulation. Original ideal-delta failures retained in edge-diagnostics-direct; corrected complete state/momentum checks pass64/64 in edge-diagnostics-state. Canonical preflight reproduces the complete64 cases and seals raw state/delta/impulse/Jacobian/mass arrays. These branch tests supply zero gravity in the payload stage because full native free forces already include gravity; prior standalone helper64 still separately covers nonzero enabled/disabled gravity.

Previous CPU8/64 helper proof, compiler preflight, StableHLO/fixtures and preceding source versions preserved under tgs-sdk-profile/history/before-generalized-cap-reconstruction with reason.txt. Changed candidate math justified rerunning full8 CPU proof; no physical evaluation restart occurred. Updated full8 PASS with all sampled original masses/gains/materials preserved, original preparation/manager/joint/pose/momentum tolerances unchanged. Maximum same-input manager velocity error 1.29365791466e-05, maximum frame momentum residual 3.35847924163e-06. Original9 fixture hashes/source/header closure sealed. New CPU compiler preflight2/2 passes exact pruned-ABI outputs/no unsupported gather plus64 full-state cases; raw payload-preflight.npz sealed. CPU-only evidence cannot construct SdkTgsWorld: it now also checks exact verified export/adapter/reused graphs, all native64 boundary outputs and complete8 body/broadphase/phase/raw frame evidence.

New decplm_sdk_tgs_followthrough3527200 is ACTUALLY LIVE, statewaiting, steps=[], predecessor3480341 live and physical0 lock busy. Its /proc FDs contain NO /dev/tenstorrent descriptor. It requires the exact predecessor report PID, successful ordered export/run child exits and actual native16/1 source-closed outputs after the predecessor exits; missing/failed/merely stopped predecessor is terminal failure, not success. Candidate/world/preflight/old supervisor hashes are sealed while queued. No restart, takeover, retry or additional device. It will export/run the SDK native checker only after older variable supervisor success and free physical lock. Existing supervisor3480341/source and original physical worker/controller/auditor remain untouched. Do not edit sealed candidate/native/world sources while this supervisor waits; develop later continuous recorder/validator in separate files.

Meaningful regression suite78PASS: new SDK CPU evidence completeness (duplicates/missing scenes/iterations/helper cases), changed source/fixture/header, CPU-vs-native gate, busy lock preventing TT backend/contract publication, failed/missing predecessor success rejection, SDK queue web reservation and evidence download allowlist, plus previous SDK/variable/live-prefix/web/contracts/island/trajectory checks. Existing Starlette/httpx deprecation warning only. The first preflight invocation used native .venv and failed because JAX is intentionally in .venv-mjx; reran correctly there, no NPU opened. Native checker avoids JAX entirely; export uses existing forge compiler environment. Canonical preflight checks also pass from .venv without importing JAX/TT.

Owned API8010 redeployed PID3527603 after exact old3510431 command/port/cwd validation; original API8000 PID2382163 preserved. Status exposes SDK preflight/native/followthrough separately; queue participates in launch exclusion. UI shows CPU2/2 compiler programs and64/64 full-state cap cases, actual second waiting supervisor and its predecessor, downloads preflight/followthrough/native only through fixed allowlist; active task preset remains4/0. Actual browser QA PASS/no JS errors, duplicate physical launch409, source/current proof downloads and both pending supervisors verified. Evidence outputs/tt_isaac/qa/tgs-sdk-native-queue.json/.png; actual native scene image tgs-sdk-queue-current-native-scene.png inspected, original two Go2+D1/payload visible at frame101/2.02sim seconds. No new native/pass label inferred from CPU.

Physical baseline latest104/750, staterunning, pinch/lift/move False/False/False. Actual3415637 owns ONLY/dev/tenstorrent/0, controller3415603 and prefix observer3425510 live; last browser prefix PASS through103. All existing and queued work is physical0 only; no other31 devices authorized. No complete Isaac Sim/Kit, strict all-joint-speed, recursive articulation/gyro, full-contact-witness/island scheduling, original continuous SDK profile, sustained adaptive pinch->lift->move, or full randomized/batched training/evaluation credit.

NEXT: preserve3415637/3415603/3425510, waiting variable3480341 and SDK3527200 handles/source contracts. Observe actual child/log/results after original750 finishes; do not restart physical work on timeout. Implement NEW own-state SDK16/1 full-scene recording and independent replay in separate files, including rigid impulse in force/momentum accounting, before exposing SDK-settings adaptive policy preset. Native SDK and variable workers are still unexecuted, not failed/stopped. Actual profile/task fidelity and goal completion remain unproven. Independent progress remains; no blocked/completion audit is satisfied.


2026-10-17T04:17:27.274411+00:00 — USER ARCHITECTURE CORRECTION: original Isaac integration takes priority
User identified that the work has become MuJoCo/MJX plus NPU acceleration and then raised the separate rendering limitation. Acknowledged that description is accurate: existing native physics is an independent converted-scene runtime, not original Isaac Sim execution. Do not continue expanding a second standalone MuJoCo-derived continuous recorder as the main path. This turn has only read existing sources/processes; no continuous recorder was created. Existing worker3415637/controller3415603/observer3425510 and queued variable3480341/SDK3527200 were revalidated actually live at104/750; preserve their evidence/handles and do not credit them as Isaac runtime success. No goal completion/pause/block update.
Next work must inspect and integrate the original task entry point and Isaac runtime backend boundaries, keeping original USD/Isaac Lab managers/control/observations. Original finetuning Gym entry is drail_extensions.core.isaaclab.envs:ManagerBasedMARLEnv. Pinned IsaacLab-v2.1.1 SimulationContext directly imports omni.physx and isaacsim.core.api.simulation_context; it cannot simply select a new library engine without a real compatibility bridge. Cloned newer IsaacSim source/libraries exposes backend-neutral isaacsim.physics.registration + manager, existing ovphysx/ovnewton engines and string-keyed Warp-only tensor data plane. Those library APIs are an integration opportunity, NOT proof of compatibility with original older Kit/IsaacLab workflow. IsaacSim/AGENTS.md and skills/SKILLS.md were read; ownership/rules must be followed before editing that repository. No relevant skill applied yet. No built Kit executable was established by the limited filesystem search; source checkout alone is not installed Isaac Sim.
Rendering is an independent requirement: native Tenstorrent calculations do not provide Isaac's RTX renderer. Current web images are separate CPU rendering, not NPU rendering. Actual RTX viewport/camera/SDG require the renderer/device path; headless GUI alone is not equivalent to no rendering. Preserve this distinction in future architecture and web claims. Official sources checked: https://docs.isaacsim.omniverse.nvidia.com/latest/reference_material/rendering_modes.html and https://docs.isaacsim.omniverse.nvidia.com/latest/physics/index.html .


2026-10-17T04:19:08.378240+00:00 — LATEST USER DIRECTION: MuJoCo NPU acceleration plus Isaac-task compatibility
User proposed explicitly prioritizing a faster MuJoCo-derived NPU simulator with Isaac-code compatibility rather than replacing all of Isaac Sim. This supersedes the prior emphasis on building a complete original Isaac runtime backend first. Preserve the full original Decentralized-Pinch-Lift-Move scene/control/observations/contacts/training/evaluation and eventual task-success evidence; do not narrow to another benchmark. Prioritize measured CPU-vs-NPU performance under matched physics, batch sizes and steady-state/compile/transfer accounting, then Isaac Lab task API/data/model adapters. Existing prototype speedup is NOT proven; current physical baseline remains running on0 only. No full Isaac-to-NPU source compiler exists in this project; model conversion and JAX/StableHLO-to-TTNN compilation are separate from task API compatibility. Isaac rendering/RTX sensor fidelity remains separate. Do not build a new standalone physics manager as an end in itself.
Useful finding this turn: real existing compiled standalone Isaac registration and manager nanobind libraries import successfully using PYTHONPATH=IsaacSim/_cmake_build/isaacsim-libraries-release/python and IsaacSim/.pixi/envs/runtime/bin/python; actual manager registered engines list[] before activation. This is an API availability finding, not NPU/backend/task proof. No Isaac source edits or new engine registration were made. Existing libraries build artifacts9GB Pixi/232MB CMake are present and must not be needlessly rebuilt. IsaacLab-v2.1.1 sparse checkout expanded with envs/scene/contact_sensor/rigid_object/actuators using git sparse-checkout add; existing tracked source bytes unchanged. physics-simulation skill was read/applied for actual API route guidance, user informed; it does not require approval for this work.
Official MuJoCo MJX documentation checked: https://mujoco.readthedocs.io/en/stable/mjx.html : standard MuJoCo optimized CPU latency; MJX-JAX targets accelerators/large parallel batches and can be slower for single-scene use. No claim that NPU deployment automatically improves speed. Next independent work should inspect existing actual runtime dispatch/trace and implement a matched original-scene performance harness, preserving active physical worker/queues and shared0 lock; no other31 devices or observation-timeout restarts.


2026-10-17T04:31:43.433544+00:00 — PRIORITY CHANGE EXECUTED: matched full-scene MuJoCo CPU/NPU timings and actual hotspot profile
Previous turn's actual compiled Isaac library import finding was PROGRESS and original physical handles were verified live. User then explicitly prioritized MuJoCo-based NPU acceleration FIRST and deferred making an Isaac compatibility compiler until later, and pointed to the newly cloned mujoco/ repository. This turn is PROGRESS: preserves/ends older work for that explicit priority change, implements and actually runs matched complete-scene CPU/NPU measurements plus a submission-grouping candidate, independently checks all outputs, and measures actual component costs. Goal remains ACTIVE; no CPU speedup or full original-task success claim.

Latest authoritative direction: build a faster MuJoCo-based NPU simulator first. Isaac source/API compatibility compiler is future work, not available now. Keep the full Decentralized-Pinch-Lift-Move two-Go2+D1/payload task as acceptance target; do not substitute the older simple prismatic demo. Cloned mujoco/ at8d3416eb2245eceb390e436e87492fb7aaf98101 (CMake3.16.1) was read, including accelerated/SKILL.md, testspeed/test_util, solver and collision driver. Existing installed CPU/MJX/NPU graph basis is3.3.2 with JAX0.7.1. No silent version upgrade or mixing the new Python source with the old binary occurred. Upstream benchmark changes default iteration count; this harness deliberately retains the actual model's50 iterations,1e-8 tolerance,.005s timestep/implicitfast integrator/elliptic objective. MuJoCo checkout remains CLEAN, used as reference. No Isaac source changes/engine registration or new standalone simulator were added.

Physical work was deliberately reprioritized, NOT treated as failed/stopped after a timeout. First stopped SDK waiting-only supervisor3527200, then variable waiting-only3480341 after exact report PID/statewaiting/steps[] and /proc module/no NPU FD checks. Both exited before any child/export/native stage. Before reports retained as followthrough-before-priority-change.json; cancelled reports include explicit user-priority reasons. Then wrote original policy-tgs-c68af4b4841248a9/priority-change.json and used the existing cancel.requested boundary protocol. Worker3415637 finished its in-flight control and gracefully ended at111/750 controls/444 physics steps; controller3415603 audited the actual partial trajectory PASS, task_success False, pinch/lift/move False. Observer3425510 also ended. Original requested750 preserved; this is NOT a completed750 episode. No physical program was restarted or silently resumed. Original8000 PID2382163 untouched.

New mujoco_performance.py creates an immutable experiment contract and times the full original adapted54DoF/57qpos/54body/118geom/36actuator model with the same held controls/initial float32 values/model parameters. CPU FP64 vsNPU FP32 and existing parallel-backtracking/smooth-start Newton algorithm differences are explicit. Model geometry is the existing source cylinder-to64face convex adapter, unchanged physical masses/joints/pads/payload; comparison uses the SAME adapted model on CPU. Both keep all185 broadphase groups and hard-error on an active missing graph; compact currently covers19 groups/3218slots/9690rows. No collision or joint was removed. Batch1,4 warmup+16 timed steps,3 fresh trials. Startup/reset/warmup/policy/observations/render/readback/comparison/I/O excluded, final NPU synchronization included. Native final state/clock checked after each timed trial at unchanged1e-4 position/1e-3 velocity (time1e-7). Source/model/runtime inputs and raw outputs SHA-sealed; stale evidence rejected before physical constructor.

Actual fullscene-mujoco-01 CPU median16steps0.0008691070252098143s,54.3191890756microseconds/step. Program-trace native worker3538590 completed3/3, median16steps6.37176206498s = 0.398235129062s/step,2.511steps/s. CPU-time/NPU-time0.000136399792765; NO SPEEDUP (about7331.4times CPU wall latency). Every trial passed full-state comparison, maximum qpos9.685754776e-8/qvel2.705292897e-6. This is a short held-control initial-scene test (activegroupg0), not learned control/pinch/lift/move or NPU batches.

New mujoco_phase_world.MujocoPhaseWorld reuses the validated existing MJX-derived mathematical graphs/solver and keeps chip0/device-only guard/allocator tracking. Candidate groups five position-dependent and three velocity-dependent stages into two blocking phase replays; all existing graph inputs/outputs remain persistent and are warmed before capture. Missing active narrowphases remain errors; no PhysX rows or CPU fallback. Actual phase worker3541445 completed3/3, median16steps6.351249967s = 0.396953122938s/step. Raw output NPZ SHA is IDENTICAL across both native methods/all6 trials (a41e7f3fd2f0fb89b7148180268842b16f6f57540091f616ca378dfeb793c32b), yet~0.3% timing difference is insufficient to claim improvement. Grouping host submission boundaries does not address the main cost. Do not claim acceleration from this candidate.

New mujoco_step_profile actual worker3544420 separately measured4 original physics steps after warmup, with explicit synchronization around each actual Program and CPU-physics calls forbidden during native step. It completed and its full state agrees with independent C CPU. Actual instrumented loop1.60802382696s; measured program sum1.55522965483s. Newton contact solve208.7023ms/step (51.915% instrumented loop,2 iterations per step); broadphase51.5464ms (12.822%), constraints32.0336ms (7.968%), implicit23.2160ms, kinematics21.4735ms. These are REAL program wall timings with additional sync, NOT GPU/NPU utilization/FLOPs/pure kernel cycle times; benchmark's uninstrumented timings remain primary. JIT logs show4334/4334 cachehits for profiler execution, not a first-compilation timing. Profile proves where work is spent, not why all time is spent there or a speedup.

FastAPI status now states development_priority=mujoco-npu-acceleration and isaac_compatibility_compiler_deferred=True. New read-only performance status validates current contract/CPU/raw native SHA evidence separately from process liveness and speedup. Explicit actual module/--id/--method /proc handles reserve web launch ownership; a correct but slower NPU result cannot count as acceleration. Download route allowlists contract/CPU/native/profile JSON/logs and rejects unknown/raw files. UI displays real full-scene CPU/NPU units/timings, numerical-vs-speed distinction, profile costs and original cancelled partial111 run; no compiler/native/Isaac/task claim is inferred. Native/profile processes are ALL FINISHED now; shared physical0 lock confirmed FREE. Only chip0 was used, other31 unauthorized. Current owned API8010 PID3544436 live; original8000 PID2382163 live. Do not restart old worker/queues.

Meaningful focused tests45PASS (new stale source/CPU/native/contract evidence, numerical-success-without-speedup distinction, changed-source block before hardware, actual benchmark owner web exclusion, artifact allowlist, plus prior web/contracts). Final reader-only change additionally reran8 focused tests PASS; existing Starlette/httpx warning only. Actual browser QA PASS/no JS errors, CPU54.32us and both398.235/396.953ms rows rendered, no-acceleration labels both present, original model dimensions/solver settings/downloads and cancelled111/audit checked, live profiler reserved start. Evidence outputs/tt_isaac/qa/mujoco-original-scene-performance.json/.png. Final browser rerun records completed profiler. No unrelated completed native proofs rerun.

NEXT PRIORITY: implement and actually measure an adaptive constraint-storage path to address the measured Newton cost while preserving every original body/geometry/joint/collision. Initial scene has only activeg0 yet existing solver carries3218slots/9690rows. A small compiled g0 constraint/Newton/expansion variant may be selected ONLY when actual full native broadphase says all other groups inactive; otherwise keep existing full variant on NPU, never drop a contact/CPU-rollback. Build/validate variant in isolated directories WITHOUT overwriting sealed compact/ graphs/contracts or prior physics evidence. Keep all joint-limit rows and unchanged friction/solver objective. Source math helpers in decplm_compact.py (subset_state/prepare), CompactSystem and jax_newton.py provide the basis; current methods/outputs are the immutable performance baseline. Then matched initial AND contact-rich/batched full-original-scene performance/accuracy and eventual original task/training evaluation. MuJoCo NPU batches are still unimplemented, not proven by earlier batch4 smooth-dynamics proof. Goal completion remains unproven; no blocked/completion audit passes.


2026-10-17T04:45:25.774190+00:00 — Adaptive MuJoCo contact storage: actual 1.82x NPU improvement, CPU still faster
This goal turn is PROGRESS. Latest direction remains MuJoCo NPU acceleration first, Isaac compatibility compiler deferred. Cloned MuJoCo source remains reference only; runtime/model basis stays pinned3.3.2. Full original54DoF/118geom/36actuator two-robot scene retained. Goal remains ACTIVE: batch1 NPU is still much slower than CPU, no new task-success/training or full MuJoCo feature claim.

Implemented isolated mujoco_contact_variant.py and mujoco-adaptive/g0-v1 evidence/graphs without overwriting existing compact graphs, prior world sources or performance baseline. Variant retains all15 plane-box pairs in g0 (60slots), all36 joint-limit rows, unchanged friction/objective/solver settings,216 constraint rows versus full9690. CPU checks compare selected full-model J/D/targets and require omitted J/targets exactly zero; three Newton fixtures and complete force expansion match. Actual physical0 native proof passes all3 fixtures: max qacc errors1.6708e-5/7.0168e-6/9.7223e-6. Current source/contract/reference/export/graphs/raw native arrays are SHA-sealed. CPU-only/stale/incomplete evidence cannot construct the new native world.

Two preparatory failures were diagnosed and preserved before hardware: missing hashlib import from isolated copied helper (history/before-import-fix), then incorrect export guard expecting4slots/48rows. Real g0 includes robot box shapes, not merely the payload: actual CPU reference already had60slots/216rows. The erroneous guard rejected export before physical execution. Full preceding source/CPU fixtures/rejected export preserved under history/before-g0-capacity-correction; corrected assertions/comments and reran full reference/export/native proof. No contact removed, tolerance relaxed or physical worker restarted to hide either failure.

MujocoAdaptiveWorld retains actual full185-group native broadphase and device-only physics guard. It selects small storage only if every active group belongs to g0; otherwise existing full compiled constraints/Newton/force expansion execute on NPU. Previously unsupported active groups remain hard errors, not silently dropped collisions. Both storage programs are warmed and allocated before capture and both trace sets released on close. Diagnostic force_full permits an independent state-preservation check. Selection reads native broadphase flags; CPU positions/distances/forces/solver tensors never drive native physics. This is an optimization of supported contacts, not complete support for every MuJoCo collision type.

New mujoco_adaptive_bench sealed experiment fullscene-adaptive-01 matches original fullscene-mujoco-01 batch1/4warmup+16timed/3freshtrials and full held-control model/initialization. Final device sync included; setup/reset/warmup/readback/comparison/policy/render/I/O excluded. Actual worker3558866 completed normally,95.598s startup excluded. Three native loops3.484531943/3.530356969/3.499227625s: median218.701726564ms/physics step, versus prior398.235129062ms = 1.820905282x faster than the previous NPU implementation. CPU median54.510812333microseconds/step. CPU-time/NPU-time0.000249247288486: NO CPU acceleration, native latency remains about4012x CPU for this batch1 test. All three native final NPZ hashes equal the old baseline a41e7f3fd2f0fb89b7148180268842b16f6f57540091f616ca378dfeb793c32b; full-state comparisons pass unchanged1e-4 qpos/1e-3 qvel/1e-7 time tolerances.

Beyond timing, actual native own-state32-step trajectory passes independent CPU shadow at every step. It naturally selects g0 for23steps and full for9steps, starting frame24 when native g5 foot-ground contacts activate. Max qpos5.4378421388e-7, qvel5.7558017227e-5. Separate8-step forced alternating g0/full check passes4/4 with max qpos2.1261215177e-8, qvel1.0820217525e-6. Actual100 total native physics steps including timing/warmup/checks, selection totals87small/13full. Raw prefix outputs written before each assertion and SHA-sealed with reports. This proves actual transition/state preservation, not just independent Newton fixtures. It does not establish learned pinch/lift/move success or contact-rich/batched throughput.

FastAPI status distinguishes CPU reference/native numerical proof/actual completed transition and timing evidence/CPU speedup. New read-only variant JSON downloads and adaptive timing/transition artifacts are allowlisted. Measurement cannot become verified without actual natural32+forced8 outputs and both transition flags; raw/internal paths rejected. Actual process modules/ids reserve chip0 while live, with no NPU imports in readers. UI displays60/216 versus3218/9690, all36 limits, actual1.82x prior-NPU improvement and explicit no CPU speedup. Existing baseline still source_current=True, as is new experiment. Focused adaptive/performance/web/contracts suite59PASS, existing Starlette/httpx deprecation warning only. Browser QA PASS/no JS errors, actual numeric labels and completed-worker status checked; outputs/tt_isaac/qa/mujoco-adaptive-contact-storage.json/.png. Documentation updated; stale old TGS running wording corrected to historical cancelled111/750.

Owned API8010 current PID3559478 verified live via exact uvicorn module/port; original API8000 PID2382163 remains untouched. Worker3558866 no longer exists and shared device-0.lock is FREE. Only authorized physical0 used. Old cancelled physical/queue handles were not resumed. Current API confirms adaptive measurement_verified=True, CPU speedup_verified=False, source_current=True. No completion or blocked condition satisfied.

NEXT: profile the new adaptive world before attributing remaining costs; the old208.7ms Newton profile measured the former full-storage implementation and cannot be reused as a new profile. Then reduce actual kernel/dispatch costs and add matched full-scene NPU batching/contact-rich storage variants as supported by measurements. Broadphase tracing previously exposed false flags; preserve185-group/full-pair checks and allocator tracking. A g0+g5 variant could extend optimization to foot contacts with the existing full-NPU fallback. CPU-relative speedup, complete task execution and training remain open.


2026-10-17T04:58:45.323177+00:00 — Adaptive full-scene profiling and packed broadphase validated end to end
Previous goal turn was PROGRESS: actual adaptive storage implementation/100 native steps and1.82x prior-NPU timing improvement, with CPU speedup still absent. This turn is PROGRESS: actual new adaptive hotspot evidence, isolated complete-pair CPU/native candidate, integrated full-scene timing and continuous every-pair validation, web/evidence/tests. Latest MuJoCo-first direction and deferred Isaac compiler remain authoritative; whole goal remains ACTIVE and incomplete.

New mujoco_adaptive_profile.py reuses original TimedProgram without changing any sealed world/benchmark/profiler source. It measures32 own-state full-model steps after4warmups, synchronizing each actual native Program and comparing every step independently against CPU. Both storage paths run naturally:19g0/13full after warmup; actual g5 foot-ground transition verified. Worker3566492 completed normally. Small-path instrumented mean218.489393ms: Newton59.195060ms, broadphase47.773584ms, implicit23.281246ms, kinematics21.542558ms, fwd_acceleration18.206666ms. Full-contact mean480.246737ms: Newton288.286090ms, broadphase47.603037ms, constraints32.094205ms. These are different contact/iteration states and extra-sync diagnostics, not utilization, pure kernel cycle costs, or the primary CPU/NPU speed ratio. Maximum qpos5.54743386116e-7/qvel5.75580172271e-5; unchanged tolerances/time checks pass. Complete per-program/per-storage counters, raw32-state prefix and source/contract SHA closure saved under fullscene-adaptive-01/profile.json and profile-final.npz.

Initial profiler launch incorrectly resolved the venv interpreter symlink to system Python and exited on missing numpy before report/device creation. Actual missing PID3566285 and absent report were verified before correcting the absolute venv path; log/reason preserved in fullscene-adaptive-01/history/profile-interpreter-launch. No physical restart or observation-timeout retry.

New mujoco_broadphase_dense.py packs per-geom center/extent/position/plane-normal features and selects pairs via constant one-hot products, retaining ALL2402 candidate pairs/185 groups, identical AABB/plane equations and original margin. Important: pinned jax_linalg dot lowering still emits exact FP32 product/pairwise reductions, NOT lower-precision tensor matmul; no unsupported precision claim. Codegen export graph SHA8bce8f1e9cb7be35064c9be6a2c24dc282dbcd63091fd951aa9b0fa93e596bbe. Isolated mujoco-broadphase/dense-v1 reference includes68 poses: existing original fixtures,32 original CPU scene steps,32 seeded full-model configurations and saved actual geometry. Every CPU pair/group flag equals independent double-precision oracle AND old JAX function. Physical native worker3575568 subsequently passes every bit of all68 poses and seals raw actual outputs; no CPU tensors feed native dispatch. Median isolated call after first11.115153ms, not integrated speedup evidence.

Two pre-device exports failed with unknown TT platform: importing tt_jax alone did not resolve JAX lazy backend discovery. The working earlier adapter explicitly queries jax.devices(cpu) before installing TT lowerings; new exporter now matches that under shared lock. Both complete preceding CPU proofs/sources/export errors retained under history/before-tt-platform-registration-order and before-lazy-backend-initialization. Each source-bound CPU proof regenerated after fixes, equations/tolerances unchanged. Also strengthened complete CPU case identity/pass gates. Actual successful export3572099 and its black formatter3572502 were confirmed live while formatting the large constant tables; allowed to finish normally, never restarted for an observation delay. Export/native FDs confirmed physical0 only despite existing topology warning messages.

New MujocoDenseWorld requires exact complete current CPU/export/actual native/raw case proof BEFORE base physical construction, then replaces broadphase BEFORE fixed buffers/traces are prepared. Retains eager ownership policy, allocation tracking, all pair gates and full-NPU solver fallback; trace capture stays off for broadphase. Old graph/world/evidence remain unchanged. New isolated mujoco_dense_bench experiment fullscene-adaptive-dense-01 preserves full54DoF/118geom/36actuator model, original physics, initial held controls,4warmup/16timed/3fresh trials. In addition to natural32/forced8 state checks, every pair/group flag USED BY NATIVE DISPATCH is compared against the independent oracle evaluated on ACTUAL NATIVE GEOMETRY outside physics/timing. Raw per-step geometry/flags/state prefixes saved before assertions, with exact passed flags required for web measurement verification.

Actual integrated worker3575909 completed normally, startup99.982838666s excluded. Timed loops3.37987107999/3.36091256299/3.37787851901s, median211.117407438ms/step =4.736700835steps/s. Previous adaptive218.701726564ms / new =1.035924651 (about3.6% improvement in these3-trial measurements); original398.235129062ms / new =1.886320668. Do not extrapolate the isolated11ms component timing into a37ms full-step saving: measured full improvement is only7.584319126ms. Need interleaved matched A/B plus integrated new-world profiling before stronger attribution. CPU median54.2901907465microseconds, CPU-time/NPU-time0.000257156391817: NO CPU speedup (about3889x latency). All three timed NPZ SHAs remain IDENTICAL to previous native baselines a41e7f3fd2f0fb89b7148180268842b16f6f57540091f616ca378dfeb793c32b, qpos9.685754776e-8/qvel2.705292897e-6 errors. Both comparison baseline report SHAs now checked by reader.

Integrated natural32:23small/9full, actual native g5 at frame24, max qpos5.4378421388e-7/qvel5.75580172271e-5. Forced8:4/4 alternating, qpos2.12612151773e-8/qvel1.08202175248e-6. Every one of2402 pair bits and185 group bits matches in all40 validation steps. Actual100 native physics steps incl warmup/timing/checks, totals87small/13full. No collision filtering, model, precision, margin, tolerance, controller or physical fallback change. This is short held-control full-scene evidence, not learned task success, complete MuJoCo features or NPU batch throughput.

FastAPI now seals diagnostic source/raw/contract proof, displays per-storage hotspots only when current, identifies exact adaptive/dense benchmark/profile modules and reserves launches while actually live. Separate dense build/reference/export/native read-only JSON route, complete current proof and raw-output gates, and explicit isolated-versus-whole timing scope. UI shows68pose/2402pair/185group proof, new whole-scene timing and both prior-NPU ratios, explicit CPU speedup absent. New tests reject incomplete/duplicate/failed/stale CPU cases, CPU-only physical construction, stale native graph/raw bytes, missing continuous every-pair audit, wrong profile source/trajectory/raw and allowlist violations. Focused suite76PASS; final reader baseline-hash change reran18 performance tests PASS. Existing Starlette/httpx deprecation warning only.

Real browser QA PASS/no JavaScript errors in live and final states. Initial browser launch failed due missing libcups search path; used existing /tmp/decplm-browser-libs/root/usr/lib/x86_64-linux-gnu without browser/app modifications. Actual live process/start exclusion, per-storage hotspots, dense native proof, whole-step ratio and no CPU acceleration labels checked. Evidence qa/mujoco-adaptive-profile-dense-live.json/.png and final qa/mujoco-adaptive-profile-dense.json/.png. API8010 final PID3576548, original8000 PID2382163 preserved. Actual profile/export/native/integrated handles3566492/3572099/3575568/3575909 all missing after checked terminal reports; shared device0 lock FREE. All original and new measured experiments source_current=True and measurement_verified=True. No older cancelled evaluation/queues resumed, other31 devices remain unauthorized.

NEXT: quantify remaining integrated broadphase fixed-slot/copy/layout/dispatch overhead with new-world profiling and interleaved A/B rather than relying on isolated times. Extend small contact storage to common g0+g5 for genuine foot-contact acceleration while retaining full native fallback and all joints/pairs; full-contact Newton dominates288ms in measured profile. Then matched batched full-original-scene physics, original policy/task/training and eventual Isaac compatibility. CPU-relative speedup and complete goal remain unproven. No completion or blocked audit satisfied.


2026-10-17T05:13:28.779405+00:00 — Loaded-foot storage tier: verified interleaved same-world NPU speedup
Previous goal turn was PROGRESS: actual adaptive profile,68-pose exact broadphase proof and integrated211.117ms initial16-step timing, with CPU still far faster. This turn is PROGRESS: actual g0+g5 CPU/native constraint/Newton/force proof, three-tier full-scene world, six interleaved matched contact-rich trials,64 continuous all-pair/state checks and FastAPI/browser evidence. Goal remains ACTIVE. Latest MuJoCo-first priority and deferred Isaac compiler retained; no task/policy/training/batched-NPU completion claim.

New isolated mujoco_ground_variant.py targets mujoco-adaptive/g0-g5-v1, leaving all old adapters/graphs/contracts/proofs unchanged. Keeps all15 plane-box pairs/60slots plus all10 plane-sphere candidates/10slots (eight actual robot feet plus other original sphere candidates), all36 joint-limit rows:70slots/246rows versus full3218slots/9690rows. All54DoF/118geometries/36actuators/all2402broadphase pairs/185groups and original model/friction/objective/margin/integrator/tolerance remain. CPU full/selected constraint rows agree, omitted full J/targets exactly zero. Six Newton fixtures include initial8-step nominal/perturbed/wrench and three32-step real-contact states with eight loaded feet. CPU qacc max error2.68936157227e-4, unchanged1e-4rel/1e-2abs solver fixture bounds. Separate g0 and actual32-step g5 constraint fixtures compare full vs compact at original1e-6rel/1e-5abs; all original force rows checked by a nonzero sentinel.

The old complete_contact_metadata helper explicitly handles only initial payload contacts. New proof-only place_c_contacts maps C contacts to original fixed geom-pair/manifold slots, checks exact pair capacity and resolved friction/solref/solreffriction/solimp/margin identity, fills other slots with inactive defaults. It does not run during native simulation or supply CPU physics values to native dispatch. First CPU run failed because C frames are flat9 while MJX uses3x3; preserved all partial fixtures/source/log in history/before-c-frame-shape and corrected explicit reshape. Next complete six-case CPU proof passed but export correctly rejected absent contact constraint cases: old reference-3 selector has separated g0 data and nonexistent g5 data. Preserved complete proof/source/rejected-export log under history/before-actual-foot-constraint-fixture. Added contacting g0 fixture0 and actual32-step C-foot constraint arrays with omitted-row checks, regenerated complete CPU proof without relaxing tolerances or restarting a physical worker. Both failures occurred before NPU execution; actual missing handles/terminal state verified first.

Successful export3578508 completed three graphs: constraints61c306ff07d357893a12b36f140ad21988f3939d66d4d4250547bd7d18a89dff, newtona1b874d76a341148542c192a4999a687b437bab2ea1a20c1154772a334f066b5, expandd18aba586a0f337e45943db43838ae504484365d404047f4ee64c0415b9ea298. Actual chip0 native checker3579595 subsequently passed both constraint fixtures, sentinel/full force expansion and all six Newton cases. Native C qacc errors1.670797083e-5/7.016814398e-6/9.722324674e-6/2.712425250e-4/2.712425250e-4/2.721961993e-4; iterations2/4/3/2/4/3. Full raw native arrays and graph/export/reference/source SHAs sealed. Source-current native evidence and runtime contract equality required BEFORE physical world constructor; CPU-only/stale/missing/duplicate foot evidence rejected.

New MujocoGroundWorld extends the validated dense broadphase/adaptive world. Select216 rows for onlyg0,246 for groups contained ing0/g5, existing full NPU path otherwise; missing active compiled groups remain hard errors. All three program sets prepared before any trace capture with allocation tracking retained, broadphase remains eager. Diagnostic force_ground cannot drop any uncovered group; force_full preserves real full fallback. ground_enabled=False reproduces the previous g0/full storage selection while keeping the SAME prepared world/programs/buffers. No CPU contact/solver/integration fallback. New runtime metadata records all tier graphs and counts; inactive traces released by inherited close.

New mujoco_ground_bench seals fullscene-ground-interleaved-01: same physical world, held initial controls, identical model/reset,4warmup+32timed steps per fresh trial, ABBAAB order baseline/optimized/optimized/baseline/baseline/optimized. This is a LONGER contact-rich interval than previous16-step initial211ms timing; do not compare those as if identical. CPU independent FP64 from initialFP32: median32steps0.00227677001385s =71.1490629328microseconds/step. Startup103.658448372s excluded; setup/reset/warmup/policy/render/readback/validation/I/O excluded, final NPU sync included.

Actual worker3580558 finished all six trials plus validation, no restart. Baseline loops9.20840702701/10.1607429230/10.1113327620s, median315.979148812ms/step. Optimized7.10749517998/7.10816932598/7.09978729696s, median222.109224374ms/step. Same-world median ratio1.42262956301 (about29.7percent less time); baseline spread is material and reported, no guaranteed performance claim. Every trial has19g0 steps plus13actual native g5 foot-contact steps; baseline uses full for13, optimized246rows for13. All six final native raw NPZ SHA IDENTICAL59c05d6fdd5d7010f07ed9082dfc14507de883b51aa61ab42297df5665fb2867. All six use74Newton iterations, final qpos error5.13981686545e-7/qvel1.32009536085e-5. CPU-time/NPU-time0.000320333669766: still NO CPU acceleration (about3122x CPU latency). This proof attributes a real same-world contact-storage improvement without claiming NPU superiority or full task success.

Independent natural32-step own-state trajectory:23small/9ground. Forced32-step three-way sequence:8small/14ground/10full, INCLUDING actual loaded g5 contacts on full storage. Each actual native pre-integration geometry and every2402pair/185group flag saved and independently compared outside physics/timing. All64 steps agree exactly on flags; max qpos5.4378421388e-7/qvel5.75580172271e-5 at unchanged1e-4/1e-3/time1e-7 bounds. Raw prefixes written before any assertion. Actual280native physics steps incl all6timed/warmup and64validation; runtime tier totals169small/62ground/49full. All real storage paths and persistent state transitions exercised.

FastAPI adds source-closed ground reference/native status, exact module/PID owners for export/checker/interleaved benchmark, duplicate-launch reservation and known JSON/log download routes. Reader requires all six correctly ordered trials/baseline raw hashes, actual loaded foot counts, both32-step raw trajectories, exact every-pair flags and loaded-foot full fallback before measurement_verified. UI displays70/246/36 proof,6-run progress and same-run baseline315.979->222.109/1.42x, with CPU speedup explicitly absent; initial211ms row retained separately. Meaningful regression suite100PASS, existing Starlette/httpx warning only: uncovered/diagnostic selection, missing/duplicate/failed/stale foot evidence, CPU-only constructor rejection, raw allowlist, incomplete baseline/order/contact/flag/fallback checks, plus prior benchmark/web/contracts. Syntax checks pass. No speculative reruns of old physical proofs.

Actual browser QA PASS/no JavaScript errors in live initialization and final checked states, exact new labels/known-artifact downloads/raw rejection/start reservation checked. Existing libcups LD_LIBRARY_PATH used. Evidence qa/mujoco-ground-contact-live.json/.png and final qa/mujoco-ground-contact.json/.png. Owned API8010 current PID3579380; original8000 PID2382163 unchanged. All current experiments source_current=True, new ground measurement_verified=True, actual ground native_numeric_verified=True. Physical handles3578508/3579595/3580558 all missing after checked terminal reports; shared device0 lock FREE. Only authorized0 used, no old cancelled policy/queue resumed.

NEXT: original DecplmNpuEnv initialization STILL instantiates the older NpuWorld directly. New optimized world is proven on the full original scene but not yet wired to that task/policy/training environment. Add an isolated explicit MuJoCo task adapter reusing original observations/rewards/controllers and both policies, gated by this complete proof, without invalidating old source/evidence or claiming an Isaac compiler. Run actual native original-policy integration/trajectory/contact/task checks and expose accurate web controls. Also profile remaining kernel/copy/dispatch costs and implement matched full-model NPU batching; larger-contact tier may help actual pinch contacts. Original complete task/holding, randomized training, full supported feature coverage and CPU-relative acceleration remain open. No completion or blocked audit passed.


2026-10-17T05:36:21.185266+00:00 — Original policies connected; actual grasp exposes box-contact fidelity gap
Previous goal turn was PROGRESS: actual70-slot/246-row foot tier,280native physics steps and1.4226x interleaved same-world contact-rich NPU improvement, still slower than CPU. This turn is PROGRESS: original task/policy adapter, source-closed actual750-control attempt on physical0, immutable per-step/policy records, passing initial CPU prefixes, a real contact-rich failure localized by independent ablations, FastAPI launch/status/view and tests. Goal remains ACTIVE; no full task success, CPU acceleration, training/batching or Isaac compiler claim.

New MujocoTaskEnv reuses ORIGINAL DecplmNpuEnv.step/observations/rewards/_contacts/_sync_state methods by inheritance; method identity checked. Only initialization replaces the hardcoded older NpuWorld with RecordedGroundWorld(MujocoGroundWorld). Original two Go2+D1/payload54DoF/118geom/36actuator asset/reset/upper52/lower45/critic104 contracts and both published policies/controllers retained. Nominal deterministic evaluation only, batch1. Native policies/PD/motor/contact/Newton/integration stay on NPU; CPU setup/coordinate/sensor reduction/rendering remain explicit. RecordedGroundWorld saves actual before/after qpos/qvel/time/ctrl/qacc/qfrc_constraint/native geometry and all2402pair/185group flags after every physical step. Policy records preserve the exact upper/lower inputs/outputs and four physical record hashes per committed control. Records are observations, never CPU physical outputs fed to native stepping.

New isolated mujoco_task_rollout copies the established original evaluation behavior with explicit new env/checkpoint imports; old evaluation/physics sources remain unchanged. New checkpoint provenance includes backend/environment SHA and task-contract SHA, extra physical backend identity and resume-disabled flag; old checkpoint loader rejects it. Task wrapper rejects historical resumes/other policies/physical profiles rather than silently translating them. New mujoco_task_run prepares54source/input SHA closure including actual benchmark/native proofs, all new physical adapter/rollout/checkpoint/audit sources, original env/control/metrics/source model/weights and all3native policy/controller graphs. A separate supervisor executes the real native worker then read-only full CPU/geometry audit, including a committed partial trajectory if the worker fails. No automatic physical restart.

Actual run mujoco-policy-ground-01 requested ORIGINAL750controls/3000physics steps/15s, render every25. Supervisor3581534 and worker3581535 are ACTUALLY LIVE at this turn's close; last verified API running318/750, pinchTrue/liftFalse/moveFalse, source_current=True. Do not restart, cancel for an observation timeout, edit any of its54sealed physical sources, or count750 as completed. Only chip0 FD is open; shared device0 lock remains held by native worker. Older cancelled TGS evaluation/queues remain untouched. Original API8000 PID2382163 preserved.

New read-only mujoco_task_audit compares ALL recorded inputs/policies/controller/broadphase and each same-input CPU mj_step to native after-state after the episode stops, plus original independent geometry/task-predicate audit. Full physical bounds remain qpos1e-4/qvel1e-3; NN/control1e-4relative/absolute. Actual FP32 time accumulator equation checked exactly, with separate observed difference from double CPU addition; no arbitrary clock tolerance relaxation for long FP32 runs. qfrc_constraint differences are diagnostic, not certified contact-force equivalence. Full manifests/comparison arrays/SHA closure required for execution credit; recorded task predicates are separate from verified complete/retained success.

Separate immutable-prefix CPU auditor and observer add early evidence without changing live physical code/checkpoints. Prefix16controls/64steps PASS, then100controls/400steps PASS: max qpos7.645841835e-7/qvel1.567315340e-4, upper/lower4.768371582e-7, controllerEXACT0, allpair/group bits exact. The150control/600step prefix FAILS48physical steps, first actual physics462 (=control116) in full storage with groupsg5/g14. Maximum prefix qpos.00334570623119/qvel1.33290821448, constraint-force diagnostic50.81336. Policies still match within9.536743164e-7; controller exact0 and EVERY broadphase bit remains exact. This is a genuine box-contact physical discrepancy, not missing commands, CPU fallback, a stale report, or a speedup result. New CPU observer3582399 stopped normally in prefix-failed state, preserving both passing100 and failing150prefix directories. It NEVER stopped/restarted the native worker. Full supervisor audit still runs after actual native termination. Prefix credit never grants complete episode/task credit.

New readonly mujoco_task_contact_diagnostic isolates actual step462 BEFORE pose/velocity, ACTUAL native motor inputs and native geometry. C MuJoCo3.3.2 produces10contacts. Same JAX Newton solver with mapped C contacts converges4iterations, max Cqacc error.002804969445; with production unique SAT manifold it converges4iterations and matches actual NPU qacc within.015380859375 but differs from C by91.570325137. Raw SAT differs from C262.272717715/native170.708984375; exact/8ULP uniqueness both reduce to the same91.57C discrepancy. Halving only negative box depth reduces C error to26.073235531 but does NOT establish equivalence. This localizes the main issue to C-vs-MJX contact construction rather than native arithmetic for the emitted solver. C-contact arrays were used ONLY in offline CPU ablations, never supplied to the running NPU. All candidate solver variants converged; diagnostic passed means convergence ONLY, not physical accuracy or a corrected native rollout. Initial CPU diagnostic extraction omitted iteration import and failed before a result; preserved partial C system/source/log under contact-diagnostic/history/before-iteration-import, corrected only the isolated CPU diagnostic and reran. No native source or physical process changed.

The cloned repository already contains tag3.3.2 at1dc5bcb04a51dd1140a2b742353b3446698997f2. Extracted pinned src/engine/engine_collision_box.c and engine_collision_primitive.h plus revision into outputs/tt_isaac/mujoco-3.3.2-source. No checkout/upgrade/source mutation in user mujoco/ was needed; its current3.16.1 source is not silently mixed with3.3.2 runtime. Pinned C face path explicitly halves point depth before publishing contact.dist, and contact point placement/frame handling require a complete port; the partial half-depth ablation is NOT a production fix. Current candidate physical source/graphs remain immutable while750attempt runs.

FastAPI8010 now offers MuJoCo NPU original-policy preset (new nominal episode/published policies/max750), source-closed fresh-process launch gate, child-owned status without parent overwrite, explicit no old-backend resume. New record/audit/source-current/native/supervisor/watcher statuses separate passing prefix, actual failing physics prefix, full episode audit and task success. Known JSON downloads and per-step contact diagnostic route allowlisted; internal raw manifests/inputs not exposed. UI default is the new preset, disables unsupported learned/property/resume choices, shows actual frames and failing physical inspection honestly, preserves old comparison/TGS options. Rejected/unsupported launch cannot spawn; a rapid child status cannot be overwritten by launch metadata. Observer auto-launch added for future UI episodes; present actual CPU watcher was started separately and finished after finding the failing prefix.

Focused tests101PASS (new original method identity, pre-device stale/missing proof block, task source closure, cross-backend checkpoint rejection, unsupported/failed launch gate, rapid-child race, stale/missing raw manifest/audit controls and prefix-vs-full credit, plus existing ground/performance/TGS/web/contracts/trajectory checks). Existing Starlette/httpx warning only. Real browser QA PASS/no JS errors for both passing100 and failing150prefix states; new preset/body/limits/disabled options, actual image, source state and failed inspection labels checked. Submit payload intercepted in browser so NO second physical episode started. qa/mujoco-original-policy-task-prefix100.json/.png retained; final qa/mujoco-original-policy-task.json/.png explicitly records prefix_physics_passedFalse/count48 and no full success. Frame00126 visually inspected as actual original two robots and payload, software rendering; physical FD inspection shows only/dev/tenstorrent/0, no graphics device FD. One immediate API QA request hit ordinary startup connection refusal; same live API handle was confirmed and retried, no physical restart. Final deployment now includes readiness polling. Current owned8010 PID3584657 live, original8000 unchanged. All four performance experiments remain source_current and measurement_verified.

NEXT: preserve actual supervisor3581534/native3581535 and their sealed54files until real terminal state; follow their current handles, never infer stopped from a timeout. Full original policy outcome/retention and final CPU audit remain pending. Independently port C3.3.2 box-box face/edge manifold point/depth/frame logic into NEW isolated CPU/JAX/native candidate, using saved actual failures and boundary/grid cases; simply halving distances is insufficient. Do not overwrite live g14graph/source or claim NPU rendering/Isaac runtime/compiler. CPU candidate work can proceed while physical0 is busy; new native validation waits for that exact worker to finish. Then corrected own-state and full original policy/task checks, original training/randomization and NPU batching/true CPU-relative acceleration remain open. This is progress with a localized numerical gap, not a blocked audit or completion.


2026-10-17T06:00:07.412706+00:00 — Exact C3.3.2 box detector now passes2,073 cases on physical NPU0
Previous goal turn was PROGRESS: actual original-policy adapter/prefix evidence and a localized box-contact fidelity failure. This turn is PROGRESS: complete C face/edge detector + driver filtering/frame port,2,073-case exact CPU proof, device workspace/cross-build, actual native120-core numerical proof, expanded-capacity finding, boundary cancellation/final audit of the known-incorrect original episode, web/tests. Full goal remains ACTIVE. This is collision-kernel correctness, not corrected full-scene physics, CPU speedup, original task/training success or Isaac compiler/runtime proof.

At turn start actual original supervisor3581534/native3581535 were verified LIVE at343/750 controls; no timeout/restart inference. Continued source-preserving independent work while they ran. Observed progression through365/403/410/420 with pinchTrue/liftFalse/moveFalse and no worker error. New corrective detector was fully prepared/reviewable before taking physical0: complete2,073-case CPU+workspace proof and standalone Blackhole cross-link passed. Then wrote contact-correction-transition.json with actual failing150prefix hash, requested750, observed421, exact live worker PID and corrective contract hash. Used existing cancel.requested boundary protocol for the PROVEN contact-equation mismatch and need to validate correction on the ONLY authorized chip, not for delay or observation timeout. Actual worker gracefully stopped at422/750 controls/1688physics steps, statecancelled, native child exit0. Request750 remains; this is NOT a completed750 evaluation or successful corrected run. All54physical source/input files remained unchanged.

Existing supervisor then automatically ran final independent CPU audit on all422committed controls/1688steps. Geometry audit PASS, policies/controller/all2402pair+185group flags PASS;918same-input physical steps FAIL unchanged qpos1e-4/qvel1e-3 bounds. Max qpos.00334570623119/qvel1.33290821448, policy upper1.907348633e-6/lower5.960464478e-7, controllerEXACT0. Pinch recorded, lift/move false. Audit child exit1 and supervisor terminalfailed correctly reflect the fidelity gap. Actual supervisor/native3581534/3581535 handles became MISSING before opening new device test. Their checkpoints, per-step/policy records, passing100prefix and failing150prefix, partial task evidence and cancellation reason preserved. Older TGS queues/evaluations untouched.

Pinned user-cloned MuJoCo contains3.3.2 source revision1dc5bcb04a51dd1140a2b742353b3446698997f2; current checkout stays unchanged at its newer revision. kernels/mujoco_cbox_port.hpp mechanically preserves COMPLETE mjc_BoxBox FACE and EDGE branches, with scalar type/math helpers localized. Original Apache notice retained. New support/API also implement original engine_collision_driver outside-box filter (inflate1.01), LAST-exact-duplicate retention and original mju_makeFrame normalization/tangent rules. Original C maximum contact buffer50 retained. No half-depth-only shortcut, MJX edge fallback, contact omission or host physical callback. Native world/runtime/legacy g14 source graphs remain unchanged.

New mujoco_cbox_reference uses installed CPU MuJoCo3.3.2 explicit-pair collision as independent oracle. Inputs cover16face/edge/boundary witnesses,15actual native geometry frames×103original box pairs (including actual first failure462),512seeded random rotations/sizes/margins =2,073 cases. CPU FP64 port matches contact counts/order/distances/positions/full frames BIT FOR BIT, maxerror0. FP32 port FAILS5cases, maxerror.1920929652, so it is not selected. Actual C cases return up to9contacts; an8-contact assumption would also be inadequate. Source maximum50 storage remains. This proves existing four-slot g14representation must expand before complete integration, not that remaining points can be discarded. Raw expected/actual arrays/source/record SHA closure saved at outputs/tt_isaac/cbox-port-v1/reference.json/all-cases.npz.

Offline Blackhole RISC build/link supports scalar software FP64 via the installed sfpi/GCC15.1.0 libraries. This is NOT FP64 Tensor-core hardware support. Initial unchanged scalar API has6032B caller+3376B detector stack frames; large original arrays exceed comfortable local-stack budget. New workspace variant moves ALL27temporary arrays plus contacts/model/data into explicit per-core work memory; no equation/control/driver-filter changes. Actual reused0xA5-poisoned workspace preserves all2,073outputs BIT FOR BIT. Workspace8,992B, primary stack frames176B+288B (helper max176B), standalone RISC ELF text23,944B,data452B,bss312B. Source/compiler commands, ELF/stack/library/output hashes closed by device-contract.json. CPU-only generic-op descriptor construction passed without opening hardware. Source helper/legacy kernel artifacts left intact.

New mujoco_cbox_reader.cpp executes the complete scalar detector in device BRISC, with explicit32KB circular-buffer scratch: packed31FP64inputs in64uint32row, workspace at512, output at16384;50contacts×13FP64fields plus count/workspace header fits2048uint32row. TensorAccessor page reads/writes and work distribution remain on-device. Host supplies only test geometry/metadata and compares returned outputs AFTER execution. All math including scalar FP64 is DEVICE software arithmetic, never a CPU fallback; remaining matrix physics continues to be separate existing TensixFP32 path. New mujoco_cbox_device requires current full CPU/workspace/cross-build proof BEFORE shared0lock/device constructor, uses120logical device RISC cores, fabricdisabled and TT_VISIBLE_DEVICES=0.

Actual native test3586222 ran after BOTH prior physical handles exited and shared0lock was free. All2,073 cases PASS, ALL count/dist/point/frame outputs EXACTLY equal pinned C oracle, maxerror0, including9-contact cases. Native raw uint32 outputs saved and SHA-sealed. Actual report statechecked/passedTrue/native_verifiedTrue,120cores, physics_cpu_fallbackFalse. First complete fixture dispatch1.224334757s INCLUDING JIT; it is NOT steady-state simulation latency or CPU/NPU speedup evidence. No unrelated old physical proofs rerun. Test closed normally; its actual PID is now missing and shared0lock FREE. Only physical0 was used; other31 devices remain unauthorized.

New read-only mujoco_cbox_status verifies CPU case/source/raw closure, cross-build/workspace artifacts and ALL actual native case identities/counts/output hash. Preserves FP32 failure visibility; exact detector PASS never grants full_physics_integration_verified or task_success. Active exact module/PID reserves web launch. Allowlisted reference/device-contract/native JSON route rejects raw NPZ/ELF. FastAPI shows CPU/native2073exact,120device cores, maxerror0, observed9/sourcecapacity50, and explicit pending four-slot expansion/full physics integration. Cancelled partial policy/audit remains visible with no full success. Removed stale running-prefix/frame-caption wording for stopped attempts. All four historical initial/foot performance experiments remain source_current+measurement_verified within their original scopes.

Focused regression suite111PASS: new FP32-failure-vs-FP64-result scope, stale CPU/source/workspace/RISC/native case/contract/raw revocation, source rejection before device import, proof download allowlist, plus prior policy/ground/performance/TGS/contracts/trajectory checks. Existing Starlette/httpx warning only. Real browser QA PASS/no JS errors, exact proof/capacity/partial-cancel/audit failure labels and no resume/cancel controls checked; artifacts qa/mujoco-cbox-exact-native.json/.png. Final owned API8010 PID3586820 live after exact old-process validation and readiness polling; original8000 PID2382163 untouched. Actual3581534/3581535/3586222 all missing; no live physical worker. No completion or blocked audit satisfied.

NEXT: integrate this detector using ACTUAL NATIVE geometry input/metadata and native output→constraint flow (test-packed FP64 ABI is presently standalone). Expand/contact-address/material/friction/Jacobian/force/sensor/checkpoint metadata to preserve ALL returned points beyond legacy4; source buffer50 and observed9 must be covered by real solver/observation tests. An efficient common-count variant may select from native counts but cannot silently crop larger manifolds. Existing full runtime7757slots/23307rows contains412g14slots (103×4); replacing that group with50points adds4738slots/14214rows. Preserve all185broadphase groups and hard-error missing physical support, every original joint/geometry/motor. Keep old historical graphs/source/proofs immutable in isolated candidate directories. Then new CPU/native same-input+own-state/contact-rich tests before a NEW full original-policy episode; never resume the cancelled422attempt with changed physics. Need actual pinch/lift/move/retention, original training/randomization, matched NPU batching and CPU-relative acceleration; Isaac compatibility compiler remains explicitly later work.


2026-10-17T06:45:38.506310+00:00 — C box/ground manifolds connected to full NPU physics; g29 now the next unsupported group
Previous goal turn was PROGRESS: complete2,073-case device scalar C box detector proof. This turn is PROGRESS: direct device geometry wiring, complete50-point address space, CPU/native expanded constraint/Newton/force propagation, exact C ground/box port, real same-input and own-state original-scene execution, localized model-precision boundary fix, honest FastAPI/launch gates. Full goal remains ACTIVE. MuJoCo NPU acceleration is the user's priority; Isaac compiler remains later. No corrected-policy success, original training, batched throughput, CPU speedup or full goal completion claim.

New mujoco_cbox_layout expands only g14 from103×4 to103×50:4,738new slots,14,214new rows. Full original model now12,495contacts/37,521constraint rows, all36joint limits,2402broadphase pairs,185shape groups,118geometries,54bodies/54DoF/57qpos/36motors unchanged. Exact old-to-new contact/force mapping and per-pair material identities preserved; no old schema/graph/model mutation. New initial-expanded/schema/layout archives remain isolated in cbox-scene-v1. Source maximum50 retained, no crop to4or8.

New kernels/mujoco_cbox_geometry_reader.cpp reads actual native118×3 position and118×3×3 rotation tensors, static original geometry-pair/sizes metadata; performs full C software-FP64 equations on device RISC; emits EVERY point as FP32 distance/position/frame arrays for Tensix constraints. Counts/default slots reset every call. No geometry readback between native kinematics and detector. Host only audits completed raw outputs afterward. New mujoco_cbox_scene prepare/native/audit:22inputs (15original native frames,5new device kinematics from actual before-qpos,8/9-point witnesses)×103pairs =2,266pair cases. All counts/FP32 distances/points/frames, INCLUDING unused slots, EXACT against independent installed C3.3.2. Actual native worker3587452 ended normally;103logical device RISC cores, no physical utilization/speed claim. cbox-scene-v1/contract.json/native.json/audit.json +all raw arrays SHA-closed. Prior2,073-case/120-core golden proof unchanged.

New mujoco_cbox_solver reference and mujoco_cbox_solver_device export/native feed these actual device C contacts through original full-scene make_constraint/Newton equations. Selected original19groups now7,956slots/23,904rows; force expansion returns full37,521rows. Independent CPU full/selected constraint equivalence at actual steps462/476/1200, omitted J/targets EXACTzero, and EVERY nonzero sentinel force row maps correctly including slots5..50. CPU C-qacc errors.00465130878/.00156590123/.00271270072. First CPU candidate incorrectly passed the old-size raw Data to the contact placement helper; complete final force sentinel caught23307vs37521 extent mismatch. Preserved all failed source/fixtures/log under cbox-solver-v1/history/before-expanded-state-extents; corrected placement to return expanded Data and added explicit12495/37521/54shape gate. Full reference then PASS. Export rebuilt CPU constants and checked all3CPU fixtures before emitting constraints/newton/expand. Actual physical solver PASS3cases and all force rows; max native-vs-CPU qacc .00244140625/.000244140625/.00032043457,4/4/6Newton iterations, unrelaxed1e-4rel/1e-2abs component bounds plus original one-step velocity budget. Artifacts cbox-solver-v1 and cbox-solver-device-v1; export worker3588795 and native closed normally. Native CLI needs PYTHONPATH=/workspace/workspace/.venv-mjx/lib/python3.12/site-packages with .venv/bin/python for pinned MJX source identity plus actual TTNN0.79; no CPU physics invocation in native steps.

New MujocoCBoxWorld uses expanded metadata/defaults/full solver in the actual original scene, native dense broadphase, original control/dynamics/implicit integrator/policies. Scalar BoxProgram uses fixed outputs, remains uncaptured; all other original trace safety/audits kept. First full attempt3593043 failed before committing a physical state: three new output CopyDeviceOperation cache buffers were allocated after capture. Preserved complete attempt/source under cbox-connected-v1/history/before-scalar-output-copy-warmup. Corrected scalar Program.prepare_trace to warm exact output-to-slot copies BEFORE any trace; no tracker exemption/disable. Actual second worker3594000 then passed same-input462/463 (qvel5.4755e-5/3.7924e-5), but FAILED476 with original large qpos.003345706/qvel1.332908 error while g14was INACTIVE and onlyg0/g5active. This independent actual state remains at cbox-connected-v1/native.json/actual-2.npz, no overwrite.

Located a SECOND real C-vs-MJX manifold difference: C3.3.2 mjc_PlaneBox enumerates all8corners, retains up to4below-margin/downward corners; MJX plane_convex instead selects manifold support within1mm of deepest support. Can omit already-penetrating corners. New kernels/mujoco_cplane_api.cpp mechanically retains original corner/sign/order/midpoint/frame math with Apache attribution and existing scalar helpers. Separate cplane_geometry_reader and DevicePlaneContacts preserve all15original plane/box pairs and4slots each, directly consuming native geometry; no changes to oldg0graph. cplane-v1 CPU lib and actual physical0 match C EXACT for36inputs×15pairs=540cases, including actual native476geometry and tilt/deep/boundary witnesses. All outputs/count/defaults SHA-closed. New MujocoCBoxPlaneWorld replaces onlyg0/g14before capture and retains entire expanded scene/force/observation layout. First such run3595047 passed all five actual same-input states462/463/476/550/1200 but failed own-state INITIAL step, qvel.047724612; evidence archived under cbox-cplane-connected-v1/history/before-uniform-native-model-precision.

Exact initial-boundary diagnosis preserved there: native FP32 box center z0.3499999940395355 combined with unrounded F64 extent0.35 gives false dist=-5.9604644553e-9 at all4points, enabling support; original CPU geometry and extent both0.35have dist0and no active constraint, so freefall first step. Uniform native_model_metadata now represents ALL collision model sizes/margins in FP32, matching existing Tensix articulated model, then promotes to device softwareFP64 for C collision equations. Geometry remains nativeFP32; outputs FP32. No added epsilon/margin, altered tolerance, scripted pose or fixture-specific rule; original authored model binary untouched. Same conversion applies every plane/box and box/box pair, not only payload. Explicit test verifies IDs/margin/authored buffers unchanged and touching gap stays0. Important: standalone exact detector proofs use their stated input precision; do not claim that rounding model inputs leaves all old oracle arrays unchanged.

Final actual corrected connected worker3595414 (session75046 ended exit1, PID now MISSING) used chip0 only, actual /dev/tenstorrent/0FD confirmed, all31otherchips unauthorized. New source-bound C references from original binary keep qpos1e-4/qvel1e-3 unchanged. Five actual same-input states ALL PASS: max qpos3.0253564365e-7, max qvel5.4338048014e-5;476now qvel3.0275922123e-5 instead of1.332908. First47own-state steps ALL PASS: max qpos8.4880825524e-7 /qvel5.7558017227e-5, every original2402pair/185group flag compared against independent oracle evaluated on actual native geometry, all force/frame observation buffer shapes correct, raw states saved BEFORE assertions. On intended48th step, original native broadphase activates unsupportedg29, and world correctly HARD-ERRORS MissingCollisionProgram instead of dropping it or CPU fallback. Report statefailed/passedFalse,5same-input+47own-state committed, requested64remains; full_physics_integration_verified/task_success False. This is a VERIFIED PARTIAL prefix, NOT64complete or full policy success. Sources/current raw proof remains closed in cbox-cplane-connected-v1.

Next concrete gap: g29=[7,7],data_ids16/18,36pairs/144slots; both meshes are adapted original cylinders (mjx_cylinder_0/_2),128vertices/252triangles each. Existing contacts/g29 old graph SHA6cd38639be619dcb0166f2349fb8675daecb28ce5a92903a8d895bdc5db67184 FAILED native validation (up to2.6e27 error), no current manifold/convex policy; do not trust/force-enable it. Read-only CPU diagnosis from actual completed47-step qpos in g29-next-reference.json finds min C distance.04057407296, closest robot1/FL_hip vsFL_calf. This is a broadphase false positive at this pose but NOT authorization to omit physical support or use CPU distance at runtime. Build isolated CURRENT convex geometry/manifold reference/export/nativeg29 using actual state plus touching/overlap fixtures, correct TT lowerings/ownership/rank2 layouts. Add its144slots/432rows to a new selected native full solver (8,100slots/24,336rows); full schema already includes it (new address8128..8272), so full total12,495/37,521unchanged. Then new connected original-scene attempt to complete64 and discover/implement further genuine active groups; no resume changed-physics prefixes.

FastAPI/readers: new scene/plane/solver/connected proof closure and allowlisted JSON artifact routes, actual module/PID ownership blocks overlaps, current partial-row source/raw gates distinct from full64gate. Existing old four-slot MuJoCo task has VERIFIED918physics failures, so adapter/launch now reject an unchanged rerun BEFORE subprocess/device creation; correction adapter still pending. Original raw episode422/750 and all original source evidence remain current. UI shows22×103direct geometry,3CPU/NPU solver cases,540ground cases,5same-input/47own-state VERIFIED PARTIAL prefix, g29harderror and full task pending. Removed unconditional stale header implying current MuJoCo full task success. All4historical performance experiments remain source_current+measurement_verified; no CPU speedup claim. Scalar collision softwareFP64 is device RISC, not FP64 tensor-core support; collision-only cold1.224s timing is not simulation speedup.

Focused regression101PASS, existing Starlette/httpx warning only. Covers every old/new contact/force/material address, capacity cannot crop4/8/9, current direct/native/ground source closure, stale native force proof rejection BEFORE physical constructor, scalar output-cache warmup, uniform model precision and no authored/margin mutation, known original failure rejects unchanged launch, artifact allowlists and prior policy/ground/adaptive/performance checks. Real browser QA noJSerrors in live and terminal states; final qa/mujoco-cbox-cplane-connected.json/.png records terminalfailed5/47/g29/fullsuccessFalse; old box-only QA retained separately. Final owned API8010 is the PID printed by latest API_READY, original8000 PID2382163 preserved. All known physical workers now MISSING, shared device0lock FREE. User MuJoCo checkout remains clean/read-only.

NEXT after nativeg29/connected64: build a NEW corrected full original-policy adapter/rollout/checkpoint/audit with expanded contact body/force metadata, reuse original DecplmNpuEnv observations/actions/rewards/high52+low45policies/controller, preserve all per-physics/policy records and independent C/policy/controller/all-pair audits. Never resume cancelled422episode with changed physics or relaunch the known-incorrect old preset. Need full750control pinch/lift/move/retention, original training/randomization and matched NPU batching/CPU-relative acceleration. Do not mark complete, redefine goal as short prefix, or mark blocked: meaningful implementation is available with no external blocker.

Final verification 2026-10-17T06:46:02.282793+00:00: owned API8010 PID3596361 live; original8000 PID2382163 preserved. Final browser QA PASS with connected_prefix_verified=True,5same-input/47own-state,g29stop,full/taskFalse; noJavaScript errors. No live physical worker; device0lockFREE.


2026-10-17T07:38:27.430632+00:00 — g29/g30/g31 native support, bounded scratch, full-scene52-step prefix; C nativeCCD host core exact
Previous goal turn was PROGRESS: C box/ground manifolds and expanded solver with5same-input/47own-state checked before unsupportedg29. Current turn is PROGRESS: allthree new collision groups CPU/export/native, full22-group solver with loaded witnesses, real scene execution to52verified steps, precise numerical gap at53, complete-face diagnostic, unmodified pinned C GJK/EPA host proof, prototype corrected policy path, FastAPI/tests/QA. Full goal remains ACTIVE. MuJoCo-first priority retained; no original task/training/batching/CPU speedup/Isaac compiler completion claim.

At start original8000 PID2382163 and owned8010 PID3596361 were alive, no physical worker. Source/user MuJoCo checkout remained clean/read-only. Latest owned8010 PID3612155, original8000 unchanged. All physical/export worker handles in this turn now MISSING and shared device0lock FREE; only physical0 authorized/used. Never used other31chips or restarted a worker for observation delay.

New mujoco_g29.py builds isolated current full-original-vertex hulls and original MJX SAT with unique-fp32-points-v2 cleanup for original36pairs/data16+18. Original bad contacts/g29 graph and diagnostic are untouched.11cases:3saved native geometry fixtures, CPUFKat actual completed47-step NPU qpos (explicit reference only),6support boundary gaps and deep centroid overlap. CPU checks finite arrays and independent C signed-distance overlap/separation; strict CPU rewritten graph equivalence before export. Sources include pinned library math/convex/driver and current topology/lowering/ownership helpers, original full model/schema, all original input hashes. Artifacts g29-v1/ under source_nominal/decplm/mujoco-adaptive. Full source2880k tags preserved.

First actual native3598062 failed OOM at emitted repeat5: [36,378,378,1,3] logical61,725,888B but TILE padding requested21,069,103,104B, with too many retained intermediates. Failed native.json/log/graph remain in g29-v1. New mujoco_g29_runtime.py/G29Program uses existing LargeRepeatTTNN to keep huge repeats row-major until reshape and standard Python alias-safe lifetimes (retain_activations=False). Same graph, same vertices/pairs/axes/indices/equations; no crop or CPU fallback. Eager capture override avoids capturing huge narrowphase scratch; fixed slots/copies still prepared before other traces. Actual g29-rowmajor-v1 native PASS all11complete144-slot arrays. Max distance9.313225746e-10/point2.384185791e-7/frame1.192092896e-7.55large-repeat calls. No physics tolerance relaxation or unordered-manifold shortcut; original full array comparisons rtol1e-4,atol3e-5 unchanged. One pre-device row-major attempt collided with solver export lock; rejected before device opening, preserved g29-rowmajor-lock-rejected.log. Actual exporter was confirmed alive and allowed to finish, then lock FREE/missing handle before native rerun. No overlapping hardware use.

New g29-solver-v1 CPU +g29-solver-device-v1 export/native retain old19groups plusg29:8,100slots/24,336rows, full12,495/37,521unchanged. Three actual contact states462/476/1200 plus a separately labeled STATIC loadedg29 constraint witness. Loaded fixture is not FK/trajectory/C qacc acceptance. Full vsselected J/D/target checked, omitted J/target EXACTzero; g29loaded J/targets nonzero; EVERY nonzero force sentinel row expanded to exact full address. All4actual native component cases PASS. Original-state C/Newton/error bounds retained; static witness uses its proper component scope. New MujocoG29World connects actual native narrowphase +constraints/Newton/integration/force buffers. Actual g29-connected-v1 failed only at step51 unsupportedg30,g31, after5same-input +50own-state PASS. This historical proof remains source-current, statefailed, not64complete.

Offline CPU planning (not runtime) checked128held-control steps: first g0step1,g5step24,g29step48,g30/g31step51,g1step71. This identified missing scope without omitting it. New g30=[7,7] data16/19,36pairs/144slots; g31=[2,7] data-1/16,72pairs/72slots. Separate mujoco_g30/g31.py and *_runtime.py build/reference/export/native current full-vertex geometry. Sphere-mesh g31 keeps original1slot/pair; sphere witness uses actual original radius, not another mesh. Each11CPU/reference and actual0native cases PASS. g31 legitimate large_repeat_calls0 is accepted (no large Cartesian edge repeat); g29/g30 use bounded row-major expansion. Allthree groups144pairs×11=1,584pair cases; strict complete-array numeric comparisons pass. Native g31max point/frame1.1920929e-7 in deep witness; actual native reports sealed in g30/31-rowmajor-v1. All original geometry/filter/body/motor/model files unchanged.

New mujoco_g293031_solver(_device).py keeps all original19plus29/30/31 (22groups),8,316slots/24,984rows. Full original scene12,495/37,521,36joint limits,54DoF/57qpos/54bodies/118geom/36motors/2402broadphase pairs/185groups unchanged. CPU6cases:3actual states +3separate loaded collision-array witnesses (g29/30/31). Each loaded group's J/targets and all force/sensor addresses explicitly checked; every nonzero force row expansion exact. Actual native6PASS, including all three loaded rows and full sentinel. Static loaded witness comparison is not full C trajectory credit. Artifacts g293031-solver-v1 and g293031-solver-device-v1 immutable.

New MujocoMeshWorld in mujoco_mesh_world.py connects all22groups; all3new collision programs eager with fixed native inputs/outputs, C box/plane scalar math same proven FP64 device-RISC with uniform FP32 model constants, standard Tensix FP32 dynamics/solver. New source-closed mujoco_mesh_connected.py original-scene test saves raw arrays BEFORE assertions; checks every original pair/group bit against independent oracle on actual native geometry and full force/frame shapes. Actual worker3610028 ended EXIT1 at numerical failure53, not unsupported physics. Five actual same-input states PASS,52own-state steps PASS. Saved53rd row fails qpos3.9615694887e-4/qvel.07936231308 vs unchanged1e-4/1e-3. Beforefailure own-state errors about1e-6/6.6e-5; no tolerance changes. Active53groups g0/g5/g29/g30/g31,10Newton iterations, all broadphase flags exact. All53records retained in mesh-connected-v1 (own-state-051 is actual before53 state; own-state-052 contains actual native geometry USED at53 and failing after-state). Prefix reader now seals just contiguous52passing rows separately, records53/failed1, fullconnectedFalse. No full64or policy success claim.

Read-only contact-first-failure.json at actual before53 state shows C contacts:4payloadfloor,2eachfloor/base etc,6feet, and8mesh contacts (g29pairs5/10,15/20,63/68,73/78; g30pairs5/11,15/21,63/69,73/79), ONEcontact perpair, penetrations about.00258/.00290. Native SAT gives multiple points and different active forces; max native-vs-C qacc15.874963. Main issue is now C native convex contact construction, not missing graph support. New convex_polygon_geometry.py is CPU diagnostic ONLY, NOT installed in physical world: preserves ALL128vertices and merges coplanar support triangles into66complete polygon faces,192edges,64vertexcaps (no MJX20vertex cap/downsample). Bounds enclose original vertices within3.7253e-9, body/mass data untouched. polygon-contact-diagnostic.json plus triangle/complete-polygon-g29/g30-contact.npz show restored deepest C penetration but16SATcontacts vs4C pergroup. Thus do NOT simply select/deepest/crop points or replace tested physical source with polygon candidate; matching C contact construction still required. Diagnostic log outputs/tt_isaac/mesh-polygon-reference.log retained.

Important next foundation: pinned C3.3.2 revision1dc5bcb04a51dd1140a2b742353b3446698997f2 default NATIVECCD is enabled (disableflags0,enableflags0,ccd_iterations50,ccd_tolerance1e-6). Do NOT switch to libccd/MPR fallback to make port easier; that changes baseline. Extracted original engine_collision_gjk.c (2,396lines) and internal headers to outputs/tt_isaac/nativeccd-port-v1/include/engine. Compiles unchanged on host; nm-undefined audit requires only mju_mulMatVec3,mju_normalize3,mju_warning,sqrt,mjc_pointSupport,mjc_lineSupport plus hostTLS/stack/GOT scaffolding. All other vector functions inline in pinned header. Original convex.h only needs ccd_vec3_t public vector declaration; local minimal ccd/vec3.h is an ABI DECLARATION, no fake libccd collision code.

Host core proof: gcc-O2-ffp-contract=off-PIC-Dmjc_ccd=port_mjc_ccd compiled originalGJK; wrapper.c links original libmujoco3.3.2 and original mjc_initCCDObj SUPPORT CALLBACKS. Exact point/line support equations and makeFrame copied; configmax_contacts1/dist_cutoff0/iterations50/tol1e-6, same nativeCCD output midpoint/normal. Initial wrapper compile lacked private makeFrame declaration/export; corrected explicit exact function (not exported by lib). Result host-core.so reproduces count/dist/point/fullframe for ALL8actual failing mesh pairs BIT FOR BIT, error0. first-failure-host-reference.json closes engine C/header/wrapper/.so/original dynamic support library/model/actual native geometry hashes. Host-only, ORIGINAL CPU SUPPORT CALLBACKS STILL USED, native_verifiedFalse/taskFalse; cannot claim device port. Dependency build-command/undefined-symbols and renamed host object retained.

NEXT implementation: portable native GJK/EPA on device RISC using same tested code. Original main mjc_ccd declares5static _Thread_local arrays (Vertex175;Face1020;Face*map1020;int index176/edge176). At N50 uses them with zero callback allocations in8actual cases; trace reported GJK3..8/EPA5..9 iterations. RISC local8KB cannot hold them. Move same-capacity arrays to explicit per-core L1 workspace (about85KB plus status/model/pair data;128KB or256KB CB may be suitable), preserve capacities/iterations/branches/equations. Replace TLS aliases only; use original raw mesh vertices/mesh_graph adjacency and original support/hill-climb tie ordering, plus sphere/point support. Port mju3D funcs already familiar from C box support, warning must surface explicit device error rather than host callback. Actual native geometry FP32→double, uniform model FP32 representation as existing physics (mesh vertices are float32 in C model); output C onecontact into existing4slots with inactive defaults, no heuristic crop. Host-verify portable support/core over these8cases plus full144pairs/boundaries/random and actual trajectory states BEFORE NPU dispatch, then native parity and a NEW connected attempt (do not resume or overwrite failed53). Need no external user input; no blocked threshold.

Prepared but NOT LAUNCHED corrected original task path: mujoco_g29_task_env/rollout/checkpoint/run/audit/prefix/watch/status/launch.py. Env now imports MujocoMeshWorld; uses original DecplmNpuEnv.step/observations/rewards/_contacts,52high/45low checkpoints/controller, and expanded12495contact-body/sensor mapping (not old runtime7757metadata). RecordedGroundWorld adds explicit full-g29storage and selectioncounts; every actual physical/policy input/output saved. New checkpoint backendmujoco-g29-task-v1 and physical contract explicitly includesCbox50,Cplane4,mesh groups29/30/31,solver8316/full12495,FP32model/deviceF64collision; resume prohibited/old loaders reject. Supervisor closes source/weights/graphs/physics proof, audits every committed control even if native fails. Prefix watcher uses CPU-only copies and never cancels native. Web new physics_backend='mujoco-g29' and frontend preset support; original old4-slot known-failed preset remains disabled. Corrected launch requires COMPLETE current connected64proof, so it is correctly DISABLED at52/53 failure. No750-control attempt started and no new task/checkpoint success claimed. Prototype files are mutable until a real task source contract is created; parent physical artifacts should remain immutable.

FastAPI: mujoco_g29_status for historical first g29 extension; mujoco_mesh_status for all3latest collisions/6case solver/current52prefix/53fail and hostGJK8exact scope. Read-only artifact allowlists /api/decplm/mujoco-g29/... and /api/decplm/mujoco-mesh/{component}/{stage}/{name}; rawNPZ/.so rejected. Actual module/PID owner detection protects shared0 including exports; source-current/prefix/completed scopes distinct. Original8000 kept. Final owned8010 PID3612155 live. New option defaults to corrected mesh prototype, disabled untilgatepasses. UI labels old C/g29 failures as previous candidate; current main mesh panel states records53/verified52/failure and host-only CCD port. All4historical timing experiments remain source_current+measurement_verified and old cancelled422/750policy episode source_currentTrue. No CPU-relative speedup evidence for current corrected physics.

Regression116PASS (existing Starlette/httpx warning only): stale core/graph/export/native/helper/raw/case revocation, exact original pair/force/material addresses, LargeRepeat21GBpadding vs61,725,888logical bytes,6loaded row/full sentinel coverage, unchanged inherited policy/observation/reward/contact methods, resume rejection, source-ready gate cannot be opened by partial52orhostGJK-only proof, stagedartifactallowlists plus old policy/ground/performance checks. One test initially named nonexisting OriginalRolloutRequest; corrected actual DecplmRequest before final116PASS. Real browser final QA PASS/noJSerrors, disabled corrected/oldlaunch,1584nativepaircases,solver6/24984,53recorded52passed1failed,hostCCD8exactbutnativeFalse, no full task credit; qa/mujoco-mesh-contact-fidelity.json/.png. First QA failed only on missing new display phrase; fixed static label to explicitly distinguish records/pass count and reran browser successfully. User MuJoCo checkout clean; no physical process active. Full goal remains ACTIVE, not complete or blocked.


2026-10-17, full CAD world extension and current numerical failure (supersedes old runtime/PID statements above):

User-cloned MuJoCo remains clean at8d3416eb2245eceb390e436e87492fb7aaf98101. Pinned C3.3.2 source/runtime boundary remains unchanged. The original-policy corrected box episode mujoco-policy-box-8bc17d02b0524731 has completed750controls/3000physics; independent final audit passes all physics/policy/controller/broadphase checks, task lift/move remain false. Its169source inputs and all old proofs remain immutable.

New cad-extended-scene-v1 passes1008direct-device geometry inputs/17850pair cases for24additional groups, independently audited against C; no continuous/task/speed credit. New MujocoCADWorld + all37521rows initially failed provider registration before any step (cad-connected-v1 preserved). V2 retains22proven old providers plus24new, all185broadphase groups and full12495contact/37521force observers. It passes22saved cases/64initial steps/44CAD continuation steps, fails firstCAD index44(qvel0.33984). Independent same-input C replay reproduces the large one-step discrepancy. Diagnostic uses EXPANDED slot addresses (original runtime/schema contact offsets are smaller by4738 after box expansion). g20 SAT applies force to4slots where C gives2contacts; new g91/g113frames exact.

cad-legacy-scene-v1 ports ten remaining historical SAT mesh groups g16,g17,g18,g20,g22,g23,g24,g25,g107,g138 through unchanged proven raw-vertex NoC kernel. All458pairs/full raw vertices/hillclimb graphs/four slots preserved. Physical450inputs/20610pair cases + independent C audit PASS, with one explicit static loaded witness/group. Legacy source/runtime/metadata/proofs immutable. V3 source closes these, installs them over previous providers, and adds the v2failure as a23rd saved state. That regression passes (qpos3.97e-7/qvel4.46e-5).

CURRENT terminal cad-connected-v3 FAILED at firstCAD index55(step56), qpos1.29723e-5/qvel0.00164377 against unchanged1e-4/1e-3 bounds. Saved23/initial64/CAD55passed; later3continuations and16switches unexecuted. All raw outputs preserved; physicalPID3639287 exited and driver closed normally. Independent same-input C replay from native index54 yields qvel3.59954e-5/qpos2.83588e-7, unlike accumulated trajectory error. Reproducible module mujoco_cad_failure_diagnostic_v3.py closes inputs/library/model/schema; v3 failure-diagnostic.json records g20 now2Ccontacts/2nativeforce slots. Do not declare whole native physics verified or shorten/skip these64step probes.

cad-precision-reference-v1:12independent CPU64step paths, originalF64 four references replay bit-exactly, each repeated with qpos/qvel rounding, then rounding including warmstart. Seed0rounded-state maxqvel4.7124e-4; seed2rounding variants exceed bound at index63(qvel0.00714578). This is sensitivity only, not all native FP32 arithmetic, an accuracy lower bound, a replacement reference, proof of native error cause or CPU fallback. New precision_status exposes no native/task credit. Next numerical work must isolate cumulative dynamics/integration/geometry precision under the original acceptance bounds; no tolerance increase or CPU correction.

mujoco_cad_connected_audit.py exists for full358(v2)/359(v3) independent CPU/raw audit, not run because native proof failed. mujoco_cad_bench.py defines gated same-world initial-ground and actualg26 windows,32steps,6ABBAAB full/adaptive trials each; preparation correctly rejects failed359step proof. It is unexecuted, no CPU acceleration claim. Learning/batching/task success/Isaac compiler remain unfulfilled. Goal remains ACTIVE, not complete/blocked.

FastAPI owned8010 PID3640515, original8000 untouched. cad_capability contains extended_geometry,legacy_geometry,connected(currentv3+previousv2),precision_reference. Exact CLI-module live detection corrected for v2/v3; all proof routes JSON-only, including failed diagnostic/current precision reference. UI distinguishes component passes and whole-trajectory failures. Full288tests passed, then changed-area21tests passed including5new live/precision tests; source-original750 integrity remains verified. QA qa/mujoco-cad-extended-connected-v3.json/.png reports actual failed trajectory and no JS errors; final rerun includes precision panel. All physical work chip0 only with shared device-0.lock, other31never authorized.


2026-10-17T14:00:57.691036+00:00 — Full-scene implicit precision correction; user conditional pause
Previous goal turn changed local goal/web metadata but did not resolve numerical accuracy. This turn makes concrete progress: FP64 integration88+64 and full C kinematics145 are independently verified; v5 remains terminal failed25saved/64initial/191CAD, third path index63 qvel0.001594442505528093 > unchanged0.001. Prior proofs remain untouched.
New precision-implicit-v1: original effective-mass equation includes affine actuator velocity bias (not merely dof damping, which is zero in this model). Original mju_dot/mju_cholFactor/mju_cholSolve extracted from pinned C3.3.2.92CPU and physical chip0 inputs pass, independent unmodified C raw error0, real-header static stack592bytes, full54DOF/36actuators. RISC device software FP64, no CPU dynamics fallback or speedup claim. Four distinct reset/observation/one-step cases now independently audited against C after isolated private-reset ordering fix.
New isolated v6 closes previous sources and the new component; full362step test26saved+64initial+4x64CAD+16switches started PID3660379 (exec27247). Owned FastAPI8010 restarted PID3660488; original8000 untouched. UI/JSON routes expose v6 and92input component separately, actual live device owner verified. Related45tests pass; broader MuJoCo regression pending.
User explicitly clarified: after the current continuous accuracy error is fixed AND independent C full-scope audit passes, PAUSE the active goal. Do not expand into CPU acceleration/batching/training/compiler afterwards; do not falsely mark overall goal complete. Conditional pause recorded in outputs/tt_isaac/goal.json. Native full validation currently initializing, no pass claimed.


2026-10-17T14:15:05.527059+00:00 — Current CAD continuous accuracy resolved; user-requested pause
v6 complete362native steps26saved+64initial+256CAD+16switches PASS. Third CAD index63 qvel0.0007704678961530931 (v5failed0.001594442505528093), maximum entire-run qpos1.611625784425641e-5/qvel0.0007704678961530931 at unchanged1e-4/1e-3. Independent unmodified C audit362PASS, all2402pairs/185groups and12495contact/37521force observers preserved, private state/kinematics/implicit acceleration continuity verified. No CPU dynamics fallback. Physical worker3660379 exited, shareddevice0lockFREE.
MuJoCo regression326PASS plus7full-proof gate/tamper testsPASS. Actual browserQA PASS, noJSerrors, full current361+1 scope and original failedv5 visible; qa/mujoco-precision-implicit-connected-v6.json/.png. Accuracy resolution evidence in outputs/tt_isaac/accuracy-resolution.json. Owned API8010 PID3660488 remains available; original8000 unchanged. No CPU acceleration, batch, original lift/move success, learning or Isaac compiler completion claimed.
User stopping condition satisfied. Local goal/dashboard reflect PAUSED; system goal pause applied immediately after this record. Stop further goal work. Overall objective remains incomplete, not complete or blocked.


2026-10-18T04:35:59.686535+00:00 — User resume; measured v6 baseline; exact-zero row packing and tracked Newton
User explicitly requested goal continuation2026-10-18. Prior accuracy-only pause condition is revoked/archive in outputs/tt_isaac/goal.json; localstatusactive. System get_goal still returns paused and tool supports no resume state, so do not claim system state changed or mark the incomplete objective complete. Continue authorized work. Latest scope remains MuJoCo NPU acceleration first, original full robot task retained, Isaac compiler later.
cad-timing-v1 uses source-current v6/full362C proof. CPU two original32stepwindows4warmups3trials each, physical ABBAAB6full/adaptive each. All12native finalstates PASS unchanged1e-4/1e-3 and full37521force/12495contact observers. Independent original C timing audit12PASS. Ground median CPU71.83247us, nativefull955.866ms, adaptive180.367ms (5.29956x NPUinternal). CADg26 CPU82.29222us, nativeadaptive1863.33093ms; CPU speedupFalse. Native3691617 exited/driverclosed04:24:21. Onlyphysical0 used, original8000 untouched.
active-rows-v1 CPU33 original all-row Newton fixtures PASS: retainall36limits, omitcontacttripleIFF J and target are bit-exact zero (D is nonzero even for inactive rows); largest33fixtureactivecount14. Capacity64/228solverrows, overflow65 must use original fullNPU, no truncation. Existing model/control/tolerances untouched. Pack/expand real-header build and physical37cases PASS plus independent NumPy audit, including0contacts,65overflow, smallestFP32 subnormal and nonfiniteinactiveD. Originalforce37521addresses exact sentinel scatter. Page-aligned whole-force writes replace pre-native unrun partial-write crossbuild, archived initial-cross-build/.
Packed Newton export reuses unchanged elliptic equations/50iterations/backtracking and pinned FP32lowerings. First native-newton attempt passedcase0 then failedcase1 at50; trace buffer warning preserved. Second native-newton-tracked failed with allocation tracker correctly rejecting live packing temporaries at replay. New FixedDeviceActiveRows preallocates publicpack/force/flag buffers, no acknowledged-corruptible scope or disabled tracker. native-newton-fixed passesall33 with trackerTrue and allinputs/prewarm beforecapture, independently audited against original full-row acceleration/force and realcases conservativeCvelocity budget. Allfailedrecords preserved.
New MujocoActiveRowsWorld inherits v6, uses newsolver onlyfull37521rowpath, exact originalNPU fallback on capacity/nonfiniteflag; ground246 unchanged. New separate active-rows-connected-v1 retains26saved+64initial+4x64CAD+16switches=362. Savesactualfull/packedJ,D,target,friction,mapping/force plus alloriginalphysics buffers, compressesNPZ forzero storage. Oddforcedswitches explicitlyexerciseoriginal37521rowNewton. Independent audit/status are separate copies so oldv6 andtiming sources staycurrent. CurrentnativePID3708076,exec18877 initializing; allnewproofcomponents passed but fullcandidate and performance remain unverified. Related35testsPASS. OwnedAPI8010PID3709113, newtiming/activeRows/candidate panels and exactmoduleliveowners; final browserQA pending. NoCPU acceleration, batchedthroughput, lift/move task success, learning or Isaac compiler completion.


2026-10-18T04:43:37.065174+00:00 — Active-row full scene362+C audit pass; paired timing live
active-rows-connected-v1 native362PASS26saved/64initial/256CAD/16switches, maximumqpos2.2573042039453206e-5/qvel0.0008133428776240237 against unchanged1e-4/1e-3. Actual267packed steps. Independent C audit362PASS; everypackedstep actualfull/packedJ,D,target,materials,map/force stored compressed and independently checked: missingJ/T EXACTzero, no epsilon culling, full37521forces exactscatter, all original2402pairs/185groups/12495contact observers retained. Oddforcedswitches explicitlyexecuteoriginal37521rowNewton. Physical3708076 exited normally.
MuJoCo regression361PASS plus8newfullpacking/tamper/switch checks (related36PASS), priorv6proof and timing remaincurrent. New active-rows-timing-v1 sources frozen after fullcandidate audit, identical outerground/full dispatch, 2windows32steps4warmups, original/packed ABBAAB6trials each, CPU3trials each. CPU completed; native exec74834 live (inspect native.json PID/process). Native timingenvironment hostsameworld; allcorrectness/observer/innerNewton path assertions remainrequired. Newbench/audit/status and API JSON routes separatefromv6benchmark. Owned API8010PID3714188, original8000untouched. Finalpairedtiming audit/browserQA pending. No CPU acceleration/batch/task success claim.


2026-10-18T04:56:18.048568+00:00 — Same-world original/packed timing12 and profile pass
active-rows-timing-v1 nativePID3713554/exec74834 complete12ABBAAB trials, each32steps+4warmups; identical outer dispatch bothvariants. OriginalCAD median1.8641243336260231s/step, packed0.40738851712558244s, NPUinternalratio4.575790075721217. Independent CPU82.52074985648505us/step; CPU speedupFalse. Ground same246rowpath, originals181.355ms vs177.417ms, do not attribute minor spread to packing. Alltimedfinalstate/force/contact bounds andactualoriginal/packedNewton path assertions pass; independent C timingaudit12PASS.
New stage diagnosticprofilePID3720002/exec53561 complete, two8stepwindows4warmups with additional per-programsync, stateboundsPASS and fullobservers retained. CADcostsperstep: activeNewton152.055101ms, fullconstraints107.929899ms, broadphase33.343195ms, activepack33.167614ms, fwdacc18.218581ms, fwdvel12.106806ms. Diagnosticwindowloop410.376952ms, not the primary pairedlatency/utilization. Need constraintgenerationbeforepacking andNewton fusion/precision work; batching remains separately unproven.
Current allphysicaljobs exited normally; onlydevice0used. OwnedFastAPI8010PID3720774. Newtiming9gate/tamper/route testsPASS, priorMuJoCo361PASS and8newconnectedzero-row/switch checksPASS (378distincttests across recorded runs). Actual-browserQA pending. No CPUacceleration, originallift/move/tasksuccess/training/Isaaccompiler completion. Localgoalactive peruserresume, systemget_goal stillpaused because exposedtools cannotresume; do not report systemstateactive or overallcomplete.


2026-10-18T04:59:18.196607+00:00 — Final evidence/browser closure for user resume work
All oldv6 and newcomponent/full362step/paired12trial/profile proofs remain source-current. Actual browser/API QA passed twice, final rerun explicitly checks actual systemgoalPAUSED notice, CAD267packed steps, full362C/row audit, pack37/Newton33, actualNPUinternal4.58x and CPU speedupFalse, diagnosticprofile2windows; noJSerrors. QA qa/mujoco-active-rows-v1.json/.png. Result summary outputs/tt_isaac/active-rows-result.json closes every evidence hash. MuJoCo clone gitstatusclean. All thisphase nativeprocesses missing and device0lockFREE; ownedAPI8010PID3720774 stayslive. Distincttests378 across full361 and17new tests (related36+timing9 runs), allPASS.
Userresumeauthorized work, but get_goal stillPAUSED atfinalcheck; exposedtool supports noresume mutation. Do not callcomplete,blocked orpause again. Localgoal records userrequestedworkactive plus system_goal_statuspaused and notice; web displays actualsystemPAUSED rather than claiming automaticgoalrunning. OverallCPUacceleration/batching/originaltaskliftmove/learning remainunachieved; Isaaccompilerdeferred. Next actualprofiletargets: fullconstraint generation beforepacking107.93ms and packedNewton152.06ms, then independently measuredbatching/generalization/originaltask integration.


2026-10-18T07:45:32.652748+00:00 — User reaffirms MuJoCo NPU simulator objective
The simulator is the primary deliverable; the original two-robot task is an application validation case. Preserve correctness and establish actual CPU-relative acceleration, with batch throughput measured separately. Isaac compatibility compiler remains later work. Existing CAD NPU-internal4.58x improvement is not CPU acceleration. Next implementation targets active-contact selection before full constraint generation; preserve original equations and full-NPU overflow path. Process inspection finds only the two existing web servers, no tt_isaac native worker. Registered system goal remains stale/paused; local objective is aligned without falsely marking the unfinished goal complete.


2026-10-18T08:11:56.171861+00:00 — Active MuJoCo goal; preconstraint assembly component implemented
System get_goal now confirms user-updated MuJoCo simulator objective and ACTIVE status; local goal notice reconciled. Previous goal-setting turn changed local configuration only; this continuation implements actual physics work. New isolated mujoco_preconstraint.py constructs original MJX constraints only for64selected contacts plus36limits, preserving original equations and exact dist-minus-margin activation. CPU33original full-scene fixtures agree with full37521row reference exactly(J/D/aref max0); all omitted fullJ/target verifiedzero. Boundary tests9PASS including FP32smallest subnormal, signedzero, overflow65, nonfinite and subtractionoverflow. Device graph export succeeded. Native component33PASS on physicalchip0, independent originalfull-row audit33PASS; maxJ5.96046448e-8,D7.62939453e-6,aref4.8828125e-4 under unchanged component rtol/atol1e-4. This absolute aref value passes relative tolerance, not an absolute1e-4 claim. All physical workers exited normally. Native maps are PRECOMPUTED FIXTURE INPUTS; no live CPU fallback introduced, but device-side selection and full-world integration remain UNIMPLEMENTED. Next work: device exact selector/maps/material gathering, overflow full-NPU dispatch, connect to original362step/C audit, then matched timing. No new CPU-relative speedup or trajectory proof.
FastAPI owned8010 nowPID3813438 exposes preconstraint state and JSON-only reference/build/export/native artifacts;8000 untouched. HTTP200 api/status and native artifact verified. Targeted pytest38PASS (9new selector + prior CAD/timing). New browser rendering not yet inspected. Immutable prior v6/active-row proofs unchanged.


2026-10-18T08:15:28.488073+00:00 — Device contact selector plus compact constraint component verified
Previous continuation was progress: CPU/native33 compact assembly proved. This turn adds mujoco_preconstraint_select_reader.cpp and DeviceContactSelector. Original model zero-margin requirement explicitly enforced; IEEE bit predicate retains negative subnormals/excludes signedzero; nonfinite/65overflow sets full-path flag. Device scans all12495distances in49pages, emits persistent64mapping/count/fallback slots. No host-created map in graph inputs. New preconstraint-selected-v1 actualnative33original inputs plus7boundary witnesses PASS; independent full-row/map/flag audit33+7PASS, rawfiles/source hashes preserved. Allphysical worker exits confirmed. Onlyphysicalchip0 used. Tests17PASS (9prior+8new audit corruption checks). No trace replay proof, connected trajectory proof, actual overflow-world dispatch or speed measurement yet. NEXT: validate selector/assembly persistent buffers with allocation-tracked graph replay, integrate preconstraint system into isolated full-scene world, preserve fullNPU overflow path and originalforce scatter, run362+C and paired timing. Avoid replacing original fullproof until newproof passes.
FastAPI8010 worker3816166 restarted, exposes selected component verification and JSON-only selected/native/audit endpoints. HTTP200audit33 and HTML field presence checked; browser render not yet inspected. Original8000 unchanged. Overall MuJoCo simulator CPU acceleration remains unachieved, goalACTIVE.


2026-10-18T08:19:13.393784+00:00 — Tracked preconstraint replay and full contact solve component
Prior continuation was progress (actual device selector33+7). This turn isolated preconstraint-traced-v1: all33constraint trace replays with TT_METAL_TRACE_ALLOC_TRACKING=1 and7boundary cases PASS, independent full-row/map audit PASS. Persistent public mapping/count slots survive changing contacts across replay.
Added SelectedContactMaterial and mujoco_preconstraint_material_reader.cpp: gather exact original full friction table ondevice using selector map; inactive padding finiteones, fallback NaNs; reuse original whole-page force expansion with selector map/status. Separate preconstraint-pipeline-v1 preallocates allinputs/material/force buffers before capturing constraint and Newton programs; keeps allocation tracker enabled. Device33full-scene inputs PASS through selector→constraints→Newton→full37521force restoration.33constraint and160Newton trace replays.7selector boundary witnesses still pass. Independent audit33+7 checks originalfull-row constraints, friction indices, originalNewton acceleration/force, omittedJ/target exactlyzero, and originalC conservative one-step velocity budget. NativePIDs3816910,3817619 exited normally, physicalchip0only. No CPU map or dynamics correction in graph inputs.
Targeted26testsPASS (9new actualpipeline/tamper gates plus selector andexistingtiming tests). Fullworld temporal integration, actualoverflow-world dispatch,362step C trajectory and pairedCPU/NPUtiming still outstanding. Do not credit component proof as connectedworld or speedup. Next implement isolated full_compact constraint adapter returning228rows after device selector; use new material/force adapter and existing packedNewton, preserve original37521path on flag/forcedbaseline, prewarm/allocate every persistent slot before capture; then new362proof/audit.
OwnedAPI8010PID3818634, added JSONonly traced/pipeline routes and separate component UI; original8000 untouched. BrowserQA running separately. Goal remainsACTIVE and CPU acceleration unachieved.

2026-10-18T08:19:49.746371+00:00 — Actual browser QA PASS, noJSerrors: qa/mujoco-preconstraint-pipeline.json/.png. Confirms priorv6/packed362/C/timing proofs stillcurrent, newdevice-selection/traced/pipeline stages verified,33constraint/160Newton trace counts rendered, goalACTIVE, CPUaccelerationFalse and connectedpreconstraintFalse. Nativehandles exited anddevice0lockFREE.


2026-10-18T08:25:55.092292+00:00 — Full preconstraint world integrated; original362-scope native validation live
New MujocoPreconstraintWorld swaps only full-system constraints through SelectedSystem: device selection before assembly, originalfull37521NPU on flag or forcedbaseline, packed228Newton with exact originalfriction and fullforce scatter, existingv6FP64kinematics/implicit/integration untouched. Ground246path unchanged. New independent originalC26saved+64initial+4x64CAD+16switches=362 prepared. Snapshots retain actualdistance/map/status/J/D/target/friction/force plus originalfullobservers/privateFP64; separateauditchecks originalCtrajectory, exactselection/forceaddresses, fullfallbackswitches.
First preconstraint-connected-v1 nativePID3820758 failed firstsavedstep: generated_runtime dispatcher correctly rejects INT32flag (onlyUINT32scalar permitted). Oldcomponent directreadback tests did not exercise dispatcherguard. Preserve failedrecord; nophysics/tolerance/trackerbypass. Isolated selector_v2 exposespersistentUINT32controlflag via devicetypecast, leavesINT32mapping/count unchanged. Actual flag-probe0/64/65PASS with productiondevice_onlydispatcherguard. New world_v2/connected_v2/sourceclosedprofilepreconstraint-connected-v2; same362scope. NativePID3823274 exec80861 currentlyconfirmedLIVE (initializing); do not restart on observation timeout. IndependentC auditpending. Onlyphysicalchip0 used.
New unexecuted preconstraint_bench/timing_audit/status targetv2and refusepreparation untilfull362+Cpass; no measurementclaim. Added4fallback/liveinputdispatch unit tests and6rawsnapshotcorruption tests; earlier13and10targetedrunsPASS, combined19running. OwnedAPI8010PID3823519 exposesnewv2liveprogress and JSONnative/contract/audit, oldv1failure preserved via preconstraint-connected-v1route. Statusreaderpreconstraint_status.py is now frozenbyconnectedcontracts; do not edit it. Need followactual80861/PID above, run new v2audit on success, thenprepareCPU/nativepairedtiming. OverallgoalACTIVE,CPUaccelerationunachieved.

Combined19targetedtestsPASS. HTTP200currentv2native route verifiedPID3823274. Currentownednativeexec80861stillliveinitializing; continue samehandle.


2026-10-18T08:32:59.189727+00:00 — Preconstraint full world362+C pass; matched timing started
Previous continuation was progress (integratedworld, preservedINT32guardfailure, isolatedUINT32fix andlivev2run). Continued sameexec80861/PID3823274 to normalcompletion; no restart. preconstraint-connected-v2 completes26saved+64initial+256CAD+16forcedoriginal/groundswitches=362. Maxqpos2.2573042039453206e-5/qvel0.0008133428776240237 under unchanged1e-4/1e-3.267actualpreselectedsteps. Independent originalC audit362PASS, alloriginal2402pairs/185groups/full12495contacts/37521forces, exactdistance selection/friction/forceaddresses andprivateFP64/Ckinematics/implicitcontinuity. PreviousINT32failedv1 preserved.
New6full-proofgate/tamper checks plusprior10relatedtests16PASS. preconstraint-connected_status_v2 now frozenbytimingcontract; do not modify. Benchmarkpreconstraint-timing-v1 prepared onlyafter362+Cgate. CPU3trials each32steps4warmup: initialground72.15587357us/step,CAD81.35690587us. NativepairedABBAAB sameworld original37521vsselected228 (sameouterground/full dispatch),12trials started PID3827783 exec29800; confirmedLIVEinitializing. Futuretiming mustfinish andindependentCtimingaudit before speedcredit. Onlyphysicalchip0.
OwnedAPI8010PID3825524 nowshowsnew362progressandpre_timing; nativeworkeridentityandJSON-onlytimingroutesadded. BrowserQA /tmp/tt_preconstraint_connected_qa.py running exec47472; check beforeclaimingrenderpass. Next follow same timinghandle, auditcompletion, finalmeasurement/browserclosure. StillnoCPUacceleration, batchedthroughput, fulloriginaltaskliftmove/learningcompletion. GoalACTIVE.

2026-10-18T08:34:09.015498+00:00 — BrowserQA PASS noJSerrors: qa/mujoco-preconstraint-connected.json/.png confirmsnew362+C/267selectedandoldproofs,goalACTIVE,livepairedtimingowner. SamepairednativePID3827783 exec29800 is LIVE running, 5/12trials recorded. Do not restart; finalspeedunverified untilall12plusCtimingaudit.


2026-10-18T08:39:56.076292+00:00 — Preconstraint paired timing12+C passes; next Newton fusion CPU gate
Continued actualnativePID3827783 exec29800 to normalcompletion. preconstraint-timing-v1 all12trialsPASS, independentCtiming auditPASS. CADoriginal1.864870227063875s, selected0.32985280493630853s, NPUinternal5.6536436833513175x; CPU81.3569058664us, CPU/NPUratio0.00024664609 soCPUaccelerationFALSE. Groundoriginal180.196ms/selected182.346ms is identical246rowpath spread, not gain. Compared with earlierpacked407.389ms result selected329.853ms is descriptive across runs, not a paired23%claim. New7timinggate/tampertestsPASS.
Inspected originalgeneratedNewton:2161slice/843add/173divide calls, unrolled54Cholesky/triangular solves; structural counts are not latencyattribution. Added isolated mujoco_newton_split.py (samecone/objective/search/stop policy split aroundlinear solve) and mujoco_newton_split_reference.py. Afterphysicaltiming finished, CPU33originalNewton fixtures/160iterations PASS with FP64symmetricCholeskydirection castFP32 andsame50iterationstoplimit. Originalfullacceleration/force tolerances and realcase conservativeCvelocitybudget retained; maxaccelerationdifference0.00390625 acrossallfixtures, nottrajectoryerror. Saved everyactual54x54matrix/gradient/F64direction in newton-split-v1/case-*.npz. No NPU implementation of this split yet, no world/speedcredit. Sourcefiles frozen byreference; futuredevicework inseparatemodule. Next fuseddevice solve can reuse originalC mju_cholFactor/mju_cholSolve from precisionimplicit.hpp, symmetrize matrix asreference, persistentoutputslots beforetrace; validate160directions and splitgraphCPU/native33 beforeworld.
FastAPI developmentmessage corrected: oldpausednotice/407msmainmessage was stale; nowactivegoal andverified329.85ms/CPU81.36us withremaininggap. BrowserQAnewtiming runningexec29268; ownedAPI8010PID3825524. No physicaljobs active afterbenchmark; original8000untouched. GoalACTIVE, CPU acceleration/batching/generalization/applicationtraining unfinished.

2026-10-18T08:40:45.323652+00:00 — TimingbrowserQA PASS noJSerrors, qa/mujoco-preconstraint-timing.json/.png verifiescurrent329.85ms/CPU81.36us,12+Cmeasurement,362+Cphysics, nofalseCPUspeedup. Allphysicalphasehandles terminal; device0lockFREE. SplitCPUreference alsofinished33/160PASS. Next work is fusedNewtondirectiondevicekernel and componentproof; none running atturnend.
