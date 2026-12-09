"""FastAPI dashboard; device execution is isolated in a fresh worker process."""
import fcntl
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .physics import Config
from .storage import DATA, ROOT, now, read_json, write_json, device_lock_path
from .decplm_jobs import ACTIVE, rollout_dir, read_rollout, recent_rollouts,read_training,read_training_repair,read_native_learner_followthrough,read_parameter_validation_owners

app = FastAPI(title="Tenstorrent Physics Lab", version="0.5.0")
children = []


class DecplmRequest(BaseModel):
    model_config = {'extra':'forbid'}
    controls: int = Field(default=750, ge=1, le=1500)
    render_every: int = Field(default=10, ge=1, le=100)
    graph_trace: bool = True
    compact_contacts: bool = True
    broadphase_variant: Literal['default','flat2d'] = 'flat2d'
    dynamics_variant: Literal['default','flat2d'] = 'flat2d'
    broadphase_trace: bool = False
    audit_broadphase: bool = False
    joint_speed_limits: bool = False
    coupled_drives: bool = False
    policy_training_run: str | None = Field(default=None,pattern=r'^[a-zA-Z0-9_-]{1,64}$')
    physics_backend: Literal['existing','source-tgs','mujoco-ground','mujoco-g29','mujoco-box'] = 'existing'
    physics_profile: Literal['nominal','mass-gains-events','source-tgs-materials-mass-gains-events'] = 'nominal'
    resume_from: str | None = Field(default=None,pattern=r'^[a-zA-Z0-9_-]{1,64}$')


class RunRequest(BaseModel):
    execution_mode: Literal["eager", "reuse", "trace", "fused"] = "eager"
    trace_batch: int = Field(default=6, ge=1, le=32)
    scenario: Literal["drop", "slide", "projectile", "collision", "prismatic"] = "drop"
    mass_ratio: float = Field(default=1.0, ge=0.1, le=10)
    joint_mass: float = Field(default=1.0, ge=0.1, le=10)
    joint_stiffness: float = Field(default=8.0, ge=0, le=1000)
    joint_damping: float = Field(default=0.4, ge=0, le=20)
    joint_limit: float = Field(default=1.5, ge=0.1, le=5)
    joint_displacement: float = Field(default=0.8, ge=-5, le=5)
    joint_force: float = Field(default=0, ge=-50, le=50)
    friction: float = Field(default=0.3, ge=0, le=2)
    horizontal_speed: float = Field(default=2.0, ge=0, le=10)
    driver: Literal["ttnn", "isaac_manager"] = "ttnn"
    environments: int = Field(default=1024, ge=1, le=8192)
    steps: int = Field(default=360, ge=1, le=2000)
    dt: float = Field(default=1 / 120, ge=0.001, le=1 / 30)
    restitution: float = Field(default=0.65, ge=0, le=1)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


def run_dir(run_id):
    if not re.fullmatch(r"[a-f0-9]{16}", run_id):
        raise HTTPException(404, "Unknown run")
    path = DATA / "runs" / run_id
    if not path.is_dir():
        raise HTTPException(404, "Unknown run")
    return path


def get_run(path):
    state = read_json(path / "status.json", {})
    if state.get("state") in ("starting", "running", "cancelling") and state.get("pid"):
        try:
            os.kill(state["pid"], 0)
            # A zombie is no longer executing a worker.
            if Path(f'/proc/{state["pid"]}/stat').read_text().split()[2] == "Z":
                raise ProcessLookupError
        except (ProcessLookupError, FileNotFoundError):
            state.update(state="failed", message="Worker exited before completion", updated_at=now())
            write_json(path / "status.json", state)
    return state


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"ok": True, "service": "tt-isaac", "device_execution": "separate worker"}


@app.get("/api/decplm/status")
def decplm_status():
    from .decplm_status import status
    return status()


@app.get('/api/decplm/preview/{case}.png')
def decplm_preview(case: int):
    if case not in range(3):raise HTTPException(404,'Unknown verification frame')
    path=DATA/'decplm'/f'kinematics-preview-{case}.png'
    if not path.is_file():raise HTTPException(404,'No verified NPU frame yet')
    return FileResponse(path,media_type='image/png')


@app.get('/api/decplm/physics-bindings/{name}')
def decplm_physics_bindings(name: str):
    solver_files={'solver-reference.json':'reference.json','solver-preflight.json':'preflight.json',
        'solver-native.json':'native.json','solver-followthrough.json':'followthrough.json'}
    if name not in {'reference.json','parameters.npz','runtime-provenance.json',*solver_files}:
        raise HTTPException(404,'Unknown physics binding evidence')
    path=(DATA/'source_nominal/decplm/tgs-sdk-profile'/solver_files[name] if name in solver_files
          else DATA/'source_nominal/decplm/tgs-sdk-bindings'/name)
    if not path.is_file():raise HTTPException(404,'Physics binding query not ready')
    return FileResponse(path,filename=name)


@app.get('/api/decplm/mujoco-performance/{identifier}/{name}')
def decplm_mujoco_performance_artifact(identifier: str,name: str):
    if (not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',identifier)
            or name not in {'contract.json','cpu.json','program-traces.json','phase-traces.json',
                'program-traces.log','phase-traces.log','profile.json','profile.log','adaptive.json','adaptive.log',
                'natural-validation.json','forced-switch-validation.json','ground.json','ground.log'}):
        raise HTTPException(404,'Unknown MuJoCo performance evidence')
    path=DATA/'source_nominal/decplm/mujoco-performance'/identifier/name
    if not path.is_file():raise HTTPException(404,'MuJoCo measurement not ready')
    return FileResponse(path,filename=name)


@app.get('/api/decplm/mujoco-variant/{name}')
def decplm_mujoco_variant_artifact(name: str):
    if name not in {'build.json','reference.json','export.json','native.json'}:
        raise HTTPException(404,'Unknown MuJoCo variant evidence')
    path=DATA/'source_nominal/decplm/mujoco-adaptive/g0-v1'/name
    if not path.is_file():raise HTTPException(404,'MuJoCo variant stage not ready')
    return FileResponse(path,filename=name)


@app.get('/api/decplm/mujoco-broadphase/{name}')
def decplm_mujoco_broadphase_artifact(name: str):
    if name not in {'build.json','reference.json','export.json','native.json'}:
        raise HTTPException(404,'Unknown MuJoCo broadphase evidence')
    path=DATA/'source_nominal/decplm/mujoco-broadphase/dense-v1'/name
    if not path.is_file():raise HTTPException(404,'MuJoCo broadphase stage not ready')
    return FileResponse(path,filename=name)


@app.get('/api/decplm/mujoco-ground/{name}')
def decplm_mujoco_ground_artifact(name: str):
    if name not in {'build.json','reference.json','export.json','native.json'}:
        raise HTTPException(404,'Unknown MuJoCo foot-contact evidence')
    path=DATA/'source_nominal/decplm/mujoco-adaptive/g0-g5-v1'/name
    if not path.is_file():raise HTTPException(404,'MuJoCo foot-contact stage not ready')
    return FileResponse(path,filename=name)


@app.get('/api/decplm/mujoco-cbox/{name}')
def decplm_cbox_artifact(name: str):
    if name not in {'reference.json','device-contract.json','native.json'}:raise HTTPException(404,'Unknown exact C collision proof')
    path=DATA/'cbox-port-v1'/name
    if not path.is_file():raise HTTPException(404,'Exact C collision proof not ready')
    return FileResponse(path,filename=name)


@app.get('/api/decplm/mujoco-cbox-scene/{name}')
def decplm_cbox_scene_artifact(name: str):
    if name not in {'contract.json','native.json','audit.json','schema-expanded.json'}:
        raise HTTPException(404,'Unknown native scene contact proof')
    path=DATA/'source_nominal/decplm/mujoco-adaptive/cbox-scene-v1'/name
    if not path.is_file():raise HTTPException(404,'Native scene contact proof not ready')
    return FileResponse(path,filename=name)


@app.get('/api/decplm/mujoco-cplane/{name}')
def decplm_cplane_artifact(name: str):
    if name not in {'reference.json','native.json'}:raise HTTPException(404,'Unknown C ground contact proof')
    path=DATA/'source_nominal/decplm/mujoco-adaptive/cplane-v1'/name
    if not path.is_file():raise HTTPException(404,'C ground contact proof not ready')
    return FileResponse(path,filename=name)


@app.get('/api/decplm/mujoco-g29/{stage}/{name}')
def decplm_g29_artifact(stage: str,name: str):
    stages={'collision':('g29-v1',{'reference.json','export.json'}),
        'runtime':('g29-rowmajor-v1',{'native.json'}),
        'solver':('g29-solver-v1',{'reference.json','contract.json'}),
        'solver-device':('g29-solver-device-v1',{'export.json','native.json'}),
        'connected':('g29-connected-v1',{'contract.json','native.json'})}
    if stage not in stages or name not in stages[stage][1]:raise HTTPException(404,'Unknown g29 evidence')
    path=DATA/'source_nominal/decplm/mujoco-adaptive'/stages[stage][0]/name
    if not path.is_file():raise HTTPException(404,'g29 evidence not ready')
    return FileResponse(path,filename=name)


@app.get('/api/decplm/mujoco-mesh/{component}/{stage}/{name}')
def decplm_mesh_artifact(component: str,stage: str,name: str):
    directory=None;allowed=set()
    if component in {'g29','g30','g31'}:
        if stage=='collision':directory=component+'-v1';allowed={'reference.json','export.json'}
        elif stage=='runtime':directory=component+'-rowmajor-v1';allowed={'native.json'}
    elif component=='system':
        if stage=='solver':directory='g293031-solver-v1';allowed={'reference.json','contract.json'}
        elif stage=='solver-device':directory='g293031-solver-device-v1';allowed={'export.json','native.json'}
        elif stage=='connected':directory='mesh-connected-v1';allowed={'contract.json','native.json'}
    elif component=='nativeccd':
        if stage=='runtime':directory='nativeccd-os-v1';allowed={'reference.json','device-contract.json','native.json'}
        elif stage=='geometry':directory='nativeccd-scene-v1';allowed={'contract.json','native.json','audit.json'}
        elif stage=='connected':directory='nativeccd-connected-v1';allowed={'contract.json','native.json'}
        elif stage=='ground':directory='nativeccd-ground-v1';allowed={'contract.json','reference.json','native.json'}
        elif stage=='ground-tiled':directory='nativeccd-ground-tiled-v1';allowed={'contract.json','reference.json','native.json'}
        elif stage=='ground-connected':directory='nativeccd-ground-connected-v1';allowed={'contract.json','native.json'}
        elif stage=='timing':directory='nativeccd-ground-timing-v1';allowed={'contract.json','cpu.json','native.json'}
        elif stage=='timing-v2':directory='nativeccd-ground-timing-v2';allowed={'contract.json','cpu.json','native.json'}
    elif component=='nativeccd-box':
        if stage=='runtime':directory='nativeccd-box-v1';allowed={'reference.json','device-contract.json','native.json'}
        elif stage=='geometry':directory='nativeccd-box-scene-v1';allowed={'contract.json','native.json','audit.json'}
        elif stage=='connected':directory='nativeccd-box-connected-v1';allowed={'contract.json','native.json'}
        elif stage=='diagnostic':directory='nativeccd-box-diagnostic-v1';allowed={'diagnostic.json'}
    elif component=='reference':
        if stage=='cpu-task':directory='cpu-task-reference-v1';allowed={'reference.json','audit.json'}
        elif stage=='cad-transport':directory='nativeccd-noc-v1';allowed={'reference.json','audit.json','device-contract.json','native.json'}
        elif stage=='cad-geometry':directory='nativeccd-noc-scene-v1';allowed={'contract.json','native.json','audit.json'}
        elif stage=='cad-coverage':directory='cad-coverage-v1';allowed={'reference.json','audit.json'}
        elif stage=='plane-mesh':directory='cplanemesh-v1';allowed={'reference.json','audit.json','device-contract.json','fixture-contract.json','native.json'}
        elif stage=='cad-additional':directory='cad-additional-v1';allowed={'reference.json','audit.json','device-contract.json','native.json'}
        elif stage=='allrows':directory='allrows-solver-v2';allowed={'reference.json','contract.json'}
        elif stage=='allrows-previous':directory='allrows-solver-v1';allowed={'reference.json','contract.json','rounding-diagnostic.json','rounding-config-diagnostic.json'}
        elif stage=='allrows-device':directory='allrows-solver-device-v1';allowed={'build.json','export.json','native.json'}
        elif stage=='cad-extended-geometry':directory='cad-extended-scene-v1';allowed={'contract.json','native.json','audit.json'}
        elif stage=='cad-connected':directory='cad-connected-v1';allowed={'contract.json','native.json'}
        elif stage=='cad-connected-v2':directory='cad-connected-v2';allowed={'contract.json','native.json','audit.json','failure-diagnostic.json'}
        elif stage=='cad-connected-v3':directory='cad-connected-v3';allowed={'contract.json','native.json','audit.json','failure-diagnostic.json','failure-same-input.json'}
        elif stage=='cad-connected-v4':directory='cad-connected-v4';allowed={'contract.json','native.json','audit.json'}
        elif stage=='precision-integrator':directory='precision-integrator-v1';allowed={'contract.json','device-contract.json','native.json','audit.json'}
        elif stage=='precision-kinematics':directory='precision-kinematics-v1';allowed={'contract.json','device-contract.json','native.json','audit.json'}
        elif stage=='cad-connected-v5':directory='cad-connected-v5';allowed={'contract.json','native.json','audit.json'}
        elif stage=='cad-connected-v6':directory='cad-connected-v6';allowed={'contract.json','native.json','audit.json'}
        elif stage=='precision-implicit':directory='precision-implicit-v1';allowed={'contract.json','device-contract.json','native.json','audit.json'}
        elif stage=='cad-private-reset':directory='cad-private-reset-v1';allowed={'contract.json','native.json','audit.json'}
        elif stage=='cad-v6-timing':directory='cad-timing-v1';allowed={'contract.json','cpu.json','native.json','audit.json'}
        elif stage in ('batch16-control-v8','batch16-control-timing-v5','batch16-affine-fallback-v1','batch16-control-v6','batch16-control-timing-v3','batch16-sparse-fallback-v1','batch16-control-timing-v1','batch16-control-v4','crb-fp64-v1','newton-fp64-iteration-v1','newton-fp64-search-v1','batch16-control-v3','batch16-fp64-fallback-v1','batch16-distinct-v1','batch16-distinct-v2','batch16-distinct-v3','batch16-distinct-v4','batch16-distinct-v5','batch16-control-v1','batch16-control-v2','batch16-extra-contacts-v1','batch16-control-extra-v1','private-actuation-v1'):directory=stage;allowed={'native.json','native-v2.json','native-v3.json','adapter-native.json','audit.json','proof.json','reference.json','coverage.json','diagnostic.json','prefix-audit.json'}
        elif stage in ('batch16-solver-opt-v1','batch16-fallback-v1','batch16-world-v1','batch16-world-timing-v1'):directory=stage;allowed={'native.json','audit.json','proof.json','cpu.json','export.json'}
        elif stage in ('batch16-dynamics-v1','batch16-dynamics-v2','batch16-dynamics-trace-v1','batch16-dynamics-trace-v2'):directory=stage;allowed={'native.json','audit.json'}
        elif stage in ('outer-dot-v1','outer-dot-v2'):directory=stage;allowed={'native.json','audit.json'}
        elif stage=='batch-newton-outer-dot':directory='batch-newton-outer-dot-v1';allowed={'export.json','native.json','audit.json'}
        elif stage=='batch-world-outer-dot-timing':directory='batch-world-outer-dot-timing-v1';allowed={'native.json','cpu.json','audit.json'}
        elif stage=='constraint-exact':directory='constraint-exact-v1';allowed={'export.json'}
        elif stage=='batch-newton-constraint-exact':directory='batch-newton-constraint-exact-v1';allowed={'native.json','audit.json'}
        elif stage=='batch-world-constraint-exact-timing':directory='batch-world-constraint-exact-timing-v1';allowed={'native.json','cpu.json','audit.json'}
        elif stage=='parallel-newton-direction':directory='parallel-newton-direction-v1';allowed={'native.json','audit.json','timing.json'}
        elif stage=='batch-newton-parallel-direction':directory='batch-newton-parallel-direction-v1';allowed={'native.json','audit.json'}
        elif stage=='batch-world-parallel-direction-timing':directory='batch-world-parallel-direction-timing-v1';allowed={'native.json','cpu.json','audit.json'}
        elif stage in ('collision-parallel-v1','collision-parallel-v2','collision-parallel-v3'):directory=stage;allowed={'native.json','audit.json'}
        elif stage=='batch-world-collision-parallel-timing':directory='batch-world-collision-parallel-timing-v1';allowed={'native.json','cpu.json','audit.json'}
        elif stage=='articulated-exact':directory='articulated-exact-v1';allowed={'export.json','audit.json'}
        elif stage=='batch-world-articulated-exact-timing':directory='batch-world-articulated-exact-timing-v1';allowed={'native.json','cpu.json','audit.json','profile.json','detail-profile.json','profile-audit.json'}
        elif stage=='exact-sfpu-reduce-first':directory='exact-sfpu-reduce-v1';allowed={'native.json','register-probe.json'}
        elif stage=='exact-sfpu-reduce':directory='exact-sfpu-reduce-v2';allowed={'native.json','audit.json','boundary.json','boundary-audit.json'}
        elif stage=='batch-newton-exact-linear':directory='batch-newton-exact-linear-v1';allowed={'export.json','native.json','audit.json'}
        elif stage=='batch-world-exact-linear-timing':directory='batch-world-exact-linear-timing-v1';allowed={'native.json','cpu.json','audit.json'}
        elif stage=='batch-force-only':directory='batch-force-only-v1';allowed={'export.json','contract.json','native.json','audit.json'}
        elif stage=='batch-world-force-only-timing':directory='batch-world-force-only-timing-v1';allowed={'native.json','cpu.json','audit.json'}
        elif stage=='sfpu-reduce':directory='sfpu-reduce-v1';allowed={'native.json','audit.json','world-audit.json'}
        elif stage=='batch-world-sfpu-search-timing':directory='batch-world-sfpu-search-timing-v1';allowed={'native.json','cpu.json','audit.json'}
        elif stage=='batch-newton-sfpu-search':directory='batch-newton-sfpu-search-v1';allowed={'export.json','native.json','audit.json'}
        elif stage=='compensated-matmul':directory='compensated-matmul-v1';allowed={'native.json','audit.json','diagnostic.json','precision-probe.json','precision-probe-signed.json','accumulation-probe.json'}
        elif stage=='batch-world-reduce-timing':directory='batch-world-reduce-timing-v1';allowed={'native.json','cpu.json','audit.json'}
        elif stage=='batch-newton-reduce':directory='batch-newton-reduce-v1';allowed={'export.json','native.json','audit.json'}
        elif stage=='pairwise-reduce':directory='pairwise-reduce-v1';allowed={'native.json','audit.json'}
        elif stage=='batch-world-opt2-timing':directory='batch-world-opt2-timing-v1';allowed={'native.json','cpu.json','audit.json'}
        elif stage=='batch-newton-opt2':directory='batch-newton-opt2-v1';allowed={'export.json','native.json','audit.json'}
        elif stage=='batch-world-fused-timing':directory='batch-world-fused-timing-v1';allowed={'native.json','cpu.json','audit.json'}
        elif stage=='batch-newton-fused':directory='batch-newton-fused-v1';allowed={'native.json','audit.json'}
        elif stage=='batch-world-timing':directory='batch-world-timing-v1';allowed={'native.json','cpu.json','audit.json','profile.json','solver-profile.json'}
        elif stage=='batch-extra-contacts':directory='batch-extra-contacts-v1';allowed={'reference.json','native.json','audit.json'}
        elif stage=='batch-world':directory='batch-world-v1';allowed={'native.json','audit.json','continuous.json','continuous-audit.json','prefix-audit.json','continuous-v2.json','continuous-v2-audit.json','trace.json','trace-v2.json','trace-v2-audit.json','trace-proof.json','fused.json','fused-audit.json','fused-proof.json','opt2.json','opt2-audit.json','opt2-proof.json','reduce.json','reduce-audit.json','reduce-proof.json','sfpu.json','sfpu-audit.json','sfpu_linear.json','sfpu_linear-audit.json','sfpu_search.json','sfpu_search-audit.json','sfpu_search-proof.json','force_only.json','force_only-audit.json','force_only-proof.json','exact_linear.json','exact_linear-audit.json','exact_linear-proof.json','articulated_exact.json','articulated_exact-audit.json','articulated_exact-proof.json','collision_parallel.json','collision_parallel-audit.json','collision_parallel-proof.json','parallel_direction.json','parallel_direction-audit.json','parallel_direction-proof.json','constraint_exact.json','constraint_exact-audit.json','constraint_exact-proof.json','outer_dot.json','outer_dot-audit.json','outer_dot-proof.json'}
        elif stage=='batch-implicit':directory='batch-implicit-v1';allowed={'native.json','audit.json','handoff.json','handoff-audit.json'}
        elif stage=='batch-collision-solver':directory='batch-collision-solver-v1';allowed={'native.json','audit.json'}
        elif stage=='batch-collision':directory='batch-collision-v1';allowed={'native.json','native-v2.json','native-v3.json','adapter-native.json','audit.json','diagnostic-v1.json','boundaries.json','boundaries-v2.json'}
        elif stage=='batch-sphere':directory='batch-sphere-v1';allowed={'reference.json','native.json','audit.json'}
        elif stage=='batch-legacy':directory='batch-legacy-v1';allowed={'native.json','audit.json'}
        elif stage=='batch-cad':directory='batch-cad-v1';allowed={'native.json','audit.json'}
        elif stage=='batch-broadphase':directory='batch-broadphase-v1';allowed={'native.json','audit.json'}
        elif stage=='batch-integrator':directory='batch-integrator-v1';allowed={'native.json','audit.json'}
        elif stage=='batch-kinematics':directory='batch-kinematics-v1';allowed={'native.json','native-v2.json','native-v3.json','adapter-native.json','audit.json'}
        elif stage=='batch-fallback':directory='batch-fallback-v1';allowed={'reference.json','native.json','native-v2.json','native-v3.json','audit.json'}
        elif stage=='batch-contact-solver':directory='batch-contact-solver-v1';allowed={'native.json','native-v2.json','native-v3.json','adapter-native.json','audit.json'}
        elif stage=='batch-material':directory='batch-material-v1';allowed={'native.json','audit.json'}
        elif stage=='batch-newton-direction':directory='batch-newton-direction-v1';allowed={'native.json','audit.json'}
        elif stage=='batch-newton':directory='batch-newton-v1';allowed={'reference.json','native.json','native-v2.json','audit.json'}
        elif stage=='batch-contacts':directory='batch-contacts-v1';allowed={'native.json','audit.json'}
        elif stage=='batch-constraints':directory='batch-constraints-v2';allowed={'reference.json','native.json','audit.json'}
        elif stage=='acceleration-split-timing':directory='acceleration-split-timing-v1';allowed={'contract.json','cpu.json','native.json','audit.json'}
        elif stage=='acceleration-split-connected':directory='acceleration-split-connected-v1';allowed={'contract.json','native.json','audit.json'}
        elif stage=='acceleration-split-component':directory='acceleration-split-v1';allowed={'reference.json','native.json','native-v2.json','native-v3.json','audit.json'}
        elif stage=='selected-gather-timing':directory='preconstraint-gather-timing-v1';allowed={'contract.json','cpu.json','native.json','audit.json'}
        elif stage=='selected-gather-connected':directory='preconstraint-gather-connected-v1';allowed={'contract.json','native.json','audit.json'}
        elif stage=='selected-gather-component':directory='preconstraint-gather-v1';allowed={'reference.json','gather-v2-native.json','gather-v2-audit.json','pipeline-native.json','pipeline-audit.json'}
        elif stage=='broadphase-fused-timing':directory='broadphase-fused-timing-v1';allowed={'contract.json','cpu.json','native.json','audit.json','profile.json'}
        elif stage=='broadphase-fused-connected':directory='broadphase-fused-connected-v1';allowed={'contract.json','native.json','audit.json'}
        elif stage=='newton-split-connected':directory='newton-split-connected-v1';allowed={'contract.json','native.json','audit.json'}
        elif stage=='newton-split-timing':directory='newton-split-timing-v1';allowed={'contract.json','cpu.json','native.json','audit.json'}
        elif stage=='preconstraint-timing':directory='preconstraint-timing-v1';allowed={'contract.json','cpu.json','native.json','audit.json'}
        elif stage=='preconstraint-connected-v1':directory='preconstraint-connected-v1';allowed={'contract.json','native.json','audit.json'}
        elif stage=='preconstraint-connected':directory='preconstraint-connected-v2';allowed={'contract.json','native.json','audit.json'}
        elif stage=='preconstraint-traced':directory='preconstraint-traced-v1';allowed={'native.json','audit.json'}
        elif stage=='preconstraint-pipeline':directory='preconstraint-pipeline-v1';allowed={'native.json','audit.json'}
        elif stage=='preconstraint-selected':directory='preconstraint-selected-v1';allowed={'native.json','audit.json'}
        elif stage=='preconstraint':directory='preconstraint-v1';allowed={'reference.json','build.json','export.json','native.json'}
        elif stage=='active-connected':directory='active-rows-connected-v1';allowed={'contract.json','native.json','audit.json'}
        elif stage=='active-timing':directory='active-rows-timing-v1';allowed={'contract.json','cpu.json','native.json','audit.json','profile.json'}
        elif stage=='active-rows':directory='active-rows-v1';allowed={'reference.json','device-contract.json','native-pack.json','audit-pack.json','build-newton.json','export.json','native-newton.json','native-newton-tracked.json','native-newton-fixed.json','audit-newton-fixed.json'}
        elif stage=='cad-geometry-precision':directory='cad-geometry-precision-reference-v1';allowed={'reference.json'}
        elif stage=='cad-dynamics-precision':directory='cad-dynamics-precision-reference-v1';allowed={'reference.json'}
        elif stage=='cad-legacy-geometry':directory='cad-legacy-scene-v1';allowed={'contract.json','native.json','audit.json'}
        elif stage=='cad-precision':directory='cad-precision-reference-v1';allowed={'reference.json'}
    if directory is None or name not in allowed:raise HTTPException(404,'Unknown mesh physics evidence')
    path=DATA/'source_nominal/decplm/mujoco-adaptive'/directory/name
    if not path.is_file():raise HTTPException(404,'Mesh physics evidence not ready')
    return FileResponse(path,filename=name)


@app.get('/api/decplm/mujoco-cbox-connected/{name}')
def decplm_cbox_connected_artifact(name: str):
    if name not in {'contract.json','native.json'}:raise HTTPException(404,'Unknown corrected C physics proof')
    path=DATA/'source_nominal/decplm/mujoco-adaptive/cbox-cplane-connected-v1'/name
    if not path.is_file():raise HTTPException(404,'Corrected C physics proof not ready')
    return FileResponse(path,filename=name)


@app.get('/api/decplm/rollouts/{run_id}/frames/{name}')
def decplm_rollout_frame(run_id: str,name: str):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',run_id) or not re.fullmatch(r'frame-\d{5}\.png',name):
        raise HTTPException(404,'Unknown rollout frame')
    path=DATA/'source_nominal'/'decplm'/'rollouts'/run_id/name
    if not path.is_file():raise HTTPException(404,'No recorded NPU frame')
    return FileResponse(path,media_type='image/png')


def decplm_run_dir(run_id):
    try:
        path=rollout_dir(DATA,run_id)
    except ValueError as exc:
        raise HTTPException(404,str(exc)) from exc
    if not (path/'status.json').is_file() and not (path/'launch.json').is_file():raise HTTPException(404,'Unknown rollout')
    return path


@app.post('/api/decplm/rollouts',status_code=202)
def start_decplm(request: DecplmRequest):
    DATA.mkdir(parents=True,exist_ok=True)
    with (DATA/'launch.lock').open('w') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if any(job.get('state') in ACTIVE for job in recent_rollouts(DATA)):
            raise HTTPException(409,'An original-policy NPU rollout is already active')
        if (read_training_repair(DATA) or {}).get('live'):
            raise HTTPException(409,'Original training contact support is undergoing native backend validation')
        training=DATA/'source_nominal/decplm/training'
        if any(read_training(path.parent).get('state') in ACTIVE for path in training.glob('*/status.json')):
            raise HTTPException(409,'Original-task training currently owns the NPU execution path')
        if (read_native_learner_followthrough(DATA) or {}).get('live'):
            raise HTTPException(409,'Native learner validation/training currently owns the NPU execution path')
        if any(owner.get('live') for owner in read_parameter_validation_owners(DATA)):
            raise HTTPException(409,'Mutable model validation currently owns the NPU execution path')
        # A second owner can never execute physics concurrently: NpuWorld also
        # acquires this physical lock before opening hardware, independent of DATA.
        with device_lock_path().open('w') as physical:
            try:fcntl.flock(physical,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise HTTPException(409,'Tenstorrent chip 0 is busy') from exc
        profile=DATA/'source_nominal'
        if request.physics_backend=='mujoco-box':
            from .mujoco_box_task_launch import launch
            return launch(request,DATA,children)
        if request.physics_backend=='mujoco-g29':
            from .mujoco_g29_task_launch import launch
            return launch(request,DATA,children)
        if request.physics_backend=='mujoco-ground':
            from .mujoco_task_launch import launch
            return launch(request,DATA,children)
        if request.physics_backend=='source-tgs':
            from .decplm_tgs_web_launch import launch
            return launch(request,DATA,children)
        if request.physics_profile=='source-tgs-materials-mass-gains-events':
            raise HTTPException(422,'The source TGS material profile requires the source-tgs physics backend')
        if request.physics_profile=='mass-gains-events':
            if not (request.graph_trace and request.compact_contacts and request.coupled_drives and request.joint_speed_limits):
                raise HTTPException(422,'Interval forces require the validated compact traced coupled backend')
            from .decplm_wrench_env import checked_connected
            try:checked_connected(profile/'decplm')
            except (ValueError,OSError,KeyError) as exc:raise HTTPException(503,str(exc)) from exc
        selected_policy=None
        if request.policy_training_run is not None:
            if not request.graph_trace:raise HTTPException(422,'Learned upper-policy evaluation requires trace mode')
            if not read_json(profile/'decplm/dynamic-policy/native.json',{}).get('passed'):
                raise HTTPException(503,'Learned upper-policy evaluation needs actual native live-weight inference validation')
            from .decplm_dynamic_policy import policy_descriptor
            try:selected_policy=policy_descriptor(profile/'decplm',request.policy_training_run)
            except (ValueError,OSError,KeyError) as exc:raise HTTPException(422,str(exc)) from exc
        required=['runtime/schema.json','scene-mjx.mjb','control/high/codegen/graph_0/main.py',
                  'control/low/codegen/graph_0/main.py','control/controller/codegen/graph_0/main.py']
        if any(not (profile/'decplm'/name).is_file() for name in required):
            raise HTTPException(503,'Original-model NPU programs are not prepared')
        if request.compact_contacts and not read_json(profile/'decplm'/'component-world-compact-trace-metal.json',{}).get('passed'):
            raise HTTPException(503,'Compact original-model physics has not passed connected native validation')
        if request.broadphase_trace and (request.broadphase_variant!='flat2d' or not request.audit_broadphase):
            raise HTTPException(422,'Experimental broadphase capture requires flat2d and the independent diagnostic audit')
        if request.coupled_drives and (not request.joint_speed_limits or request.dynamics_variant!='flat2d'):
            raise HTTPException(422,'Coupled implicit drives require the authored speed bounds and flat2d dynamics')
        if request.coupled_drives and not read_json(profile/'decplm/coupled-drive/world-trace.json',{}).get('passed'):
            raise HTTPException(503,'Coupled contact/drive/speed physics needs loaded full-world trace validation')
        if request.broadphase_variant!='default' or request.dynamics_variant!='default':
            if not request.graph_trace or not request.compact_contacts:
                raise HTTPException(422,'This variant requires the validated compact trace configuration')
            suffix='-speedlimits' if request.joint_speed_limits else ''
            name=f'component-world-compact-trace-{request.broadphase_variant}-{request.dynamics_variant}{suffix}-metal.json'
            if request.coupled_drives:name='coupled-drive/connected/validation.json'
            validation=read_json(profile/'decplm'/name,{})
            if not validation.get('passed'):
                raise HTTPException(503,'Requested physics variants need connected native validation')
            from .jax_manifold import POLICY as MANIFOLD_POLICY
            from .jax_newton import POLICY as SOLVER_POLICY
            if request.coupled_drives:
                from .jax_coupled_drive import POLICY as SOLVER_POLICY
            if validation.get('contact_manifold_policy')!=MANIFOLD_POLICY or validation.get('contact_solver_policy')!=SOLVER_POLICY:
                raise HTTPException(503,'Current contact manifold and solver need connected native validation')
        elif request.compact_contacts:
            from .jax_manifold import POLICY as MANIFOLD_POLICY
            from .jax_newton import POLICY as SOLVER_POLICY
            validation=read_json(profile/'decplm/component-world-compact-trace-metal.json',{})
            if validation.get('contact_manifold_policy')!=MANIFOLD_POLICY or validation.get('contact_solver_policy')!=SOLVER_POLICY:
                raise HTTPException(503,'Current contact manifold and solver need connected native validation')
        if request.joint_speed_limits and request.dynamics_variant!='flat2d':
            raise HTTPException(422,'Joint-speed impulses require flat2d dynamics')
        resume_control=0
        if request.resume_from:
            from .decplm_checkpoint import load
            source=decplm_run_dir(request.resume_from)
            if read_rollout(source).get('checkpoint_resume_supported') is False:
                raise HTTPException(422,'This physics backend requires a fresh episode')
            if read_rollout(source).get('state') in ACTIVE:raise HTTPException(409,'Checkpoint source is still running')
            try:
                policy_options={'policy_override':selected_policy} if selected_policy is not None else {}
                if request.physics_profile!='nominal':policy_options['physics_profile']=request.physics_profile
                if request.coupled_drives:metadata,_=load(source/'checkpoint.npz',profile/'decplm',velocity_limits=True,implicit_drives=True,**policy_options)
                elif request.joint_speed_limits:metadata,_=load(source/'checkpoint.npz',profile/'decplm',velocity_limits=True,**policy_options)
                else:metadata,_=load(source/'checkpoint.npz',profile/'decplm',**policy_options)
            except (OSError,ValueError,KeyError) as exc:raise HTTPException(422,str(exc)) from exc
            resume_control=metadata['control']
            if request.controls<=resume_control:raise HTTPException(422,'Final control must exceed the checkpoint control')
        identifier='policy-'+uuid4().hex[:16];path=rollout_dir(DATA,identifier);path.mkdir(parents=True)
        state={'id':identifier,'state':'starting','controls':resume_control,'requested_controls':request.controls,
               'task_success':False,'started_at':now(),'updated_at':now(),
               'execution_configuration':{'broadphase_variant':request.broadphase_variant,'dynamics_variant':request.dynamics_variant,
                                          'broadphase_trace':request.broadphase_trace,'audit_broadphase':request.audit_broadphase}}
        state['execution_configuration']['joint_speed_limits']=request.joint_speed_limits
        state['execution_configuration']['coupled_drives']=request.coupled_drives
        state['execution_configuration']['policy_training_run']=request.policy_training_run
        state['execution_configuration']['physics_profile']=request.physics_profile
        if selected_policy is not None:state['policy_override']=selected_policy
        if request.resume_from:state['resumed_from']=request.resume_from
        write_json(path/'status.json',state)
        try:
            with (path/'worker.log').open('w') as log:
                command=[sys.executable,'-m','tt_isaac.decplm_rollout','--id',identifier,
                         '--controls',str(request.controls),'--render-every',str(request.render_every)]
                if request.resume_from:command+=['--resume-from',request.resume_from]
                if request.policy_training_run is not None:command+=['--policy-training-run',request.policy_training_run]
                if request.physics_profile!='nominal':command+=['--physics-profile',request.physics_profile]
                child=subprocess.Popen(command,
                    cwd=ROOT,env={**os.environ,'TT_ISAAC_DATA':str(profile),
                                  'TT_ISAAC_GRAPH_TRACE':'1' if request.graph_trace else '0',
                                  'TT_ISAAC_COMPACT_CONTACTS':'1' if request.compact_contacts else '0',
                                  'TT_ISAAC_BROADPHASE_VARIANT':request.broadphase_variant,
                                  'TT_ISAAC_DYNAMICS_VARIANT':request.dynamics_variant,
                                  'TT_ISAAC_TRACE_BROADPHASE':'1' if request.broadphase_trace else '0',
                                  'TT_ISAAC_AUDIT_BROADPHASE':'1' if request.audit_broadphase else '0',
                                  'TT_ISAAC_JOINT_SPEED_LIMITS':'1' if request.joint_speed_limits else '0',
                                  'TT_ISAAC_COUPLED_DRIVES':'1' if request.coupled_drives else '0',
                                  'TT_METAL_TRACE_ALLOC_TRACKING':'1'},
                    stdout=log,stderr=log,start_new_session=True)
            children.append(child);state['pid']=child.pid;write_json(path/'status.json',state)
        except OSError as exc:
            state.update(state='failed',error=str(exc));write_json(path/'status.json',state)
            raise HTTPException(503,'Rollout worker could not start') from exc
        return state


@app.get('/api/decplm/rollouts/{run_id}')
def decplm_run_status(run_id: str):return read_rollout(decplm_run_dir(run_id))


@app.get('/api/decplm/rollouts/{run_id}/comparison')
def decplm_run_comparison(run_id: str):
    path=decplm_run_dir(run_id)
    from .decplm_comparison import comparison
    try:return comparison(path.parent.parent,run_id)
    except (ValueError,SyntaxError) as error:raise HTTPException(422,str(error)) from error


@app.post('/api/decplm/rollouts/{run_id}/cancel')
def cancel_decplm(run_id: str):
    path=decplm_run_dir(run_id)
    if read_rollout(path).get('state') not in ACTIVE:raise HTTPException(409,'Rollout has already finished')
    (path/'cancel.requested').touch()
    return {'requested':True,'message':'Stop requested at the next policy boundary'}


@app.get('/api/decplm/rollouts/{run_id}/log')
def decplm_run_log(run_id: str):
    path=decplm_run_dir(run_id)/'worker.log'
    if not path.is_file():return {'text':'No worker log recorded for this CLI run'}
    with path.open('rb') as stream:
        stream.seek(max(0,path.stat().st_size-20000))
        return {'text':stream.read().decode(errors='replace')}


@app.get('/api/decplm/rollouts/{run_id}/contact-diagnostic/{step}')
def decplm_contact_diagnostic(run_id: str,step: int):
    if not 1<=step<=3000:raise HTTPException(404,'Unknown physical-step diagnostic')
    path=decplm_run_dir(run_id)/'contact-diagnostic'/f'step-{step:05d}'/'reference.json'
    if not path.is_file():raise HTTPException(404,'Recorded-step CPU diagnostic not ready')
    return FileResponse(path,filename=f'contact-step-{step:05d}.json')


@app.get('/api/decplm/rollouts/{run_id}/artifacts/{name}')
def decplm_artifact(run_id: str,name: str):
    if name not in {'status.json','states.npz','checkpoint.npz','trajectory-audit.json',
                    'boundary-audit.json','live-lift-window-audit.json','interval-event-audit.json',
                    'startup-properties.mjb','trajectory.json','live-trajectory-audit.json',
                    'task-contract.json','mujoco-task-audit.json','mujoco-followthrough.json','mujoco-prefix-audit.json'}:raise HTTPException(404,'Unknown artifact')
    path=decplm_run_dir(run_id)/name
    if not path.is_file():raise HTTPException(404,'Artifact not ready')
    return FileResponse(path,filename=name)


@app.get("/api/decplm/log/{name}")
def decplm_log(name: str):
    from .decplm_status import read_log
    try:
        return {"text":read_log(name)}
    except ValueError as exc:
        raise HTTPException(404,str(exc)) from exc


@app.get("/api/status")
def status():
    children[:] = [p for p in children if p.poll() is None]
    paths = sorted((DATA / "runs").glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    runs = [get_run(p) for p in paths[:20] if p.is_dir()]
    return {"development": read_json(DATA / "development.json", {}),
            "verification": read_json(DATA / "verification.json"),
            "native_integration": read_json(DATA / "native-integration.json"),
            "spatial_verification": read_json(DATA / "spatial-verification.json"),
            "coupled_verification": read_json(DATA / "coupled-verification.json"),
            "goal": read_json(DATA / "goal.json"),
            "benchmark": read_json(DATA / "benchmark.json"),
            "optimization_benchmark": read_json(DATA / "optimization-benchmark.json"),
            "fallback_audit": read_json(DATA / "fallback-audit.json"),
            "fused_verification": read_json(DATA / "fused-verification.json"),
            "fused_benchmark": read_json(DATA / "fused-benchmark.json"),
            "optimized_verification": {mode: read_json(DATA / f"coupled-verification-{mode}.json")
                                       for mode in ("reuse", "trace")},
            "runs": runs, "latest": runs[0] if runs else None, "time": now()}


@app.post("/api/runs", status_code=202)
def start_run(request: RunRequest):
    try:
        config = Config(**request.model_dump(exclude={"driver"})).validate()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "launch.lock").open("w") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        for path in (DATA / "runs").glob("*"):
            if get_run(path).get("state") in ("starting", "running", "cancelling"):
                raise HTTPException(409, "An NPU run is already active")
        run_id = uuid4().hex[:16]
        path = DATA / "runs" / run_id
        path.mkdir(parents=True)
        from dataclasses import asdict
        write_json(path / "config.json", asdict(config))
        state = {"id": run_id, "state": "starting", "step": 0, "config": asdict(config),
                 "driver": request.driver,
                 "created_at": now(), "updated_at": now(), "message": "Opening Tenstorrent chip 0"}
        write_json(path / "status.json", state)
        write_json(DATA / "latest.json", {"id": run_id})
        # Child waits for launch.lock until its PID is durably recorded.
        try:
            with (path / "worker.log").open("w") as log:
                child = subprocess.Popen([sys.executable, "-m", "tt_isaac.worker", run_id],
                                         cwd=ROOT, stdout=log, stderr=log, start_new_session=True)
            children.append(child)
            state["pid"] = child.pid
            write_json(path / "status.json", state)
        except OSError as exc:
            state.update(state="failed", message=str(exc))
            write_json(path / "status.json", state)
            raise HTTPException(503, "Worker could not start") from exc
        return state


@app.get("/api/runs/{run_id}")
def read_run(run_id: str):
    return get_run(run_dir(run_id))


@app.get("/api/runs/{run_id}/trajectory")
def trajectory(run_id: str):
    return read_json(run_dir(run_id) / "trajectory.json", {"frames": []})


@app.get("/api/runs/{run_id}/log")
def log(run_id: str):
    path = run_dir(run_id) / "worker.log"
    if not path.exists():
        return {"text": "Worker starting"}
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 16000))
        return {"text": stream.read().decode(errors="replace")}


@app.post("/api/runs/{run_id}/cancel")
def cancel(run_id: str):
    path = run_dir(run_id)
    if get_run(path).get("state") not in ("starting", "running", "cancelling"):
        raise HTTPException(409, "Run has already finished")
    (path / "cancel").touch()
    return {"requested": True, "message": "Worker will stop after the current step"}


@app.get("/api/runs/{run_id}/artifacts/{name}")
def artifact(run_id: str, name: str):
    if name not in {"scene.usda", "trajectory.usda", "native-final.usda", "report.json", "config.json", "states.npz"}:
        raise HTTPException(404)
    path = run_dir(run_id) / name
    if not path.is_file():
        raise HTTPException(404, "Artifact not ready")
    return FileResponse(path, filename=name)

class SimulatorRequest(BaseModel):
    model_config = {'extra':'forbid'}
    steps: int = Field(default=64, ge=1, le=64, strict=True)

@app.post('/api/decplm/simulator/runs',status_code=202)
def start_batch_simulator(request: SimulatorRequest):
    from .mujoco_simulator_jobs import launch
    try:return launch(DATA,request.steps,children)
    except BlockingIOError as exc:raise HTTPException(409,'Tenstorrent chip 0 or the batch simulator is busy') from exc

@app.get('/api/decplm/simulator/runs/{identifier}')
def batch_simulator_status(identifier: str):
    from .mujoco_simulator_jobs import read_job
    try:return read_job(DATA,identifier)
    except ValueError as exc:raise HTTPException(404,str(exc)) from exc

@app.get('/api/decplm/simulator/runs/{identifier}/artifacts/{name}')
def batch_simulator_artifact(identifier: str,name: str):
    from .mujoco_simulator_jobs import job_dir
    if name not in {'audit.json','trajectory.npz','worker.log','request.json'}:raise HTTPException(404,'Unknown simulator artifact')
    try:path=job_dir(DATA,identifier)/name
    except ValueError as exc:raise HTTPException(404,str(exc)) from exc
    if not path.is_file():raise HTTPException(404,'Simulator artifact is not ready')
    return FileResponse(path,filename=name)


@app.get('/api/decplm/simulator/benchmark')
def batch_simulator_benchmark():
    from .mujoco_cached_newton_status import status
    # The comparison is the matched CPU run, independent of historical NPU baselines.
    return {'engine':'fp64-cached-v11',**status(DATA/'source_nominal/decplm/mujoco-adaptive',{'measurement_verified':False})}
