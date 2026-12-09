"""Connect original MuJoCo G1 mass and smooth forces to the NPU Euler stage."""

import fcntl
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

from .decplm_parameter_world import digest
from .mujoco_g1_euler_kinematics import G1EulerKinematics, g1_scenes, reference_trace
from .mujoco_precision_integrator import REVISION, function
from .storage import DATA, ROOT, device_lock_path, now, write_json


def port_header():
    sources = {name: subprocess.check_output(
        ["git", "-C", str(ROOT/"mujoco"), "show", f"{REVISION}:src/engine/engine_{name}.c"],
        text=True,
    ) for name in ("core_smooth", "util_blas", "util_spatial")}
    core = sources["core_smooth"]
    header = core.split("#include", 1)[0] + """#pragma once
#include "mujoco_precision_kinematics.hpp"
#include "mujoco_precision_implicit.hpp"
namespace mujoco_g1_smooth {
using mujoco_precision::mjtNum;
using mujoco_precision::mjMINVAL;
using mujoco_precision_fk::mjtJoint;
using mujoco_precision_fk::mjJNT_FREE;
using mujoco_precision_fk::mjJNT_BALL;
using mujoco_precision_fk::mjJNT_SLIDE;
using mujoco_precision_fk::mjJNT_HINGE;
using mujoco_precision_fk::mju_zero;
using mujoco_precision_fk::mju_zero3;
using mujoco_precision_fk::mju_copy;
using mujoco_precision_fk::mju_copy3;
using mujoco_precision_fk::mju_addTo3;
using mujoco_precision_fk::mju_addToScl3;
using mujoco_precision_fk::mju_sub3;
using mujoco_precision_implicit::mju_dot;
struct mjModel {
  int nbody, njnt, nv, nM;
  struct { const double* gravity; } opt;
  const double *body_mass, *body_inertia, *dof_armature, *dof_M0;
  const int *body_parentid, *body_rootid, *body_dofadr, *body_dofnum, *jnt_type,
            *jnt_dofadr, *jnt_bodyid, *dof_bodyid, *dof_parentid, *dof_Madr,
            *dof_simplenum, *dof_jntid;
};
struct mjData {
  double *xipos, *ximat, *xmat, *xanchor, *xaxis, *subtree_com, *cinert, *cdof, *crb,
         *qM, *cvel, *cdof_dot, *qvel, *qacc, *stack;
};
inline double* allocate(double*& stack, int count) {
  double* result = stack;
  stack += count;
  return result;
}
#define mjSTACKALLOC(d, n, type) allocate((d)->stack, (n))
#define mj_markStack(d) double* saved_stack = (d)->stack
#define mj_freeStack(d) ((d)->stack = saved_stack)
#define mjFALLTHROUGH [[fallthrough]]
#define mjMAX(a, b) ((a) > (b) ? (a) : (b))
#define mjDISABLED(flag) false // Caller requires original G1 settings with no disable flags.
#define TM_START
#define TM_END(timer)
"""
    for filename, names in (
        ("util_blas", ("mju_scl3", "mju_scl", "mju_add", "mju_addTo", "mju_addToScl", "mju_mulMatTVec")),
        ("util_spatial", ("mju_cross", "mju_crossMotion", "mju_crossForce", "mju_inertCom",
                          "mju_mulInertVec", "mju_dofCom", "mju_mulDofVec")),
        ("core_smooth", ("mj_comPos", "mj_crb", "mj_comVel", "mj_rne")),
    ):
        for name in names:
            header += "inline " + function(sources[filename], name) + "\n"
    return header + """#undef mjSTACKALLOC
#undef mj_markStack
#undef mj_freeStack
#undef mjFALLTHROUGH
#undef mjMAX
#undef mjDISABLED
#undef TM_START
#undef TM_END
}
"""


def smooth_metadata(model):
    if ((model.nbody, model.nM, model.nu, model.ntendon, model.opt.disableflags) != (31, 341, 29, 0, 0)
            or model.opt.density != 0 or model.opt.viscosity != 0 or model.nplugin
            or not np.all(model.actuator_gear[:, 0] == 1)
            or not np.all(model.actuator_gainprm[:, 0] == 1)
            or any(np.any(getattr(model, field)) for field in (
                "body_gravcomp", "jnt_stiffness", "actuator_trntype", "actuator_gaintype",
                "actuator_biastype", "actuator_dyntype", "actuator_forcelimited"))
            or not np.array_equal(np.sort(model.actuator_trnid[:, 0]), np.arange(1, 30))):
        raise ValueError("Unsupported G1 smooth dynamics settings")
    real = np.concatenate([
        model.opt.gravity, model.body_mass, model.body_inertia.ravel(), model.dof_armature,
        model.dof_M0, model.dof_damping, model.actuator_ctrlrange.ravel(), model.jnt_actfrcrange.ravel(),
    ])
    integer = np.concatenate([
        *[getattr(model, field) for field in (
            "body_rootid", "body_dofadr", "body_dofnum", "jnt_dofadr", "jnt_bodyid", "dof_bodyid",
            "dof_parentid", "dof_Madr", "dof_simplenum", "dof_jntid",
            "actuator_ctrllimited", "jnt_actfrclimited")],
        model.actuator_trnid[:, 0],
    ]).astype(np.int32)
    return (np.pad(real, (0, 512-real.size)).view("uint32").reshape(1, 1024),
            np.pad(integer, (0, 1024-integer.size)).view("uint32").reshape(1, 1024))


def audit_scene(device, name, scene, model, pose, fps, kp, kd, folder):
    import ttnn

    from .generated_runtime import device_only

    program = G1EulerKinematics(device, model, np.tile(np.r_[model.qpos0, np.zeros(36)], (16, 1)))
    real, integer = [program.upload(value) for value in smooth_metadata(model)]
    output = program.upload(np.zeros((16*3, 1024), dtype="uint32"))
    trace = reference_trace(model, pose, fps, kp, kd, program.fields)
    assert np.count_nonzero(trace["controls"]) > 0
    fixture = folder/f"{name}-reference.npz"
    np.savez_compressed(fixture, **trace)
    program.reset(trace["initial"], np.ones(16, dtype=bool))
    damped = program.arguments[-1]
    errors = np.zeros(6)
    previous = trace["initial"]
    native_states = []
    for step in range(64):
        mask = trace["reset_mask"][step]
        if mask.any():
            program.reset(trace["reset_states"][step], mask)
            reset = ttnn.to_torch(program.state).numpy().view("float64")
            np.testing.assert_array_equal(reset[mask], trace["reset_states"][step, mask])
            np.testing.assert_array_equal(reset[~mask], previous[~mask])
        oracle = trace["dynamics"][step]
        commands = program.upload(np.c_[trace["controls"][step], oracle[:, 70:105]].view("uint32"))
        with device_only(SimpleNamespace(execute_cpu_hoisted_function=None)):
            program.launch([program.state, commands, program.real, program.integer, real, integer, output],
                           "mujoco_g1_smooth_reader.cpp", [[damped]]*16, 19)
            program(output)
        dynamics = ttnn.to_torch(output).numpy().view("float64").reshape(16, -1)
        state = ttnn.to_torch(program.state).numpy().view("float64").copy()
        fk = ttnn.to_torch(program.output).numpy().view("float64").reshape(16, -1)
        np.testing.assert_array_equal(fk[:, 0], 0)
        np.testing.assert_array_equal(dynamics[:, 70:105], oracle[:, 70:105])
        error = abs(state-trace["states"][step])
        stage = abs(dynamics[:, :1330]-oracle)
        geometry = trace["geometry"][step]
        errors = np.maximum(errors, [error[:, :36].max(), error[:, 36:71].max(),
                                     stage[:, 105:].max(), stage[:, 35:70].max(),
                                     0 if damped else stage[:, :35].max(),
                                     abs(fk[:, 1:1+geometry.shape[1]]-geometry).max()])
        previous = state
        native_states.append(state)
    if not np.all(errors <= [1e-10, 1e-9, 1e-10, 1e-9, 1e-8, 1e-10]):
        raise AssertionError(f"{name}: integrated state, dynamics or geometry deviates: {errors}")
    native = folder/f"{name}-native.npz"
    np.savez_compressed(native, states=np.stack(native_states))
    return dict(name=name, scene=str(scene), scene_sha256=digest(scene), environments=16, steps=64,
                reset_count=int(trace["reset_mask"].sum()), contact_steps=int(np.count_nonzero(trace["contact_counts"])),
                maximum_contacts=int(trace["contact_counts"].max()), damped_euler=bool(damped),
                maximum_qpos_error=float(errors[0]), maximum_qvel_error=float(errors[1]),
                maximum_mass_matrix_error=float(errors[2]), maximum_smooth_force_error=float(errors[3]),
                maximum_undamped_acceleration_error=float(errors[4]) if not damped else None,
                maximum_kinematic_error=float(errors[5]), maximum_control=float(abs(trace["controls"]).max()),
                fixtures_sha256=digest(fixture), native_states_sha256=digest(native), passed=True)


def main():
    import mujoco
    import torch
    import ttnn

    header = ROOT/"tt_isaac/kernels/mujoco_g1_smooth_port.hpp"
    if mujoco.__version__ != "3.3.2" or header.read_text() != port_header():
        raise ValueError("Pinned MuJoCo C and matching generated dynamics port required")
    folder = Path(tempfile.mkdtemp(prefix="g1-smooth-euler-v1-", dir=DATA))
    print(f"G1 audit output: {folder}", flush=True)
    path = folder/"audit.json"
    sources = [Path(__file__), ROOT/"tt_isaac/mujoco_g1_euler_kinematics.py", header,
               *[ROOT/"tt_isaac/kernels"/name for name in (
                   "mujoco_g1_smooth_reader.cpp", "mujoco_g1_euler_kinematics_reader.cpp",
                   "mujoco_batch_state_reset_reader.cpp", "mujoco_precision_kinematics.hpp",
                   "mujoco_precision_integrator.hpp", "mujoco_precision_implicit.hpp")]]
    report = dict(passed=False, scenes=[], mujoco_revision=REVISION,
                  sources_sha256={str(p):digest(p) for p in sources}, complete_npu_physics=False,
                  scope="G1 state, articulated dynamics, motor forces, Euler and kinematics run on-device. The audit supplies original C constraint forces and PD controls.")
    write_json(path, report)
    torch.set_num_threads(1)
    with device_lock_path().open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
        try:
            for scene in g1_scenes():
                result = audit_scene(device, *scene, folder)
                report["scenes"].append(result)
                print(result, flush=True)
                write_json(path, report)
        finally:
            ttnn.close_mesh_device(device)
    report.update(passed=True, checked_at=now())
    write_json(path, report)


if __name__ == "__main__":
    main()
