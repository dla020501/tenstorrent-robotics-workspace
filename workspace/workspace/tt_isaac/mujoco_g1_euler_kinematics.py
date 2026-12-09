"""Audit G1 Euler integration and forward kinematics on Tenstorrent RISC cores."""

import fcntl
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .decplm_parameter_world import digest
from .mujoco_precision_kinematics import INT_FIELDS, REAL_FIELDS
from .storage import DATA, ROOT, device_lock_path, now, write_json


class G1EulerKinematics:
    """Advance a persistent FP64 state with supplied forward-dynamics results."""

    def __init__(self, device, model, initial):
        import mujoco
        import torch
        import ttnn

        if (model.nq, model.nv, model.njnt, model.na, model.nmocap, model.nplugin) != (
            36, 35, 30, 0, 0, 0
        ) or int(model.opt.integrator) != 0:
            raise ValueError("This kernel requires a 29-joint floating G1 using Euler")
        if tuple(model.jnt_type) != (0,) + (3,)*29:
            raise ValueError("Expected free root followed by 29 hinges")
        self.tt, self.torch, self.device = ttnn, torch, device
        self.batch = len(initial)
        grid = device.compute_with_storage_grid_size()
        if not 0 < self.batch <= grid.x * grid.y:
            raise ValueError("One device core per environment is required")
        self.cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(self.batch)]
        self.ranges = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in self.cores])
        self.fields = ["qpos", "xpos", "xquat", "xmat", "xipos", "ximat", "xanchor",
                       "xaxis", "geom_xpos", "geom_xmat", "site_xpos", "site_xmat"]
        self.sizes = [model.nq, 3*model.nbody, 4*model.nbody, 9*model.nbody,
                      3*model.nbody, 9*model.nbody, 3*model.njnt, 3*model.njnt,
                      3*model.ngeom, 9*model.ngeom, 3*model.nsite, 9*model.nsite]
        joints = np.column_stack([model.jnt_type, model.jnt_qposadr, model.jnt_dofadr])
        real = np.concatenate([[model.opt.timestep], model.dof_damping,
                               *[getattr(model, name).ravel() for name in REAL_FIELDS]])
        integers = np.concatenate([joints.ravel(),
                                   *[getattr(model, name).ravel() for name in INT_FIELDS]])
        if real.size > 1536 or integers.size > 1024 or 1 + sum(self.sizes) > 2560:
            raise ValueError("G1 metadata or output exceeds the kernel's page capacities")
        self.state = self.upload_state(initial)
        self.real = self.upload(np.pad(real, (0, 1536-real.size)).view("uint32").reshape(3, 1024))
        self.integer = self.upload(np.pad(integers.astype("int32"), (0, 1024-integers.size))
                                   .view("uint32").reshape(1, 1024))
        self.output = self.upload(np.zeros((self.batch*5, 1024), dtype="uint32"))
        euler_damp_disabled = bool(model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP))
        self.arguments = [model.nbody, model.ngeom, model.nsite,
                          int(not euler_damp_disabled and np.any(model.dof_damping > 0))]

    def upload(self, words):
        return self.tt.from_torch(self.torch.from_numpy(words.copy()), dtype=self.tt.uint32,
                                  layout=self.tt.ROW_MAJOR_LAYOUT, device=self.device)

    def upload_state(self, state):
        if state.shape != (self.batch, 72) or state.dtype != np.float64 or not np.isfinite(state).all():
            raise ValueError("Expected complete finite FP64 G1 position, velocity and time")
        return self.upload(state.view("uint32"))

    def upload_dynamics(self, dynamics):
        if (dynamics.shape != (self.batch, 1330) or dynamics.dtype != np.float64
                or not np.isfinite(dynamics).all()):
            raise ValueError("Expected G1 qacc, smooth force, constraint force and dense mass")
        packed = np.pad(dynamics, ((0, 0), (0, 1536-1330)))
        return self.upload(packed.view("uint32").reshape(self.batch*3, 1024))

    def launch(self, tensors, kernel_name, extra_arguments, pages):
        tt = self.tt
        arguments = tt.RuntimeArgs()
        for lane, core in enumerate(self.cores):
            arguments[core.x][core.y] = [
                *[tensor.buffer_address() for tensor in tensors], lane, *extra_arguments[lane]
            ]
        kernel_dir = ROOT / "tt_isaac/kernels"
        kernel = tt.KernelDescriptor(
            kernel_source=str(kernel_dir/kernel_name),
            core_ranges=self.ranges,
            compiler_include_paths=[str(kernel_dir)],
            compile_time_args=[arg for tensor in tensors for arg in tt.TensorAccessorArgs(tensor).get_compile_time_args()],
            runtime_args=arguments,
            config=tt.ReaderConfigDescriptor(),
        )
        cb = tt.CBDescriptor(
            total_size=pages*4096, core_ranges=self.ranges,
            format_descriptors=[tt.CBFormatDescriptor(buffer_index=0, data_format=tt.uint32, page_size=4096)],
        )
        tt.generic_op(tensors, tt.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[]))

    def reset(self, states, mask):
        if mask.shape != (self.batch,) or mask.dtype != np.bool_:
            raise ValueError("Expected one boolean reset flag per environment")
        self.launch([self.upload_state(states), self.state], "mujoco_batch_state_reset_reader.cpp",
                    [[int(reset)] for reset in mask], 1)

    def __call__(self, dynamics):
        if tuple(dynamics.shape) != (self.batch*3, 1024) or dynamics.dtype != self.tt.uint32:
            raise ValueError("Expected packed FP64 device dynamics")
        self.launch([self.state, dynamics, self.real, self.integer, self.output],
                    "mujoco_g1_euler_kinematics_reader.cpp", [self.arguments]*self.batch, 13)


def g1_scenes():
    """Load the checked-out Sim2Sim scenes and their released pose samples."""
    import joblib
    import mujoco
    import onnxruntime
    import yaml

    asap = ROOT/"ASAP"
    config = yaml.safe_load((asap/"sim2real/config/g1_29dof_hist.yaml").read_text())
    names = yaml.safe_load((asap/"humanoidverse/config/robot/g1/g1_29dof_anneal_23dof.yaml")
                           .read_text())["robot"]["dof_names"]
    motion_path = next((asap/"humanoidverse/data/motions/g1_29dof_anneal_23dof")
                       .rglob("*side_jump_level1*.pkl"))
    motion = next(iter(joblib.load(motion_path).values()))
    scene = asap/"humanoidverse/data/robots/g1/scene_29dof.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    model.opt.timestep = config["SIMULATE_DT"]
    pose = np.broadcast_to(model.qpos0, (len(motion["dof"]), model.nq)).copy()
    pose[:, :3] = motion["root_trans_offset"]
    pose[:, 3:7] = motion["root_rot"][:, [3, 0, 1, 2]]
    pose[:, 7:] = config["DEFAULT_DOF_ANGLES"]
    pose[:, [model.joint(name).qposadr[0] for name in names]] = motion["dof"]
    yield "asap", scene, model, pose, float(motion["fps"]), np.array(config["MOTOR_KP"]), np.array(config["MOTOR_KD"])

    beyond = ROOT/"BeyondMimic-sim2sim"
    scene = beyond/"unitree_description/mjcf/g1.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(beyond/"policy.onnx"), options,
                                           providers=["CPUExecutionProvider"])
    metadata = session.get_modelmeta().custom_metadata_map
    names = metadata["joint_names"].split(",")
    with np.load(beyond/"motion.npz") as motion:
        # Check the packaged motion's joint order against its ONNX reference export.
        reference = session.run(["joint_pos"], {"obs":np.zeros((1, 160), np.float32),
                                                "time_step":np.zeros((1, 1), np.float32)})[0][0]
        np.testing.assert_allclose(motion["joint_pos"][0], reference, rtol=1e-5, atol=1e-5)
        pose = np.broadcast_to(model.qpos0, (500, model.nq)).copy()
        pose[:, :3] = motion["body_pos_w"][:500, 0]
        pose[:, 3:7] = motion["body_quat_w"][:500, 0]
        pose[:, [model.joint(name).qposadr[0] for name in names]] = motion["joint_pos"][:500]
        fps = float(motion["fps"][0])
    order = [names.index(model.joint(joint).name) for joint in model.actuator_trnid[:, 0]]
    yield ("beyondmimic", scene, model, pose, fps,
           np.fromstring(metadata["joint_stiffness"], sep=",")[order],
           np.fromstring(metadata["joint_damping"], sep=",")[order])


def reference_trace(model, pose, fps, kp, kd, fields):
    """Independent C mj_step trajectories; copy pre-integration forces for the stage audit."""
    import mujoco

    batch, steps = 16, 64
    lanes = [mujoco.MjData(model) for _ in range(batch)]
    ids = np.linspace(0, len(pose)-1, batch, dtype=int)
    initial = np.zeros((batch, 72))
    initial[:, :36] = pose[ids]
    for lane, d in enumerate(lanes):
        mujoco.mj_normalizeQuat(model, initial[lane, :36])
        d.qpos[:] = initial[lane, :36]
    reset_mask = np.zeros((steps, batch), dtype=bool)
    reset_mask[17, ::2] = True
    reset_mask[33, 1::2] = True
    reset_states = np.zeros((steps, batch, 72))
    dynamics = np.zeros((steps, batch, 1330))
    controls = np.zeros((steps, batch, model.nu))
    contact_counts = np.zeros((steps, batch), dtype=int)
    states = np.zeros((steps, batch, 72))
    geometry = []
    oracle = mujoco.MjData(model)
    mass = np.zeros((model.nv, model.nv))
    for step in range(steps):
        row = []
        for lane, d in enumerate(lanes):
            if reset_mask[step, lane]:
                ids[lane] = (ids[lane] + 11) % len(pose)
                mujoco.mj_resetData(model, d)
                d.qpos[:] = pose[ids[lane]]
                mujoco.mj_normalizeQuat(model, d.qpos)
                reset_states[step, lane, :36] = d.qpos
            frame = min(len(pose)-1, ids[lane] + round(d.time*fps))
            goal = pose[frame, 7:]
            control = kp*(goal-d.qpos[7:])-kd*d.qvel[6:]
            limited = model.actuator_ctrllimited.astype(bool)
            control[limited] = np.clip(control[limited], *model.actuator_ctrlrange[limited].T)
            d.ctrl[:] = control
            controls[step, lane] = d.ctrl
            mujoco.mj_step(model, d)
            contact_counts[step, lane] = d.ncon
            mujoco.mj_fullM(model, mass, d.qM)
            dynamics[step, lane] = np.r_[d.qacc, d.qfrc_smooth, d.qfrc_constraint, mass.ravel()]
            states[step, lane] = np.r_[d.qpos, d.qvel, d.time]
            oracle.qpos[:] = d.qpos
            mujoco.mj_kinematics(model, oracle)
            row.append(np.concatenate([getattr(oracle, key).ravel() for key in fields]))
        geometry.append(row)
    assert np.isfinite(states).all() and np.isfinite(dynamics).all()
    assert not any(w.number for d in lanes for w in d.warning)
    assert np.count_nonzero(contact_counts) > 0
    return dict(initial=initial, dynamics=dynamics, states=states, controls=controls,
                contact_counts=contact_counts, reset_mask=reset_mask, reset_states=reset_states,
                geometry=np.asarray(geometry))


def audit_scene(device, name, scene, model, pose, fps, kp, kd, folder):
    import ttnn

    from .generated_runtime import device_only

    program = G1EulerKinematics(device, model, np.tile(np.r_[model.qpos0, np.zeros(36)], (16, 1)))
    trace = reference_trace(model, pose, fps, kp, kd, program.fields)
    fixture = folder/f"{name}-reference.npz"
    np.savez_compressed(fixture, **trace)
    program.reset(trace["initial"], np.ones(16, dtype=bool))
    previous = trace["initial"]
    errors = np.zeros(3)
    geometry_errors = np.zeros(len(program.fields))
    boundaries = np.r_[0, np.cumsum(program.sizes)]
    native_states = []
    for step, dynamics in enumerate(trace["dynamics"]):
        mask = trace["reset_mask"][step]
        if mask.any():
            program.reset(trace["reset_states"][step], mask)
            reset = ttnn.to_torch(program.state).numpy().view("float64")
            np.testing.assert_array_equal(reset[mask], trace["reset_states"][step, mask])
            np.testing.assert_array_equal(reset[~mask], previous[~mask])
        replay_input = program.upload_dynamics(dynamics)
        with device_only(SimpleNamespace(execute_cpu_hoisted_function=None)):
            program(replay_input)
        actual = ttnn.to_torch(program.state).numpy().view("float64").copy()
        fk = ttnn.to_torch(program.output).numpy().view("float64").reshape(16, -1)
        np.testing.assert_array_equal(fk[:, 0], 0)
        delta = actual - trace["states"][step]
        errors = np.maximum(errors, [abs(delta[:, :36]).max(), abs(delta[:, 36:71]).max(),
                                    abs(delta[:, 71]).max()])
        difference = abs(fk[:, 1:1+boundaries[-1]]-trace["geometry"][step])
        for i, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
            geometry_errors[i] = max(geometry_errors[i], difference[:, lo:hi].max(initial=0))
        previous = actual
        native_states.append(actual)
    if not np.all(errors <= 1e-10) or not np.all(geometry_errors <= 1e-10):
        raise AssertionError(f"{name}: G1 state / geometry errors: {errors}, {geometry_errors}")
    artifact = folder/f"{name}-native.npz"
    np.savez_compressed(artifact, states=np.stack(native_states))
    return dict(name=name, scene=str(scene), scene_sha256=digest(scene), environments=16,
                steps=64, reset_count=int(trace["reset_mask"].sum()),
                contact_steps=int(np.count_nonzero(trace["contact_counts"])),
                maximum_contacts=int(trace["contact_counts"].max()),
                maximum_qpos_error=float(errors[0]), maximum_qvel_error=float(errors[1]),
                maximum_time_error=float(errors[2]), euler_damping=bool(program.arguments[-1]),
                maximum_kinematic_errors=dict(zip(program.fields, geometry_errors.tolist(), strict=True)),
                fixtures_sha256=digest(fixture), native_states_sha256=digest(artifact), passed=True)


def main():
    import mujoco
    import torch
    import ttnn

    if mujoco.__version__ != "3.3.2":
        raise ValueError("The comparison requires MuJoCo 3.3.2")
    folder = DATA/"g1-euler-kinematics-v1"
    folder.mkdir()
    report_path = folder/"audit.json"
    report = dict(passed=False, mujoco_version=mujoco.__version__, scenes=[],
                  complete_npu_physics=False, cpu_fixture_forward_dynamics=True,
                  scope="On-device Euler damping, persistent state integration, and kinematics compared to independent original C. Contact generation, dynamics and constraints are C fixture inputs.",
                  sources_sha256={str(p):digest(p) for p in (
                      Path(__file__), ROOT/"tt_isaac/kernels/mujoco_g1_euler_kinematics_reader.cpp",
                      ROOT/"tt_isaac/kernels/mujoco_precision_integrator.hpp",
                      ROOT/"tt_isaac/kernels/mujoco_precision_kinematics.hpp",
                      ROOT/"tt_isaac/kernels/mujoco_precision_implicit.hpp",
                      ROOT/"tt_isaac/kernels/mujoco_batch_state_reset_reader.cpp")})
    write_json(report_path, report)
    torch.set_num_threads(1)
    with device_lock_path().open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
        try:
            for scene in g1_scenes():
                result = audit_scene(device, *scene, folder)
                report["scenes"].append(result)
                print(result, flush=True)
                write_json(report_path, report)
        finally:
            ttnn.close_mesh_device(device)
    report.update(passed=True, checked_at=now())
    write_json(report_path, report)


if __name__ == "__main__":
    main()
