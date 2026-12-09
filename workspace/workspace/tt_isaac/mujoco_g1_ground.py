"""Check G1 plane-sphere and plane-capsule contacts on the device."""

import fcntl
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from .decplm_parameter_world import digest
from .mujoco_g1_euler_kinematics import G1EulerKinematics, g1_scenes
from .storage import DATA, ROOT, device_lock_path, now, read_json, write_json


def floor_candidates(model):
    import mujoco

    types = mujoco.mjtGeom
    if (np.flatnonzero(model.geom_type == types.mjGEOM_PLANE).tolist() != [0]
            or model.geom_bodyid[0] != 0 or model.nexclude or model.opt.disableflags):
        raise ValueError("Expected the original G1 floor topology")
    explicit = {int(g2): margin for g1, g2, margin in zip(
        model.pair_geom1, model.pair_geom2, model.pair_margin, strict=True
    ) if g1 == 0}
    supported = [types.mjGEOM_SPHERE, types.mjGEOM_CAPSULE]
    candidates = []
    for geom in range(1, model.ngeom):
        enabled = ((model.geom_contype[0] & model.geom_conaffinity[geom])
                   or (model.geom_contype[geom] & model.geom_conaffinity[0])
                   or geom in explicit)
        if enabled and model.geom_type[geom] in supported and model.geom_bodyid[geom] != 0:
            margin = explicit.get(geom, max(model.geom_margin[0], model.geom_margin[geom]))
            candidates.append((geom, model.geom_type[geom] == types.mjGEOM_CAPSULE, margin))
    if not 0 < len(candidates)*28 <= 1024:
        raise ValueError("Unsupported floor candidate capacity")
    return candidates


def collision_audit(device, model, reference):
    import mujoco
    import ttnn

    from .generated_runtime import device_only

    candidates = floor_candidates(model)
    model_ids = np.array([(i, capsule) for i, capsule, _ in candidates], dtype="uint32")
    sizes = np.array([(model.geom_size[i, 0], model.geom_size[i, 1], margin)
                      for i, _, margin in candidates])
    program = G1EulerKinematics(device, model, reference["initial"])
    ids = program.upload(np.pad(model_ids.ravel(), (0, 1024-model_ids.size)).reshape(1, 1024))
    dimensions = program.upload(np.pad(sizes.ravel(), (0, 512-sizes.size)).view("uint32").reshape(1, 1024))
    result = program.upload(np.zeros((32, 1024), dtype="uint32"))
    offset = 1 + sum(program.sizes[:8])
    arguments = [[offset, model.ngeom, len(candidates)]]*16
    indices = {geom: i for i, (geom, _, _) in enumerate(candidates)}
    oracle = mujoco.MjData(model)
    contacts = 0
    uncovered = {}
    errors = np.zeros(3)
    for step, dynamics in enumerate(reference["dynamics"]):
        mask = reference["reset_mask"][step]
        if mask.any():
            program.reset(reference["reset_states"][step], mask)
        replay = program.upload_dynamics(dynamics)
        with device_only(SimpleNamespace(execute_cpu_hoisted_function=None)):
            program(replay)
            program.launch([program.output, dimensions, ids, result], "mujoco_g1_ground_reader.cpp",
                           arguments, 9)
        native = ttnn.to_torch(result).numpy().view("float64").reshape(16, -1)[:, :len(candidates)*28]
        native = native.reshape(16, len(candidates), 2, 14)
        expected = np.zeros_like(native)
        for lane, state in enumerate(reference["states"][step]):
            oracle.qpos[:] = state[:model.nq]
            mujoco.mj_kinematics(model, oracle)
            mujoco.mj_comPos(model, oracle)
            mujoco.mj_collision(model, oracle)
            count = np.zeros(len(candidates), dtype=int)
            for contact in oracle.contact:
                g1, g2 = map(int, contact.geom)
                if g1 == 0 and g2 in indices:
                    i = indices[g2]
                    expected[lane, i, count[i]] = np.r_[1, contact.dist, contact.pos, contact.frame]
                    count[i] += 1
                else:
                    pair = tuple(mujoco.mjtGeom(int(model.geom_type[g])).name for g in (g1, g2))
                    key = "/".join(pair).replace("mjGEOM_", "")
                    uncovered[key] = uncovered.get(key, 0) + 1
            contacts += int(count.sum())
        np.testing.assert_array_equal(native[..., 0], expected[..., 0], err_msg=f"step {step}: ground contacts")
        delta = abs(native-expected)
        errors = np.maximum(errors, [delta[..., 1].max(), delta[..., 2:5].max(), delta[..., 5:].max()])
    if contacts == 0 or not np.all(errors <= 1e-10):
        raise AssertionError(f"Ground contact comparison failed: {contacts} contacts, errors {errors}")
    return dict(passed=True, environments=16, steps=64, floor_candidates=len(candidates),
                contacts=contacts, uncovered_contact_counts=uncovered, maximum_distance_error=float(errors[0]),
                maximum_position_error=float(errors[1]), maximum_frame_error=float(errors[2]))


def main():
    import mujoco
    import torch
    import ttnn

    if mujoco.__version__ != "3.3.2":
        raise ValueError("The contact comparison requires MuJoCo 3.3.2")
    audits = sorted(DATA.glob("g1-smooth-euler-v1-*/audit.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    source = next(path for path in audits if read_json(path).get("passed") is True)
    prior = read_json(source)
    folder = Path(tempfile.mkdtemp(prefix="g1-ground-contact-v1-", dir=DATA))
    print(f"G1 ground audit output: {folder}", flush=True)
    path = folder/"audit.json"
    kernel = ROOT/"tt_isaac/kernels/mujoco_g1_ground_reader.cpp"
    report = dict(passed=False, scenes=[], source_audit=str(source), source_audit_sha256=digest(source),
                  sources_sha256={str(p):digest(p) for p in (Path(__file__), kernel)},
                  complete_npu_physics=False,
                  scope="On-device forward kinematics directly feeds the plane-sphere/capsule narrowphase. Contact filtering is limited to its model-derived floor candidates. Supplied C dynamics drive the replay. No constraint solve or other collision providers.")
    write_json(path, report)
    torch.set_num_threads(1)
    with device_lock_path().open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
        try:
            for name, _, model, *_ in g1_scenes():
                file = source.parent/f"{name}-reference.npz"
                proof = next(scene for scene in prior["scenes"] if scene["name"] == name)
                if digest(file) != proof["fixtures_sha256"]:
                    raise ValueError("G1 C trajectory fixtures changed")
                with np.load(file) as reference:
                    result = collision_audit(device, model, {key:reference[key] for key in (
                        "initial", "dynamics", "reset_mask", "reset_states", "states")})
                report["scenes"].append(dict(name=name, **result))
                print(name, result, flush=True)
                write_json(path, report)
        finally:
            ttnn.close_mesh_device(device)
    report.update(passed=True, checked_at=now())
    write_json(path, report)


if __name__ == "__main__":
    main()
