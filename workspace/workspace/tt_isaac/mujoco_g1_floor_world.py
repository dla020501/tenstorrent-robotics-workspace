"""Replay G1 controls on device with an independent MuJoCo C comparison."""

import fcntl
from itertools import combinations
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from .decplm_parameter_world import digest
from .mujoco_g1_euler_kinematics import G1EulerKinematics, g1_scenes
from .mujoco_g1_ground import floor_candidates
from .mujoco_g1_smooth import smooth_metadata
from .storage import DATA, ROOT, device_lock_path, now, read_json, write_json


def constraint_metadata(model):
    import mujoco

    if (model.opt.cone != mujoco.mjtCone.mjCONE_PYRAMIDAL
            or model.opt.solver != mujoco.mjtSolver.mjSOL_NEWTON
            or model.opt.noslip_iterations or model.neq or model.nflex
            or any(np.any(getattr(model, key) != value) for key, value in (
                ("geom_condim", 3), ("pair_dim", 3), ("geom_priority", 0),
                ("geom_solref", model.geom_solref[0]), ("geom_solimp", model.geom_solimp[0]),
                ("geom_friction", model.geom_friction[0])))):
        raise ValueError("This floor candidate requires the original G1 pyramid constraints")
    dofs = np.c_[model.dof_frictionloss, model.dof_invweight0, model.dof_solref, model.dof_solimp]
    joints = np.c_[model.jnt_range, model.jnt_margin, model.jnt_solref, model.jnt_solimp]
    explicit = {int(g2): index for index, (g1, g2) in enumerate(
        zip(model.pair_geom1, model.pair_geom2, strict=True)
    ) if g1 == 0}
    integer = model.jnt_limited.tolist()
    shapes = []
    candidates = floor_candidates(model)
    for geom, capsule, margin in candidates:
        body = int(model.geom_bodyid[geom])
        moving = body
        while moving and not model.body_dofnum[moving]:
            moving = model.body_parentid[moving]
        if not moving:
            raise ValueError("Expected only moving G1 shapes in the floor collision set")
        last_dof = model.body_dofadr[moving] + model.body_dofnum[moving] - 1
        integer.extend((geom, body, last_dof, int(capsule)))
        if geom in explicit:
            pair = explicit[geom]
            normal_ref, impedance = model.pair_solref[pair], model.pair_solimp[pair]
            sliding = model.pair_friction[pair, :2]
            gap = model.pair_gap[pair]
        else:
            normal_ref, impedance = model.geom_solref[geom], model.geom_solimp[geom]
            sliding = np.repeat(model.geom_friction[geom, 0], 2)
            gap = max(model.geom_gap[0], model.geom_gap[geom])
        if sliding[0] != sliding[1]:
            raise ValueError("Expected the original G1 isotropic sliding friction")
        shapes.extend((margin, margin-gap, *sliding, sum(model.body_invweight0[[0, body], 0]),
                       *normal_ref, *impedance, *model.geom_size[geom, :2]))
    integer.extend(model.geom_bodyid)
    real = np.r_[model.opt.impratio, dofs.ravel(), joints.ravel(), shapes, model.geom_friction[0, 0],
                 model.geom_solref[0], model.geom_solimp[0], model.body_invweight0[:, 0]]
    solver_parameters = np.r_[dofs[:, 2:].ravel(), joints[:, 3:].ravel()]
    params = np.r_[solver_parameters, np.asarray(shapes).reshape(-1, 14)[:, 5:12].ravel()].reshape(-1, 7)
    if np.any(params[:, :2] <= 0) or not np.isin(params[:, -1], (1., 2.)).all():
        raise ValueError("Only the original G1 positive reference parameters and impedance powers are supported")
    ints = np.asarray(integer, dtype="int32")
    return (len(candidates),
            np.pad(real, (0, 1536-real.size)).view("uint32").reshape(3, 1024),
            np.pad(ints, (0, 1024-ints.size)).view("uint32").reshape(1, 1024))


def mesh_metadata(model):
    import mujoco

    eligible = np.flatnonzero((model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
                              & ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
    if not eligible.size:
        return None
    if (model.npair or model.nexclude or model.opt.enableflags or model.opt.disableflags
            or not 1 <= model.opt.ccd_iterations <= 100
            or np.any(model.geom_margin[eligible]) or np.any(model.geom_gap[eligible])):
        raise ValueError("Expected the original ASAP single-contact GJK/EPA settings")

    weld = model.body_weldid[model.geom_bodyid]
    parent = model.body_weldid[model.body_parentid[weld]]
    pairs = []
    for left, right in combinations(eligible, 2):
        if weld[left] == weld[right] or weld[left] == parent[right] or weld[right] == parent[left]:
            continue
        if not ((model.geom_contype[left] & model.geom_conaffinity[right])
                or (model.geom_contype[right] & model.geom_conaffinity[left])):
            continue
        pairs.append((left, right))

    assets, descriptors = [], {}
    next_page = 0
    max_pages = 0
    for mesh in np.unique(model.geom_dataid[eligible]):
        start, vertices = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        words = model.mesh_vert[start:start+vertices].ravel().view("uint32")
        graph_start = model.mesh_graphadr[mesh]
        graph_index = -1
        if graph_start >= 0:
            hull_vertices = model.mesh_graph[graph_start]
            edge_start = graph_start+2+2*hull_vertices
            last = edge_start + max(model.mesh_graph[graph_start+2:graph_start+2+hull_vertices])
            graph_end = last + np.flatnonzero(model.mesh_graph[last:] < 0)[0]+1
            graph_index = words.size
            words = np.r_[words, model.mesh_graph[graph_start:graph_end].view("uint32")]
        pages = (words.size+1023)//1024
        descriptors[mesh] = [next_page, pages, vertices, graph_index]
        assets.append(np.pad(words, (0, pages*1024-words.size)).reshape(pages, 1024))
        next_page += pages
        max_pages = max(max_pages, pages)
    # A 4096-byte NoC page contains 1024 words; round the second mesh's
    # base to a multiple of 3 pages so its float3 vertex indices stay integral.
    max_pages = (max_pages+2)//3*3
    entries = np.array([[left, right, *descriptors[model.geom_dataid[left]], *descriptors[model.geom_dataid[right]]]
                        for left, right in pairs], dtype="int32").ravel()
    bounds = np.r_[model.geom_aabb.ravel(), model.opt.ccd_tolerance]
    if entries.size > 3072 or bounds.size > 1024 or max_pages > 110:
        raise ValueError("ASAP geometry exceeds the mesh kernel's scratch layout")
    return (len(pairs), max_pages,
            np.pad(entries, (0,3072-entries.size)).view("uint32").reshape(3,1024),
            np.pad(bounds, (0,1024-bounds.size)).view("uint32").reshape(2,1024),
            np.concatenate(assets))


def compare_mesh_contacts(cpu, model, before, native):
    import mujoco

    if np.any(native[:, 0] != 0.):
        raise AssertionError(f"Native mesh collision failed: {native[:, 0]}")
    errors = np.zeros(3)
    for lane, position in enumerate(before):
        cpu.qpos[:] = position[:model.nq]
        mujoco.mj_kinematics(model, cpu)
        mujoco.mj_comPos(model, cpu)
        mujoco.mj_collision(model, cpu)
        expected = sorted([np.r_[contact.geom, contact.dist, contact.pos, contact.frame]
                           for contact in cpu.contact
                           if np.all(model.geom_type[contact.geom] == mujoco.mjtGeom.mjGEOM_MESH)],
                          key=lambda contact: tuple(contact[:2]))
        n = int(native[lane, 1])
        actual = native[lane, 3:3+15*n].reshape(-1, 15)
        if len(expected) != len(actual):
            raise AssertionError(f"Mesh contact count mismatch in lane {lane}: CPU {len(expected)}, NPU {n}")
        if n:
            wanted = np.asarray(expected)
            np.testing.assert_array_equal(actual[:, :2], wanted[:, :2])
            error = abs(actual - wanted)
            errors = np.maximum(errors, [error[:, 2].max(), error[:, 3:6].max(), error[:, 6:].max()])
    return errors


def audit_scene(device, name, model, reference, folder):
    import mujoco
    import ttnn
    from .generated_runtime import device_only

    program = G1EulerKinematics(device, model, reference["initial"])
    metadata = [program.upload(x) for x in smooth_metadata(model)]
    count, real, ints = constraint_metadata(model)
    metadata.extend((program.upload(real), program.upload(ints)))
    result = program.upload(np.zeros((16, 1024), dtype="uint32"))
    mesh_result = program.upload(np.zeros((16, 1024), dtype="uint32"))
    mesh = mesh_metadata(model)
    if mesh is not None:
        pairs, mesh_pages, *mesh_buffers = mesh
        mesh_tensors = [program.upload(buffer) for buffer in mesh_buffers]
        mesh_arguments = [[model.ngeom, pairs, mesh_pages, model.opt.ccd_iterations]]*16
    cpu = mujoco.MjData(model)
    mesh_errors = np.zeros(3)
    tests = 0
    native = []
    diagnostics = []
    first_disagreement = None
    for step, actions in enumerate(reference["controls"]):
        mask = reference["reset_mask"][step]
        before = (native[-1] if native else reference["initial"]).copy()
        if mask.any():
            program.reset(reference["reset_states"][step], mask)
            before[mask] = reference["reset_states"][step, mask]
        controls = program.upload(np.pad(actions, ((0, 0), (0, 3))).view("uint32"))
        arguments = [[model.ngeom, count, int(step == 0 or reset), int(mesh is not None)] for reset in mask]
        with device_only(SimpleNamespace(execute_cpu_hoisted_function=None)):
            if mesh is not None:
                program.launch([program.state, program.real, program.integer, *mesh_tensors, mesh_result],
                               "mujoco_g1_mesh_reader.cpp", mesh_arguments, 48+2*mesh_pages)
            program.launch([program.state, controls, program.real, program.integer, *metadata, mesh_result, result],
                           "mujoco_g1_floor_world_reader.cpp", arguments, 42)
        values = ttnn.to_torch(result).numpy().view("float64")[:, :75].copy()
        state = ttnn.to_torch(program.state).numpy().view("float64").copy()
        if mesh is not None:
            raw_mesh = ttnn.to_torch(mesh_result).numpy().view("float64")
            tests += int(raw_mesh[:, 2].sum())
            mesh_errors = np.maximum(mesh_errors, compare_mesh_contacts(cpu, model, before, raw_mesh))
        native.append(state)
        diagnostics.append(values)
        disagree = np.flatnonzero(values[:, 70] != reference["contact_counts"][step])
        if disagree.size and first_disagreement is None:
            lane = int(disagree[0])
            first_disagreement = dict(step=step+1, lane=lane, npu=int(values[lane, 70]),
                                      cpu=int(reference["contact_counts"][step, lane]))
        if np.any(values[:, 71] < 0) or not np.isfinite(state).all():
            break
        if step in (0, 7, 15, 31, 63):
            error = abs(state-reference["states"][step])
            print(name, step+1, "qpos", error[:, :36].max(), "qvel", error[:, 36:71].max(),
                  "iterations", values[:, 71].max(), flush=True)
    native = np.stack(native)
    diagnostics = np.stack(diagnostics)
    steps = len(native)
    artifact = folder/f"{name}-native.npz"
    np.savez_compressed(artifact, states=native, diagnostics=diagnostics)
    delta = abs(native - reference["states"][:steps])
    force = abs(diagnostics[..., 35:70] - reference["dynamics"][:steps, :, 70:105])
    position, velocity, elapsed = (float(delta[..., part].max()) for part in (
        slice(0, 36), slice(36, 71), slice(71, 72)
    ))
    statuses = diagnostics[..., 71]
    passed = bool(steps == 64 and np.all(statuses >= 0) and first_disagreement is None
                  and position < 1e-4 and velocity < 1e-3 and elapsed < 1e-12
                  and np.all(mesh_errors < 1e-10) and (mesh is None or np.any(diagnostics[..., 74])))
    return dict(name=name, passed=passed, batch_size=16, evaluated_steps=steps,
                maximum_qpos_error=position, maximum_qvel_error=velocity, maximum_time_error=elapsed,
                max_constraint_force_error=float(force.max()), max_solver_iterations=int(statuses.max()),
                min_solver_status=int(statuses.min()), first_contact_count_disagreement=first_disagreement,
                mesh_candidate_pairs=pairs if mesh is not None else 0, mesh_narrowphase_tests=tests,
                mesh_contacts=int(diagnostics[..., 74].sum()),
                mesh_max_errors=dict(zip(("distance", "position", "frame"), mesh_errors.tolist(), strict=True)),
                native_trajectory_sha256=digest(artifact))


def main():
    import mujoco
    import ttnn
    import torch

    if mujoco.__version__ != "3.3.2":
        raise ValueError("The independent comparison requires MuJoCo 3.3.2")
    audits = sorted(DATA.glob("g1-smooth-euler-v1-*/audit.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    source = next(path for path in audits if read_json(path).get("passed") is True)
    prior = read_json(source)
    folder = Path(tempfile.mkdtemp(prefix="g1-mesh-world-v2-", dir=DATA))
    print(f"G1 floor-world audit: {folder}", flush=True)
    files = [Path(__file__), ROOT/"tt_isaac/mujoco_g1_euler_kinematics.py",
             ROOT/"tt_isaac/mujoco_g1_smooth.py", ROOT/"tt_isaac/mujoco_g1_ground.py",
             *[ROOT/"tt_isaac/kernels"/name for name in (
                 "mujoco_g1_floor_world_reader.cpp", "mujoco_g1_floor_constraints.hpp",
                 "mujoco_g1_mesh_reader.cpp", "mujoco_nativeccd_device_api.cpp",
                 "mujoco_nativeccd_device_port.hpp", "mujoco_nativeccd_types.hpp",
                 "mujoco_nativeccd_definitions.hpp", "mujoco_cbox_support.hpp",
                 "mujoco_g1_constraint_solve.hpp", "mujoco_g1_smooth_port.hpp",
                 "mujoco_precision_kinematics.hpp", "mujoco_precision_implicit.hpp",
                 "mujoco_precision_integrator.hpp", "mujoco_batch_state_reset_reader.cpp")]]
    report = dict(passed=False, scenes=[], source_audit=str(source), source_audit_sha256=digest(source),
                  comparison={"max_qpos":1e-4, "max_qvel":1e-3, "max_time":1e-12,
                              "same_contact_counts":True},
                  physics_cpu_fallback=False, full_collision_support=False,
                  sources_sha256={str(p):digest(p) for p in files},
                  scope="On-device G1 dynamics and pyramidal constraint solve from controls and resets. NPU collision supports plane-sphere, plane-capsule and single-contact mesh-mesh. The host MuJoCo C comparison never feeds physics intermediates to the chip. Other collision types are outside the audited path.")
    path = folder/"audit.json"
    write_json(path, report)
    torch.set_num_threads(1)
    with device_lock_path().open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
        try:
            for name, _, model, *_ in reversed(list(g1_scenes())):
                file = source.parent/f"{name}-reference.npz"
                proof = next(item for item in prior["scenes"] if item["name"] == name)
                if digest(file) != proof["fixtures_sha256"]:
                    raise ValueError("Independent C reference changed")
                with np.load(file) as reference:
                    result = audit_scene(device, name, model, {key: reference[key] for key in (
                        "initial", "controls", "reset_mask", "reset_states", "states", "contact_counts",
                        "dynamics")}, folder)
                print(result, flush=True)
                report["scenes"].append(result)
                write_json(path, report)
        finally:
            ttnn.close_mesh_device(device)
    report.update(passed=all(scene["passed"] for scene in report["scenes"]), checked_at=now())
    write_json(path, report)


if __name__ == "__main__":
    main()
