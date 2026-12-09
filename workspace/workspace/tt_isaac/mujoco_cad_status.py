"""Read CPU continuation coverage and plane/mesh feature preparation honestly."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def local_closed(folder,hashes,names):
    return bool(set(hashes)==set(names) and closed({str(folder/name):sha for name,sha in hashes.items()}))


def status(data):
    root=Path(data)/'source_nominal/decplm/mujoco-adaptive';folder=root/'cad-coverage-v1'
    r=read_json(folder/'reference.json',{});a=read_json(folder/'audit.json',{})
    coverage=bool(r.get('passed') and r.get('physics_steps')==256 and len(r.get('trajectories',[]))==4
        and closed(r.get('sources_sha256')) and closed(r.get('recorded_sources_sha256'))
        and local_closed(folder,r.get('outputs_sha256',{}),{'continuations.npz'})
        and a.get('passed') and a.get('reference_sha256')==digest(folder/'reference.json')
        and a.get('auditor_sha256')==digest(ROOT/'tt_isaac/mujoco_cad_coverage_audit.py')
        and a.get('physics_steps')==256 and a.get('trajectories')==4 and a.get('original_pairs')==2402 and a.get('original_groups')==185
        and a.get('all_cpu_states_exact') and a.get('all_pair_and_group_flags_exact')
        and a.get('missing_solver_groups')==r.get('missing_solver_groups'))
    cov=dict(verified=coverage,physics_steps=r.get('physics_steps',0),trajectories=len(r.get('trajectories',[])),
        missing_solver_groups=a.get('missing_solver_groups') if coverage else None,
        current_native_capability_covers_continuations=bool(coverage and not a.get('missing_solver_groups')),
        native_verified=False,task_success=False,
        scope='Independent CPU held-control continuations from actual full-scene CAD states; capability evidence, not original-policy native execution')
    folder=root/'cplanemesh-v1';r=read_json(folder/'reference.json',{});a=read_json(folder/'audit.json',{});c=read_json(folder/'device-contract.json',{})
    cases=r.get('cases',[])
    cpu=bool(r.get('passed') and r.get('pairs')==46 and len(r.get('groups',[]))==12 and len(cases)==3640
        and {row.get('case') for row in cases}==set(range(3640)) and r.get('original_contact_capacity')==3 and r.get('original_slot_capacity')==4
        and r.get('warning_cases')==0 and all(row.get('passed') and row.get('expected_contacts') in range(4)
            and row.get('contacts')==[row.get('expected_contacts')]*2 for row in cases)
        and closed(r.get('sources_sha256')) and closed(r.get('recorded_sources_sha256')) and closed(r.get('oracle_sources_sha256'))
        and local_closed(folder,r.get('outputs_sha256',{}),{'all-cases.npz','geometry.npz','direct.so','cached.so','oracle.so','oracle.c','upstream-engine-collision-convex.c'})
        and a.get('passed') and a.get('reference_sha256')==digest(folder/'reference.json')
        and a.get('auditor_sha256')==digest(ROOT/'tt_isaac/mujoco_cplanemesh_audit.py')
        and a.get('cases')==3640 and a.get('pairs')==46 and a.get('groups')==r.get('groups')
        and a.get('all_raw_vertices_preserved') and a.get('original_indices_and_graphs_exact') and a.get('packet_abi_replayed')
        and a.get('contact_counts')==[0,1,2,3] and set(a.get('group_maximum_contacts',{}))==set(r.get('groups',[]))
        and all(v==3 for v in a.get('group_maximum_contacts',{}).values()))
    compiled=bool(cpu and c.get('passed') and c.get('reference_sha256')==digest(folder/'reference.json')
        and c.get('audit_sha256')==digest(folder/'audit.json') and closed(c.get('sources_sha256')) and closed(c.get('header_dependencies_sha256'))
        and c.get('compiler_sha256')==digest('/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++')
        and local_closed(folder,c.get('outputs_sha256',{}),{'geometry-bh.o','geometry-bh.d','geometry-bh.su','compile.log'})
        and 0<c.get('all_emitted_frame_sum_bytes',0)<=6144
        and sum(row.get('bytes',0) for row in c.get('frames',[]))==c.get('all_emitted_frame_sum_bytes')
        and all(row.get('kind')=='static' for row in c.get('frames',[]))
        and c.get('transformation',{}).get('contact_buffer_offset',0)+c.get('transformation',{}).get('contact_buffer_bytes',0)
            <=c.get('transformation',{}).get('stats_offset',0))
    plane=dict(cpu_verified=cpu,cross_compile_verified=compiled,cases=len(cases),pairs=r.get('pairs',0),groups=r.get('groups',[]),
        maximum_error=a.get('maximum_error') if cpu else None,contact_capacity=3,slot_capacity=4,
        static_stack_bytes=c.get('all_emitted_frame_sum_bytes') if compiled else None,
        state='prepared' if compiled else r.get('state','pending'),error=r.get('error'),
        native_verified=False,connected_physics_verified=False,speedup_verified=False,task_success=False,
        scope='Original plane/mesh traversal and all3contacts; CPU, geometry build and packed device proof tracked separately; continuous full solver integration pending')
    from .mujoco_cad_extended_status import detector,allrows
    plane['device']=detector(root/'cplanemesh-v1',True);plane['native_verified']=plane['device']['native_verified']
    from .mujoco_cad_scene_status import status as geometry_status
    from .mujoco_cad_connected_status import status as connected_status
    if (root/'cad-connected-v6/contract.json').is_file():
        connected=connected_status(root/'cad-connected-v6');connected['previous_attempt']=connected_status(root/'cad-connected-v5')
    elif (root/'cad-connected-v5/contract.json').is_file():
        connected=connected_status(root/'cad-connected-v5');connected['previous_attempt']=connected_status(root/'cad-connected-v4')
    elif (root/'cad-connected-v4/contract.json').is_file():
        connected=connected_status(root/'cad-connected-v4');connected['previous_attempt']=connected_status(root/'cad-connected-v3')
    elif (root/'cad-connected-v3/contract.json').is_file():
        connected=connected_status(root/'cad-connected-v3');connected['previous_attempt']=connected_status(root/'cad-connected-v2')
    else:
        connected=connected_status(root/'cad-connected-v2') if (root/'cad-connected-v2/contract.json').is_file() else connected_status(root/'cad-connected-v1')
        connected['previous_attempt']=connected_status(root/'cad-connected-v1')
    from .mujoco_cad_legacy_status import status as legacy_status
    from .mujoco_cad_precision_status import status as precision_status
    from .mujoco_precision_integrator_status import status as integrator_status
    from .mujoco_precision_kinematics_status import status as kinematics_status
    from .mujoco_precision_implicit_status import status as implicit_status
    from .mujoco_cad_timing_status import status as timing_status
    from .mujoco_active_rows_status import status as active_status
    from .mujoco_active_rows_connected_status import status as active_connected_status
    from .mujoco_active_rows_timing_status import status as active_timing_status
    from .mujoco_active_rows_profile_status import status as active_profile_status
    from .mujoco_preconstraint_status import status as preconstraint_status
    from .mujoco_preconstraint_connected_status_v2 import status as pre_connected_status
    from .mujoco_preconstraint_timing_status import status as pre_timing_status
    from .mujoco_newton_split_status import status as split_status
    from .mujoco_newton_split_connected_status import status as split_connected_status
    from .mujoco_newton_split_timing_status import status as split_timing_status
    from .mujoco_broadphase_fused_status import status as fused_broadphase_status
    from .mujoco_broadphase_fused_connected_status import status as fused_broadphase_connected_status
    from .mujoco_broadphase_fused_timing_status import status as fused_timing_status
    from .mujoco_broadphase_fused_profile_status import status as fused_profile_status
    from .mujoco_ground_newton_split_status import status as ground_split_status
    from .mujoco_ground_newton_split_connected_status import status as ground_split_connected_status
    from .mujoco_preconstraint_gather_timing_status import status as gather_timing_status
    from .mujoco_preconstraint_gather_status import status as gather_status
    from .mujoco_preconstraint_gather_connected_status import status as gather_connected_status
    from .mujoco_acceleration_split_status import status as acceleration_status
    from .mujoco_acceleration_split_connected_status import status as acceleration_connected_status
    from .mujoco_acceleration_split_timing_status import status as acceleration_timing_status
    from .mujoco_batch_physics_status import status as batch_physics_status
    from .mujoco_batch_newton_status import status as batch_newton_status
    from .mujoco_batch_contact_solver_status import status as batch_pipeline_status
    from .mujoco_batch_fallback_status import status as batch_fallback_status
    from .mujoco_batch_kinematics_status import status as batch_kinematics_status
    from .mujoco_batch_integrator_status import status as batch_integrator_status
    from .mujoco_batch_broadphase_status import status as batch_broadphase_status
    from .mujoco_batch_cad_status import status as batch_cad_status
    from .mujoco_batch_legacy_status import status as batch_legacy_status
    from .mujoco_batch_sphere_status import status as batch_sphere_status
    from .mujoco_batch_collision_status import status as batch_collision_status
    from .mujoco_batch_collision_solver_status import status as batch_collision_solver_status
    from .mujoco_batch_implicit_status import status as batch_implicit_status
    from .mujoco_batch_world_status import status as batch_world_status
    from .mujoco_batch_extra_status import status as batch_extra_status
    from .mujoco_batch_world_performance_status import status as batch_performance_status
    from .mujoco_fp64_crb_status import status as fp64_crb_status
    from .mujoco_sparse_newton_status import status as sparse_newton_status
    from .mujoco_affine_newton_status import status as affine_newton_status
    from .mujoco_fp64_newton_status import status as fp64_newton_status
    from .mujoco_batch16_expanded_status import status as batch16_expanded_status
    from .mujoco_batch16_status import status as batch16_status
    from .mujoco_batch16_dynamics_status import status as batch16_dynamics_status
    from .mujoco_batch_outer_dot_status import status as outer_dot_status
    from .mujoco_batch_constraint_exact_status import status as constraint_exact_status
    from .mujoco_batch_parallel_direction_status import status as parallel_direction_status
    from .mujoco_batch_collision_parallel_status import status as collision_parallel_status
    from .mujoco_batch_articulated_exact_status import status as articulated_exact_status
    from .mujoco_batch_exact_linear_status import status as exact_linear_status
    from .mujoco_batch_force_only_status import status as force_only_status
    from .mujoco_sfpu_status import status as sfpu_status
    from .mujoco_batch_sfpu_search_status import status as sfpu_search_status
    from .mujoco_compensated_matmul_status import status as matrix_precision_status
    from .mujoco_batch_reduce_status import status as batch_reduce_status
    from .mujoco_batch_opt2_status import status as batch_opt2_status
    from .mujoco_batch_fused_status import status as batch_fused_status
    baseline_fp64=fp64_crb_status(root)
    return dict(affine_newton=affine_newton_status(root,baseline_fp64),sparse_newton=sparse_newton_status(root,baseline_fp64),fp64_crb=baseline_fp64,fp64_newton=fp64_newton_status(root),batch16_expanded=batch16_expanded_status(root),batch16=batch16_status(root),batch16_dynamics=batch16_dynamics_status(root),outer_dot=outer_dot_status(root),constraint_exact=constraint_exact_status(root),parallel_direction=parallel_direction_status(root),collision_parallel=collision_parallel_status(root),articulated_exact=articulated_exact_status(root),exact_linear=exact_linear_status(root),force_only=force_only_status(root),sfpu_reduction=sfpu_status(root),sfpu_search=sfpu_search_status(root),matrix_precision=matrix_precision_status(root),batch_reduce=batch_reduce_status(root),batch_opt2=batch_opt2_status(root),batch_fused=batch_fused_status(root),batch_performance=batch_performance_status(root),batch_extra_contacts=batch_extra_status(root),batch_world=batch_world_status(root),batch_implicit=batch_implicit_status(root),batch_collision_solver=batch_collision_solver_status(root),batch_collision=batch_collision_status(root),batch_sphere=batch_sphere_status(root),batch_legacy=batch_legacy_status(root),batch_cad=batch_cad_status(root),batch_broadphase=batch_broadphase_status(root),batch_integrator=batch_integrator_status(root),batch_kinematics=batch_kinematics_status(root),batch_fallback=batch_fallback_status(root),batch_pipeline=batch_pipeline_status(root),batch_newton=batch_newton_status(root),batch_physics=batch_physics_status(root),coverage=cov,plane_mesh=plane,additional=detector(root/'cad-additional-v1'),allrows=allrows(root),
        extended_geometry=geometry_status(root/'cad-extended-scene-v1'),legacy_geometry=legacy_status(root/'cad-legacy-scene-v1'),connected=connected,
        precision_reference=precision_status(root/'cad-precision-reference-v1'),
        precision_integrator=integrator_status(root/'precision-integrator-v1'),
        precision_kinematics=kinematics_status(root/'precision-kinematics-v1'),
        precision_implicit=implicit_status(root/'precision-implicit-v1'),
        timing=timing_status(root/'cad-timing-v1'),
        split_acceleration=acceleration_status(root/'acceleration-split-v1'),
        acceleration_connected=acceleration_connected_status(root/'acceleration-split-connected-v1'),
        acceleration_timing=acceleration_timing_status(root/'acceleration-split-timing-v1'),
        selected_gather_timing=gather_timing_status(root/'preconstraint-gather-timing-v1'),
        selected_gather=gather_status(root/'preconstraint-gather-v1'),
        selected_gather_connected=gather_connected_status(root/'preconstraint-gather-connected-v1'),
        ground_split=ground_split_status(root/'ground-newton-split-v1'),
        ground_split_connected=ground_split_connected_status(root/'ground-newton-split-connected-v1'),
        fused_timing=fused_timing_status(root/'broadphase-fused-timing-v1'),
        fused_profile=fused_profile_status(root/'broadphase-fused-timing-v1'),
        fused_broadphase=fused_broadphase_status(root.parent/'mujoco-broadphase/fused-v1'),
        fused_broadphase_connected=fused_broadphase_connected_status(root/'broadphase-fused-connected-v1'),
        newton_split=split_status(root/'newton-split-v1'),
        split_connected=split_connected_status(root/'newton-split-connected-v1'),
        split_timing=split_timing_status(root/'newton-split-timing-v1'),
        preconstraint=preconstraint_status(root/'preconstraint-v1'),
        pre_connected=pre_connected_status(root/'preconstraint-connected-v2'),
        pre_timing=pre_timing_status(root/'preconstraint-timing-v1'),
        active_rows=active_status(root/'active-rows-v1'),
        active_connected=active_connected_status(root/'active-rows-connected-v1'),
        active_timing=active_timing_status(root/'active-rows-timing-v1'),
        active_profile=active_profile_status(root/'active-rows-timing-v1'),
        full_task_verified=False,task_success=False)
