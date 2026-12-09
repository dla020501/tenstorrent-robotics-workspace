"""Evidence for the actual decPLM target; never infer task success from compilation."""
from pathlib import Path

from .storage import DATA, ROOT, read_json
from .decplm_jobs import recent_rollouts,read_training,read_training_repair,read_native_learner_followthrough,read_parameter_validation_owners

CURRENT_LOGS=['runtime-logical-metal.log','logical-v4-g27-metal.log',
              'compact-g27-reference.log','compact-g27-export.log','compact-g27-metal.log',
              'source-world-v4-metal.log','resume-20-diagnostic.log']
CURRENT_LOGS+=['source-broadphase-axis-export.log','source-broadphase-axis-metal.log',
               'source-g27-select-v5-metal.log','source-world-v5-metal.log']
CURRENT_LOGS+=['source-box-box-contact-entry-reference.log','source-box-box-contact-entry-metal.log',
               'source-g27-contact-entry-reference.log','source-g27-contact-entry-metal.log',
               'compact-g27-all-rows-metal.log']
CURRENT_LOGS+=['all-program-replay-probe.log','all-program-replay-kinematic-probe.log',
               'all-program-replay-kinematic-retained-probe.log','contact-replay-116-reference.log',
               'contact-replay-116-native.log','source-broadphase-retained-metal.log',
               'source-world-v6-metal.log','source-box-box-unique-reference.log',
               'source-box-box-unique-export.log','source-box-box-unique-metal.log','source-world-unique-v6-metal.log']
CURRENT_LOGS+=['source-g26-hull-reference.log','source-g26-hull-export.log','source-g26-hull-metal.log',
               'source-g27-hull-reference.log','source-g27-hull-export.log','source-g27-hull-metal.log',
               'source-g137-hull-reference.log','source-g137-hull-export.log',
               'source-g137-hull-metal-v7-transpose.log','compact-g26-metal.log','source-world-g26-v6-metal.log']
CURRENT_LOGS += [f'source-{group}-hull-unique-{mode}.log'
                 for group in ('g15','g16','g17','g18','g19','g21','g26','g27','g137') for mode in ('reference','export','run')]
CURRENT_LOGS += ['compact-hull-unique-reference.log','compact-hull-unique-export.log',
                 'compact-hull-unique-metal.log','source-world-hull-unique-v7-metal.log',
                 'source-g137-centroid-audit.log','source-world-hull-unique-eager-broadphase-metal.log']
CURRENT_LOGS += ['compact-g19-hull-reference.log','compact-g19-hull-export.log',
                 'compact-g19-hull-metal.log','source-world-g19-hull-metal.log',
                 'source-g19-actual-state-reference.log','source-g19-actual-state-metal.log',
                 'contact-replay-116-box-depth-probe.log']
CURRENT_LOGS += ['source-g21-actual-state-reference.log','compact-full-candidate-hull-reference.log',
                 'compact-full-candidate-hull-export.log','compact-full-candidate-hull-metal.log',
                 'source-world-full-candidate-hull-metal.log','source-world-full-candidate-hull-1g-metal.log',
                 'original-runner-contract-tests.log']
CURRENT_LOGS += ['source-g25-actual-state-reference.log','source-g25-hull-unique-export.log',
                 'source-g25-hull-unique-run.log','compact-g25-hull-reference.log','compact-g25-hull-export.log',
                 'compact-g25-hull-metal.log','fixed-assembly-actual-metal.log','source-world-fixed-assembly-metal.log',
                 'original-runner-native-reset-02.log','rsl-and-http-contract-tests.log']
CURRENT_LOGS += [f'source-{group}-hull-family-{mode}.log' for group in ('g20','g22','g23')
                 for mode in ('reference','export','run')]
CURRENT_LOGS += [f'source-g24-actual-{mode}.log' for mode in ('reference','export','run')]
CURRENT_LOGS += ['compact-box-mesh-family-reference.log','compact-box-mesh-family-export.log',
                 'compact-box-mesh-family-metal.log','compact-box-mesh-family-diagnostic.log',
                 'compact-box-family-lifetime-v8.log','compact-box-family-lifetime-v8-repeated.log',
                 'compact-box-family-flat-dot-export.log','compact-box-family-flat-dot-metal.log',
                 'fixed-assembly-box-family-v8-metal.log','source-world-box-family-v8-metal.log',
                 'flat-dot-lifetime-math-tests.log','lifetime-rsl-http-tests.log']
CURRENT_LOGS += ['chunk-reference.log','chunk-export.log','chunk-native.log','effective-actuator-audit.log']
CURRENT_LOGS += ['chunk-pair-ids-reference.log','chunk-whole-tie-diagnostic.log','chunk-dashboard-tests.log']
CURRENT_LOGS += ['broadphase-flat2d-reference.log','broadphase-flat2d-export.log','broadphase-flat2d-native.log',
                'pipeline-flat2d-export.log','implicit-flat2d-export.log','implicit-flat2d-native.log',
                'world-flat2d-native.log','all-program-flat2d-replay.log','flat2d-contract-tests.log']
CURRENT_LOGS += [f'pipeline-flat2d-case{case}.log' for case in range(3)]
CURRENT_LOGS += ['source-dynamics-reference.log','true-payload-height-tests.log']
CURRENT_LOGS += ['velocity-limit-tests.log','velocity-limit-reference.log','velocity-limit-export.log',
                'velocity-limit-native.log','velocity-contract-tests.log','world-speedlimits-native.log']
CURRENT_LOGS += ['source-g107-speed-actual-reference.log','source-g107-speed-export.log','source-g107-speed-native.log',
                'compact-g107-speed-reference.log','compact-g107-speed-export.log','compact-g107-speed-native.log',
                'assembly-g107-speed-native.log','world-g107-speed-native.log']
CURRENT_LOGS += ['failure-135-native.log','failure-135-reference.log']
CURRENT_LOGS += ['contact-parameters-source-audit.log']
CURRENT_LOGS += ['physx-nominal-reference-01.log']
CURRENT_LOGS += ['physx-state-128.log','physx-state-133.log','physx-state-134.log',
                'failure-v2-135-native.log','implicit-drive-effective-audit-v2.log',
                'coupled-drive-reference.log','coupled-drive-primal-reference.log',
                'coupled-drive-export.log','coupled-drive-run.log']
CURRENT_LOGS += ['coupled-drive-connected-record.log','coupled-drive-connected-compare.log',
                 'coupled-drive-world-trace-persistent.log']
CURRENT_LOGS += ['learner-observation-fixture-01.log','learner-observation-ppo-reference-01.log',
                 'coupled-followthrough.log','coupled-original-training-01.log',
                 'coupled-actual-ppo-reference.log','coupled-actual-ppo-export.log','coupled-actual-ppo-native.log']
CURRENT_LOGS += ['learner-observation-ppo-split-reference.log','learner-update-loop-contract-tests.log',
                 'native-learner-adapter-contract-tests.log','native-learner-gate-and-loop-tests.log',
                 'physx-coupled-state-510.log','physx-coupled-state-511.log']
CURRENT_LOGS += ['native-learner-followthrough.log','connected-native-learner-training.log','connected-native-learner-audit.log']
CURRENT_LOGS += ['dynamic-policy-fixtures.log','dynamic-policy-reference.log','dynamic-policy-export.log',
                 'dynamic-policy-native.log','learned-policy-contract-tests.log','learned-policy-followthrough.log']
CURRENT_LOGS += ['source-g138-reference.log','source-g138-export.log','source-g138-actual-reference.log',
                 'source-g138-actual-native.log','g138-integration-driver.log']
CURRENT_LOGS += [f'g138-{step}.log' for step in ('compact-reference','compact-export','compact-native',
                 'coupled-reference','coupled-export','coupled-native','fixed-assembly','connected-record','connected-compare','loaded-trace')]
CURRENT_LOGS += ['parameter-core-reference.log','parameter-core-reference-v2.log','parameter-core-reference-sealed.log',
                 'parameter-core-distinct-scenes-reference.log','parameter-core-followthrough.log']
CURRENT_LOGS += [f'parameter-core-{stage}-batch{batch}.log' for stage in ('export','native') for batch in (1,4)]
CURRENT_LOGS += ['parameter-mechanics-reference.log','parameter-mechanics-reference-sealed.log',
                 'parameter-contacts-reference.log','parameter-contacts-reference-v2.log',
                 'parameter-contacts-reference-sealed.log','parameter-operators-followthrough.log']
CURRENT_LOGS += [f'parameter-operator-{component}-{stage}.log' for component in ('contacts','mechanics') for stage in ('export','run')]
CURRENT_LOGS += ['parameter-connected-native.log','parameter-connected-compare.log']
CURRENT_LOGS += ['parameter-mutable-native-training.log','parameter-mutable-native-learner-audit.log']
CURRENT_LOGS += ['wrenches-reference.log','wrenches-scheduler-audit.log','wrenches-export.log','wrenches-native.log',
                 'wrenches-connected-native.log','wrenches-connected-compare.log',
                 'wrenches-evaluation-followthrough.log','wrenches-evaluation-boundaries.log']
CURRENT_LOGS += ['materials-reference.log','materials-reference-sealed.log','materials-export.log','materials-native.log','materials-followthrough.log',
                 'wrenches-live-first-event-audit.log','wrenches-live-two-events-audit.log','wrenches-live-task-window.log']
CURRENT_LOGS += ['tgs-patches-reference.log','tgs-patches-tensor-reference.log','tgs-patches-export.log',
                 'tgs-patches-native.log','tgs-patches-followthrough.log']
CURRENT_LOGS += ['tgs-rows-reference.log','tgs-rows-export.log','tgs-rows-native.log','tgs-rows-followthrough.log',
                 'tgs-patches-static-slice-reference.log','wrenches-live-three-events-audit.log','wrenches-live-task-window-current.log']
CURRENT_LOGS += ['tgs-island-reference.log','tgs-island-export.log','tgs-island-native.log','tgs-island-followthrough.log']
CURRENT_LOGS += ['tgs-connected-record.log','tgs-connected-compare.log','tgs-connected-followthrough.log']
CURRENT_LOGS += [f'tgs-connected-{group}-{mode}.log' for group in ('g4','g113','g33') for mode in ('reference','export','run')]
CURRENT_LOGS += [f'tgs-g33-selected-{mode}.log' for mode in ('reference','export','run','followthrough')]
CURRENT_LOGS += ['tgs-g33-large-repeat-native.log']
CURRENT_LOGS += [f'manifold-v2-{group}-{mode}.log' for group in
                ('g0','g14','g15','g16','g17','g18','g19','g20','g21','g22','g23','g24','g25','g26','g27','g107','g137')
                for mode in ('reference','export','run')]
CURRENT_LOGS += ['newton-delta-actual-reference.log','newton-delta-actual-reference-v2.log',
                'manifold-v2-compact-reference.log','manifold-v2-compact-export.log','manifold-v2-compact-run.log',
                'manifold-v2-newton-native.log','manifold-v2-assembly-native.log',
                'manifold-v2-world-speedlimits-native.log','manifold-v2-world-native.log']


def verified_nominal_runs(rollouts):
    """Only a stopped, independently audited original native task earns credit."""
    from .decplm_task_metrics import SUCCESS_CONTRACT
    from .jax_coupled_drive import POLICY
    verified=[]
    for job in rollouts:
        audit=job.get('trajectory_audit',{})
        if (job.get('state') in {'finished','terminated'} and job.get('task_success') is True
            and job.get('physics_backend')=='native-ttnn' and job.get('policy_backend')=='native-ttnn'
            and job.get('physics_cpu_fallback') is False and job.get('model_profile')=='source_nominal'
            and job.get('robots')==2 and job.get('actuators')==36
            and job.get('success_contract')==SUCCESS_CONTRACT
            and audit.get('passed') is True and audit.get('task_success') is True
            and audit.get('source_run')==job.get('id') and audit.get('controls')==job.get('controls')
            and audit.get('success_contract')==SUCCESS_CONTRACT
            and audit.get('physics_contract',{}).get('implicit_drive')==POLICY):
            verified.append(job['id'])
    return verified


def sdk_binding_summary(source):
    value=read_json(source/'tgs-sdk-bindings/reference.json')
    if value is None:return None
    bodies=value.get('bodies',[])
    payload=next((body for body in bodies if body['path']=='/World/Payload'),{})
    offsets=[shape['contact_offset'] for body in bodies if body['path']!='/World/Payload' for shape in body['shapes']]
    encoded=value.get('sdk_version',{}).get('physx_encoded',0)
    return dict(state=value['state'],passed=value.get('passed',False),
        sdk_version=value.get('sdk_version'),physx_headers=f'{encoded>>24}.{(encoded>>16)&255}.{(encoded>>8)&255}',
        dynamic_bodies=len(bodies),collision_shapes=value.get('native_model_mapping',{}).get('collision_shapes'),
        payload={key:payload.get(key) for key in ('position_iterations','velocity_iterations','angular_damping','max_depenetration_velocity')},
        robot_contact_offset_min=min(offsets) if offsets else None,robot_contact_offset_max=max(offsets) if offsets else None,
        time_steps_per_second=value.get('scene',{}).get('time_steps_per_second'),
        auto_contact_offset_formula_passed=value.get('auto_contact_offset_formula',{}).get('passed',False),
        native_parameter_integration_verified=False,original_isaac_parameter_binding_verified=False)


def status():
    directory=DATA/'decplm'
    source=DATA/'source_nominal'/'decplm'
    followed_training=read_json(source/'coupled-followthrough.json',{}).get('training_id','runner-coupled-startup-01')
    probes=[]
    for path in sorted(directory.glob('mjx-*.json')):
        value=read_json(path,{})
        probes.append({'id':path.stem,**value})
    log_names=['pipeline-export.log','pipeline-metal.log','dynamics-metal.log','kinematics-metal.log',
               'contact-plane-sphere-metal.log','contact-box-box-export.log','contact-box-box-metal.log',
               'contact-g0-metal.log','contact-solver-export.log','contact-solver-metal.log',
               'constraints-export.log','constraints-metal.log','newton-reference.log','newton-export.log','newton-metal.log',
               'implicit-export.log','implicit-metal.log','world-metal.log','source-world-metal.log',
               'source-controller-export.log','source-high-export.log','source-low-export.log','source-g29-export.log']
    available=[directory/name for name in log_names+CURRENT_LOGS if (directory/name).is_file()]
    current_log=max(available,key=lambda p:p.stat().st_mtime).name if available else 'component-kinematics-tt.log'
    components=[{'id':p.stem,**read_json(p,{})} for p in sorted(directory.glob('component-*.json')) if 'attempt' not in p.stem]
    contact_groups=[c for c in components if c.get('runtime') and c.get('geometry_pairs') is not None and c.get('passed')]
    collision_contract=read_json(directory/'collision-contract.json',{})
    unique_groups={}
    for component in contact_groups:
        identifier=component.get('group_id')
        if identifier is None:
            alias={'plane-sphere':[0,2],'box-box':[6,6]}.get(component['group'])
            matches=[g for g in collision_contract.get('groups',[]) if g['types']==alias]
            identifier=matches[0]['id'] if len(matches)==1 else component['group']
        unique_groups[identifier]=component
    dynamics=[read_json(directory/name,{}) for name in ('component-pipeline-metal.json',
               'component-pipeline-case1-metal.json','component-pipeline-case2-metal.json')]
    dynamics_verified=all(c.get('passed') and not c.get('isolated_stage') for c in dynamics)
    source_components=[{'id':p.stem,'model_variant':'source_nominal',**read_json(p,{})}
                       for p in sorted(source.glob('component-*.json'))]
    contact_replays=[]
    for path in sorted(source.glob('contact-replay/*/native.json')):
        reference=read_json(path.parent/'reference.json',{})
        contact_replays.append({'source_run':reference.get('source_run'),'control':reference.get('control'),
                                **read_json(path,{})})
    rollouts=recent_rollouts(DATA)
    verified=verified_nominal_runs(rollouts)
    parameters=source/'parameterized-core'
    parameter_owners={value['component']:value for value in read_parameter_validation_owners(DATA)}
    parameter_follow=parameter_owners.get('core')
    from .mujoco_performance_status import experiments,variant,dense_broadphase
    from .mujoco_task_status import adapter
    from .mujoco_cbox_status import status as cbox_status
    from .mujoco_cbox_scene_status import status as cbox_scene_status
    from .mujoco_g29_status import status as g29_status
    from .mujoco_g29_task_status import adapter as g29_adapter
    from .mujoco_box_task_status import adapter as box_adapter
    from .mujoco_mesh_status import status as mesh_status
    performance=experiments(DATA);ground=variant(DATA,ground=True);g29=g29_status(DATA);meshes=mesh_status(DATA)
    return {'target':'Decentralized-Pinch-Lift-Move','task_success':bool(verified),
            'development_priority':'mujoco-npu-acceleration',
            'isaac_compatibility_compiler_deferred':True,
            'mujoco_performance':performance,
            'mujoco_task_adapter':adapter(DATA,performance,ground),
            'mujoco_cbox_port':cbox_status(DATA),
            'mujoco_cbox_scene':cbox_scene_status(DATA),
            'mujoco_g29':g29,
            'mujoco_mesh':meshes,
            'mujoco_g29_task_adapter':g29_adapter(DATA,meshes),
            'mujoco_box_task_adapter':box_adapter(DATA,meshes),
            'mujoco_adaptive_variant':variant(DATA),
            'mujoco_ground_variant':ground,
            'mujoco_dense_broadphase':dense_broadphase(DATA),
            'verified_nominal_task_runs':verified,
            'task_success_scope':'Audited nominal evaluation only; randomized training and Isaac Kit/PhysX equivalence remain incomplete',
            'execution_topology':{'chip_ids':[0],'mesh_shape':[1,1],'distributed_physics':False,'utilization_measured':False},
            'full_npu_task_ready':False,'isaac_kit_running':False,
            'source_project_exists':(ROOT/'Decentralized-Pinch-Lift-Move').is_dir(),
            'contract':read_json(directory/'contract.json'),
            'model_adapter':read_json(directory/'model-adapter.json'),
            'preview':read_json(directory/'preview.json'),
            'current_log':current_log,
            'pipeline':read_json(directory/'component-pipeline-metal.json'),
            'contact_solver_fixture':read_json(directory/'component-newton-metal.json'),
            'source_model_audit':read_json(directory/'source-model-audit.json'),
            'connected_world':read_json(source/'component-world-metal.json'),
            'connected_world_trace':read_json(source/'component-world-trace-metal.json'),
            'connected_world_compact_trace':read_json(source/'component-world-compact-trace-metal.json'),
            'original_policy_reference':read_json(source/'original-policy-c-reference.json'),
            'original_training_contract':read_json(source/'original-training-contract-audit.json'),
            'original_training_runs':[read_training(p.parent) for p in sorted(source.glob('training/*/status.json'),
                                       key=lambda path:path.stat().st_mtime,reverse=True)[:10]],
            'rollouts':rollouts,
            'source_profile':{'model_adapter':read_json(source/'model-adapter.json'),
                              'parameterized_core':{'reference':read_json(parameters/'reference.json'),
                                  'batch1':read_json(parameters/'batch1/native.json'),
                                  'batch4':read_json(parameters/'batch4/native.json'),
                                  'followthrough':parameter_follow,'full_randomized_training_ready':False},
                              'parameterized_contacts':{'reference':read_json(source/'parameterized-contacts/reference.json'),
                                  'native':read_json(source/'parameterized-contacts/native.json')},
                              'parameterized_mechanics':{'reference':read_json(source/'parameterized-mechanics/reference.json'),
                                  'native':read_json(source/'parameterized-mechanics/native.json')},
                              'parameterized_operators_followthrough':parameter_owners.get('operators'),
                              'parameterized_connected':{'native':parameter_owners.get('connected'),
                                  'validation':read_json(source/'parameterized-connected/validation.json')},
                              'parameterized_training_followthrough':parameter_owners.get('training'),
                              'materials':{'reference':read_json(source/'materials/reference.json'),
                                  'native':read_json(source/'materials/native.json'),
                                  'followthrough':parameter_owners.get('materials'),
                                  'material_task_runtime_verified':False,'complete_physx_tgs_verified':False},
                              'friction_patches':{'reference':read_json(source/'tgs-contact/reference.json'),
                                  'tensor_reference':read_json(source/'tgs-contact/tensor-reference.json'),
                                  'native':read_json(source/'tgs-contact/native.json'),
                                  'followthrough':parameter_owners.get('patches'),
                                  'patch_task_runtime_verified':False,'complete_physx_tgs_verified':False},
                              'tgs_rows':{'reference':read_json(source/'tgs-rows/reference.json'),
                                  'native':read_json(source/'tgs-rows/native.json'),
                                  'followthrough':parameter_owners.get('tgs_rows'),
                                  'tgs_task_runtime_verified':False,'complete_physx_tgs_verified':False},
                              'tgs_island':{'reference':read_json(source/'tgs-island/reference.json'),
                                  'native':read_json(source/'tgs-island/native.json'),
                                  'followthrough':parameter_owners.get('tgs_island'),
                                  'connected_followthrough':parameter_owners.get('tgs_connected'),
                                  'connected_native':read_json(source/'tgs-island/connected/native.json'),
                                  'connected_validation':read_json(source/'tgs-island/connected/validation.json'),
                                  'expanded_geometry':read_json(source/'tgs-island/expanded-geometry.json'),
                                  'task_followthrough':parameter_owners.get('tgs_task'),
                                  'collision_diagnostic':parameter_owners.get('tgs_g33'),
                                  'collision_variants':[read_json(path) for path in sorted(source.glob('component-contact-*-compact-metal.json'))],
                                  'compact_edge_cpu_equivalence':read_json(source/'tgs-island/compact-edge-cpu-equivalence.json'),
                                  'source_authoring':read_json(source/'tgs-source-bindings/authoring.json'),
                                  'schema_defaults':read_json(source/'tgs-source-bindings/documented-defaults.json'),
                                  'iteration_plan':read_json(source/'tgs-iteration-plan/reference.json'),
                                  'variable_frame':read_json(source/'tgs-variable-frame/reference.json'),
                                  'variable_preflight':read_json(source/'tgs-variable-frame/preflight.json'),
                                  'variable_native':read_json(source/'tgs-variable-frame/native.json'),
                                  'variable_followthrough':parameter_owners.get('tgs_variable'),
                                  'sdk_bindings':sdk_binding_summary(source),
                                  'sdk_profile':{'reference':read_json(source/'tgs-sdk-profile/reference.json'),
                                      'preflight':read_json(source/'tgs-sdk-profile/preflight.json'),
                                      'native':read_json(source/'tgs-sdk-profile/native.json'),
                                      'followthrough':parameter_owners.get('tgs_sdk')},
                                  'tgs_task_runtime_verified':False,'complete_physx_tgs_verified':False},
                              'interval_wrenches':{'reference':read_json(source/'interval-wrenches/reference.json'),
                                  'native':read_json(source/'interval-wrenches/native.json'),
                                  'scheduler':read_json(source/'interval-wrenches/scheduler-audit.json'),
                                  'connected_native':parameter_owners.get('wrenches'),
                                  'connected_validation':read_json(source/'interval-wrenches/connected/validation.json'),
                                  'evaluation_followthrough':read_json(source/'interval-wrenches/evaluation-followthrough.json')},
                              'broadphase':read_json(source/'broadphase'/'reference.json'),
                              'candidate_replay':read_json(source/'broadphase/all-program-replay-kinematic-retained-probe.json'),
                              'candidate_integrated_regression':read_json(source/'broadphase/integrated-mesh-trace-regression.json'),
                              'contact_manifold':read_json(source/'contact-manifold-audit.json'),
                              'convex_geometry':read_json(source/'convex-geometry-audit.json'),
                              'convex_geometry_c_check':read_json(source/'geometry-audit/g137-centroid.json'),
                              'fixed_assembly':read_json(source/'component-fixed-assembly-metal.json'),
                              'matrix_vector_reduction':read_json(source/'matrix-vector-reduction-diagnostic.json'),
                              'pair_culling_opportunity':read_json(source/'pair-culling-opportunity.json'),
                              'chunk_reference':read_json(source/'chunks/8/reference.json'),
                              'chunk_native':read_json(source/'chunks/8/native.json'),
                              'chunk_whole_group_diagnostic':read_json(source/'chunks/8/whole-group-tie-diagnostic.json'),
                              'effective_actuators':read_json(source/'effective-actuator-audit.json'),
                              'contact_parameters':read_json(source/'source-contact-parameters-audit.json'),
                              'cpu_physx_reference':read_json(source/'reference/physx-nominal-compare-01/status.json'),
                              'late_contact_probe':[read_json(source/f'reference/physx-policy-c20d28a06f59491a-state-{c}/status.json')
                                                    for c in (510,511)],
                              'implicit_drive':{
                                  'effective_audit':read_json(source/'failure-probe/policy-e357b11e0015436e/effective-implicit-drive-audit.json'),
                                  'reference':read_json(source/'coupled-drive/reference.json'),
                                  'native':read_json(source/'coupled-drive/native.json'),
                                  'validation':read_json(source/'coupled-drive/validation.json'),
                                  'connected':read_json(source/'coupled-drive/connected/validation.json'),
                                  'world_trace':read_json(source/'coupled-drive/world-trace.json')},
                              'training_followthrough':read_json(source/'coupled-followthrough.json'),
                              'training_collision_repair':read_training_repair(DATA),
                              'native_learner_followthrough':read_native_learner_followthrough(DATA),
                              'dynamic_policy':{'reference':read_json(source/'dynamic-policy/reference.json'),
                                                'native':read_json(source/'dynamic-policy/native.json')},
                              'learned_policy_followthrough':read_json(source/'learned-policy-followthrough.json'),
                              'learner_tensors':{
                                  'observation_fixture':read_json(source/'learner-fixtures/native-observation-ppo-01/learner-capture/reference.json'),
                                  'actual_training_reference':read_json(source/'training'/followed_training/'learner-capture/reference.json'),
                                  'native':read_json(source/'training'/followed_training/'learner-capture/native.json')},
                              'velocity_limits':{'reference':read_json(source/'velocity-limits/reference.json'),
                                                 'native':read_json(source/'velocity-limits/native.json'),
                                                 'validation':read_json(source/'velocity-limits/validation.json'),
                                                 'connected':read_json(source/'component-world-compact-trace-flat2d-flat2d-speedlimits-metal.json')},
                              'payload_geometry_diagnostic':read_json(source/'payload-contact-geometry-diagnostic.json'),
                              'collision_repair':read_json(source/'g107-repair.json'),
                              'manifold_repair':read_json(source/'manifold-v2-repair.json'),
                              'manifold_integration':read_json(source/'manifold-v2-integration.json'),
                              'newton_repair':{
                                  'reference':read_json(source/'failure-probe/policy-8582c1620d3643aa/newton-delta/reference.json'),
                                  'native':read_json(source/'failure-probe/policy-8582c1620d3643aa/newton-delta/native.json')},
                              'termination_diagnostic':{
                                  'native':read_json(source/'failure-probe/policy-8582c1620d3643aa/native.json'),
                                  'reference':read_json(source/'failure-probe/policy-8582c1620d3643aa/reference.json')},
                              'flat2d':{'validation':read_json(source/'flat2d-validation.json'),
                                        'broadphase':read_json(source/'broadphase/flat2d/native.json'),
                                        'pipeline':[read_json(source/f'pipeline/flat2d/native-case{case}.json') for case in range(3)],
                                        'implicit':read_json(source/'implicit/flat2d/native.json'),
                                        'connected':read_json(source/'component-world-compact-trace-flat2d-flat2d-metal.json'),
                                        'replay':read_json(source/'broadphase/all-program-replay-kinematic-retained-flat2d-probe.json')},
                              'contact_solver_replays':contact_replays,
                              'components':source_components,
                              'reused_narrowphases':read_json(source/'reused-narrowphases.json')},
            'articulated_dynamics':{'passed':dynamics_verified,'verified_cases':sum(bool(c.get('passed')) for c in dynamics),
                  'contact_solve_included':False,'acceptance':'Independent C dynamics reference and relative force-balance residual < 1e-4'},
            'probes':probes,
            'components':components,
            'collision_contract':collision_contract,
            'contact_coverage':{'verified_shape_groups':len(unique_groups),
                                'total_shape_groups':collision_contract.get('total_shape_groups',185),
                                'verified_geometry_pairs':sum(c['geometry_pairs'] for c in unique_groups.values()),
                                'friction_solver_verified':False},
            'acceptance':['Go2+D1 robots ×2, 36 actuators, floating bases and payload',
                          'Real NPU articulated dynamics and contact/friction',
                          'Original upper/lower policies and observation/action contract',
                          'Measured pinch/lift/move; physical state and task success evidence'],
            'current_scope':'Complete nominal and learned mass/gain/interval-force evaluations verify pinch/lift/move, with late loss of holding. Native material, recurrent patch and TGS row operators pass their recorded gates. Integrated material/TGS task physics, complete batched training and Isaac fidelity remain under verification.'}


def read_log(name):
    names={'model-export.log','mjx-cpu-lower.log','mjx-cpu-lower-convex.log',
           'mjx-cpu-step-convex.log','mjx-tt-step-convex.log',
           'component-kinematics-tt.log','component-dynamics-tt.log','component-linalg-tt.log','math-probe.log'}
    names.update({'kinematics-metal.log','dynamics-metal.log','pipeline-export.log','pipeline-metal.log',
                  'contact-plane-sphere-metal.log','contact-box-box-export.log','contact-box-box-metal.log',
                  'contact-g0-metal.log','contact-solver-export.log','contact-solver-metal.log',
                  'constraints-export.log','constraints-metal.log','newton-reference.log','newton-export.log','newton-metal.log',
                  'implicit-export.log','implicit-metal.log','world-metal.log','source-world-metal.log',
                  'source-controller-export.log','source-high-export.log','source-low-export.log','source-g29-export.log'})
    names.update(CURRENT_LOGS)
    if name not in names:
        raise ValueError('Unknown diagnostic log')
    path=DATA/'decplm'/name
    if not path.is_file():return 'No log yet'
    with path.open('rb') as stream:
        stream.seek(max(0,path.stat().st_size-20000))
        return stream.read().decode(errors='replace')
