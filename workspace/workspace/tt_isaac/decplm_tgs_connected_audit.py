"""Combine same-input source checks and an independently evolving trajectory.

Intermediate forces must be compared at identical inputs. A separate C shadow
owns its state throughout eight steps and retains the original pose/velocity
tolerances. Neither reference calculation feeds any NPU state or solver input.
"""
from pathlib import Path

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def run():
    from .decplm_tgs_world import checked_native
    checked_native()
    directory=DATA/'decplm/tgs-island/connected'
    native=read_json(directory/'native.json',{});same=read_json(directory/'same-state-validation.json',{})
    trajectory=read_json(directory/'force-diagnostic.json',{})
    template=Path(__file__).with_name('decplm_tgs_connected.py')
    same_source=Path(__file__).with_name('decplm_tgs_same_state_audit.py')
    trajectory_source=Path(__file__).with_name('decplm_tgs_force_diagnostic.py')
    if not (native.get('state')=='native_recorded' and len(native.get('steps',[]))==8
            and native.get('recorder_sha256')==digest(template)
            and native.get('runtime_sha256')==digest(Path(__file__).with_name('decplm_tgs_world.py'))
            and native.get('runtime',{}).get('tgs_runtime',{}).get('physical_steps')==8
            and native['runtime']['tgs_runtime']['position_substeps']==32
            and all(n>0 for n in native['runtime']['tgs_runtime']['program_calls'].values())):
        raise ValueError('Require the complete current continuous native original-scene recording')
    if not (same.get('passed') and same.get('independent_native_frame_replay_verified')
            and len(same.get('steps',[]))==8 and same.get('audit_source_sha256')==digest(same_source)
            and same.get('original_template_source_sha256')==digest(template)
            and trajectory.get('state')=='diagnostic_recorded'
            and trajectory.get('free_running_state_comparison_verified') and len(trajectory.get('steps',[]))==8
            and trajectory.get('diagnostic_source_sha256')==digest(trajectory_source)
            and trajectory.get('original_audit_source_sha256')==digest(template)):
        raise ValueError('Require strict same-input C++ frames and original free-running state assertions for all eight steps')
    native_sha=digest(directory/'native.json')
    if any(r.get('native_report_sha256')!=native_sha for r in (same,trajectory)):
        raise ValueError('The two source comparisons do not cover the same actual native trajectory')
    outputs={}
    for step in native['steps']:
        name=step['file']
        if Path(name).name!=name or digest(directory/name)!=step['output_sha256']:
            raise ValueError('Actual continuous native physical output changed')
        if same.get('outputs_sha256',{}).get(name)!=step['output_sha256']:
            raise ValueError('Source frame comparison did not seal actual native output')
        outputs[name]=step['output_sha256']
    path=directory/'validation.json';previous=read_json(path,{})
    if previous.get('passed'):raise FileExistsError('Preserve completed continuous native validation')
    if previous:
        write_json(directory/'validation-original-shadow-forces.json',previous)
    inputs=[directory/'same-state-validation.json',directory/'force-diagnostic.json',template,same_source,trajectory_source]
    report=dict(state='checked',passed=True,checked_at=now(),
        continuous_native_original_scene_physics_verified=True,same_input_source_frames_verified=True,
        free_running_source_trajectory_verified=True,task_success=False,tgs_task_runtime_verified=False,
        complete_physx_tgs_verified=False,strict_all_joint_speed_bounds_verified=False,
        original_isaac_parameter_binding_verified=False,speculative_witness_completeness_verified=False,
        audit_source_sha256=digest(__file__),original_template_source_sha256=digest(template),
        native_report_sha256=native_sha,outputs_sha256=outputs,
        audit_inputs_sha256={str(p):digest(p) for p in inputs},steps=same['steps'],
        free_running_steps=trajectory['steps'],
        original_intermediate_shadow_force_gate_passed=False,
        between_trajectory_force_errors=trajectory['force_records'],
        scope='Eight continuously integrated original native scene frames: all original C++ force/control/mass/pose checks at identical actual inputs, plus separately evolving C state with unchanged pose/velocity and momentum tolerances; shared native witnesses, no SDK collision equivalence')
    write_json(path,report)
    return report


if __name__=='__main__':run()
