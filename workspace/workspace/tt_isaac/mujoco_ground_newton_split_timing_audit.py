"""Recompute timing summaries and replay all final states using original C."""
import math
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_performance import summary
from .mujoco_ground_newton_split_bench import directory,checked,ORDER


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent original C required')
    from .mujoco_newton_split_status import status as component_status
    if not component_status(DATA/'decplm/mujoco-adaptive/newton-split-v1')['native_verified']:
        raise ValueError('Current split Newton graphs and component proof required')
    from .mujoco_broadphase_fused_status import status as broadphase_status
    if not broadphase_status(DATA/'decplm/mujoco-broadphase/fused-v1')['native_verified']:
        raise ValueError('Current complete broadphase chip proof required')
    from .mujoco_ground_newton_split_status import status as ground_status
    if not ground_status(DATA/'decplm/mujoco-adaptive/ground-newton-split-v1')['native_verified']:
        raise ValueError('Current ground split Newton component proof required')
    c=checked();folder=directory();n=read_json(folder/'native.json',{});cr=read_json(folder/'cpu.json',{});path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve matched timing independent audit')
    if (not n.get('passed') or n.get('state')!='checked' or not n.get('numerical_agreement_verified')
        or n.get('physics_cpu_fallback') is not False or n.get('contract_sha256')!=digest(folder/'contract.json')
        or n.get('cpu_sha256')!=digest(folder/'cpu.json') or not cr.get('passed')
        or cr.get('contract_sha256')!=digest(folder/'contract.json') or len(n.get('trials',[]))!=6
        or [w.get('workload') for w in cr.get('workloads',[])]!=[w['name'] for w in c['workloads']]):
        raise ValueError('Complete matched native and independent CPU timings required')
    if n.get('runtime',{}).get('fused_broadphase',{}).get('trace_replays',0)<216:
        raise ValueError('Every warmup and measured step must replay fused broadphase')
    ground=n.get('runtime',{}).get('ground_split_newton',{})
    if ground.get('linear_replays',0)<108 or ground.get('linear_replays')!=ground.get('search_replays'):
        raise ValueError('Every ground step must execute actual split Newton traces')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
    report=dict(state='running',passed=False,trials=[],workloads=[],native_sha256=digest(folder/'native.json'),
        cpu_sha256=digest(folder/'cpu.json'),contract_sha256=digest(folder/'contract.json'),auditor_sha256=digest(__file__),
        task_success=False,physics_cpu_fallback=False)
    try:
        for wi,(workload,cpu_row) in enumerate(zip(c['workloads'],cr['workloads'],strict=True)):
            if not closed({str(folder/cpu_row['file']):cpu_row['output_sha256']}):raise ValueError('CPU final output changed')
            cpu_timing=summary(cpu_row['timing']['trial_seconds'],32)
            if cpu_timing!=cpu_row['timing'] or len(cpu_timing['trial_seconds'])!=3:raise ValueError('CPU summary differs from actual durations')
            with np.load(folder/workload['initial_file']) as a:initial={k:a[k].copy() for k in a.files}
            data=mujoco.MjData(model)
            for key in ('qpos','qvel','ctrl'):getattr(data,key)[:]=initial[key]
            for _ in range(36):mujoco.mj_step(model,data)
            with np.load(folder/cpu_row['file']) as a:
                for key in ('qpos','qvel'):np.testing.assert_array_equal(a[key],getattr(data,key))
            with np.load(workload['reference_file']) as a:
                for key in ('qpos','qvel'):np.testing.assert_array_equal(a[key][35],getattr(data,key))
            rows=n['trials'][wi*3:(wi+1)*3]
            for index,(mode,row) in enumerate(zip(ORDER,rows,strict=True)):
                if (row.get('workload')!=workload['name'] or row.get('sequence')!=index or row.get('mode')!=mode
                    or not row.get('passed') or not math.isfinite(row.get('seconds',math.inf)) or row['seconds']<=0
                    or Path(row['file']).name!=row['file'] or not closed({str(folder/row['file']):row['output_sha256']})):
                    raise ValueError('Every actual candidate trial/output/duration required')
                with np.load(folder/row['file']) as a:actual={k:a[k].copy() for k in a.files}
                errors={key:float(abs(actual[key]-getattr(data,key)).max()) for key in ('qpos','qvel')}
                if errors!=row['errors'] or any(errors[k]>=c[k+'_absolute_bound'] for k in errors):raise ValueError('Original C timed state bound failed')
                if actual['efc_force'].shape!=(37521,) or actual['contact.frame'].shape!=(12495,3,3) or not all(np.isfinite(v).all() for v in actual.values()):
                    raise ValueError('Complete finite original observer rows required')
                storage='ground' if workload['name']=='initial-ground' else 'full'
                row_count=246 if storage=='ground' else 37521
                if len(row['steps'])!=32 or any((s.get('contact_storage'),s.get('constraint_rows'))!=(storage,row_count) for s in row['steps']):
                    raise ValueError('Actual storage path differs from declared trial')
                expected_newton=228 if workload['name']=='actual-cad-g26' else row_count
                expected_kind='packed64' if expected_newton==228 else 'original'
                if any((step.get('newton_storage'),step.get('newton_constraint_rows'))!=(expected_kind,expected_newton) for step in row['steps']):
                    raise ValueError('Actual Newton path differs from declared trial')
                if workload['name']=='actual-cad-g26' and not any('g26' in s['active_groups'] for s in row['steps']):raise ValueError('Actual CAD contact must be exercised')
                report['trials'].append(dict(workload=workload['name'],sequence=index,mode=mode,passed=True,
                    errors=errors,file=row['file'],output_sha256=row['output_sha256']))
            native_timing=summary([r['seconds'] for r in rows],32)
            report['workloads'].append(dict(workload=workload['name'],native=native_timing,cpu=cpu_timing,
                cpu_seconds_over_npu_seconds=cpu_timing['median_seconds']/native_timing['median_seconds']))
        report.update(state='checked',passed=True,independent_c_verified=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('GROUND_SPLIT_CPU_NATIVE_TIMING_AUDIT',len(report['trials']),flush=True);return report


if __name__=='__main__':audit()
