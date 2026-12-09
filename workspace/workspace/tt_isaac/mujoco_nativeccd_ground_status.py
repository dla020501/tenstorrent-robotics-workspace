"""Read expanded-ground optimization evidence without importing a device runtime."""
from pathlib import Path
from statistics import median
from .storage import read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def timing_status(base):
    v2=(base/'nativeccd-ground-timing-v2/contract.json').is_file();d=base/('nativeccd-ground-timing-v2' if v2 else 'nativeccd-ground-timing-v1')
    c=read_json(d/'contract.json',{});cr=read_json(d/'cpu.json',{});n=read_json(d/'native.json',{})
    current=bool(c.get('sources_sha256') and closed(c['sources_sha256']))
    cpu=bool(current and cr.get('passed') and (d/'contract.json').is_file() and cr.get('contract_sha256')==digest(d/'contract.json')
        and (d/'cpu-final.npz').is_file() and cr.get('output_sha256')==digest(d/'cpu-final.npz'))
    rows=n.get('trials',[])
    verified=bool(cpu and n.get('passed') and n.get('numerical_agreement_verified') and n.get('contract_sha256')==digest(d/'contract.json')
        and c.get('order')==['baseline','optimized','optimized','baseline','baseline','optimized'] and len(rows)==6
        and {r.get('sequence') for r in rows}==set(range(6)))
    if verified:
        for row in rows:
            name=row.get('file','');p=d/name;mode=c['order'][row['sequence']];storage='full' if mode=='baseline' else 'ground'
            verified=bool(verified and row.get('mode')==mode and row.get('seconds',0)>0 and Path(name).name==name and p.is_file()
                and digest(p)==row.get('output_sha256') and len(row.get('steps',[]))==32
                and all(r.get('contact_storage')==storage and r.get('constraint_rows')==(24984 if storage=='full' else 246) for r in row['steps'])
                and any('g5' in r.get('active_groups',[]) for r in row['steps'])
                and 0<=row.get('errors',{}).get('qpos',1)<c['qpos_absolute_bound'] and 0<=row.get('errors',{}).get('qvel',1)<c['qvel_absolute_bound'])
    values={}
    if verified:
        full=median([r['seconds'] for r in rows if r['mode']=='baseline']);ground=median([r['seconds'] for r in rows if r['mode']=='optimized'])
        cpu_seconds=median(cr['timing']['trial_seconds'])
        values=dict(full_step_seconds=full/32,ground_step_seconds=ground/32,cpu_step_seconds=cpu_seconds/32,
            npu_baseline_over_optimized=full/ground,cpu_seconds_over_npu_seconds=cpu_seconds/ground)
    return dict(source_current=current,cpu_verified=cpu,verified=verified,state=n.get('state','pending'),trials=len(rows),
        live=live(n,'tt_isaac.mujoco_nativeccd_ground_bench_v2' if v2 else 'tt_isaac.mujoco_nativeccd_ground_bench'),pid=n.get('pid'),error=n.get('error'),
        speedup_verified=bool(verified and values['cpu_seconds_over_npu_seconds']>1),task_success=False,**values)


def status(data):
    base=Path(data)/'source_nominal/decplm/mujoco-adaptive';previous=read_json(base/'nativeccd-ground-v1/native.json',{})
    tiled=(base/'nativeccd-ground-tiled-v1/reference.json').is_file()
    d=base/('nativeccd-ground-tiled-v1' if tiled else 'nativeccd-ground-v1')
    r=read_json(d/'reference.json',{});n=read_json(d/'native.json',{})
    cpu=bool(r.get('passed') and len(r.get('cases',[]))==8 and {v.get('case') for v in r['cases']}==set(range(8))
        and all(v.get('passed') and v.get('omitted_jacobian_and_target_exactly_zero') for v in r['cases'])
        and r.get('constraint_rows')==246 and r.get('full_constraint_rows')==37521 and r.get('all_rows_force_expansion_exact')
        and closed(r.get('sources_sha256')) and closed(r.get('recorded_sources_sha256'))
        and closed({str(d/k):v for k,v in r.get('fixtures_sha256',{}).items() if Path(k).name==k}))
    native=bool(cpu and n.get('passed') and closed(n.get('sources_sha256')) and n.get('all_rows_force_expansion_exact')
        and n.get('reference_sha256')==digest(d/'reference.json') and len(n.get('cases',[]))==8
        and {v.get('case') for v in n['cases']}==set(range(8)) and all(v.get('passed') for v in n['cases'])
        and closed({str(d/k):v for k,v in n.get('outputs_sha256',{}).items() if Path(k).name==k}))
    from .mujoco_nativeccd_status import connected_status
    connected=connected_status(base,native,'nativeccd-ground-connected-v1',14,'tt_isaac.mujoco_nativeccd_ground_connected')
    cd=base/'nativeccd-ground-connected-v1';cn=read_json(cd/'native.json',{});cc=read_json(cd/'contract.json',{})
    forced=cn.get('forced_switches',[])
    switching=bool(connected['verified'] and cn.get('forced_storage_switching_verified') and cc.get('forced_switch_steps')==16
        and len(forced)==16 and {r.get('index') for r in forced}==set(range(16)))
    if switching:
        for row in forced:
            name=row.get('output_file','');p=cd/name
            switching=bool(switching and row.get('passed') and row.get('storage')==('full' if row['index']%2 else 'ground')
                and row.get('all_original_broadphase_flags_exact') and row.get('expanded_force_observation_shape_exact')
                and Path(name).name==name and p.is_file() and digest(p)==row.get('output_sha256')
                and 0<=row.get('errors',{}).get('qpos',1)<cc['qpos_absolute_bound'] and 0<=row.get('errors',{}).get('qvel',1)<cc['qvel_absolute_bound'])
    component_live=live(n,'tt_isaac.mujoco_nativeccd_ground_tiled_device' if tiled else 'tt_isaac.mujoco_nativeccd_ground_device')
    timing=timing_status(base)
    return dict(cpu_verified=cpu,cpu_cases=len(r.get('cases',[])),native_verified=native,native_cases=len(n.get('cases',[])),
        state=timing['state'] if timing['live'] else connected['state'] if connected['live'] else n.get('state','awaiting-physical-validation' if cpu else r.get('state','pending')),error=n.get('error',r.get('error')),
        ground_constraint_rows=246,full_solver_rows=24984,full_observer_rows=37521,all_original_pairs_preserved=True,
        live=component_live or connected['live'] or timing['live'],pid=timing['pid'] if timing['live'] else connected['pid'] if connected['live'] else n.get('pid'),
        previous_attempt_error=previous.get('error'),
        connected=connected,timing=timing,forced_switches=len(forced),connected_switching_verified=switching,speedup_verified=timing['speedup_verified'],task_success=False,
        scope='Exact C contacts and full observer buffers; switching/short timing/original-policy episodes have separate evidence')
