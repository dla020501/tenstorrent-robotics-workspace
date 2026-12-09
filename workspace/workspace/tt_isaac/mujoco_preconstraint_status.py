"""Separate preconstraint component progress from live-world acceleration."""
from pathlib import Path
from .storage import read_json
from .mujoco_g29_status import closed


def worker_live(record,module):
    try:
        proc=Path('/proc')/str(int(record['pid']))
        args=(proc/'cmdline').read_bytes().split(b'\0')
        return (proc/'stat').read_text().split()[2]!='Z' and any(args[i:i+2]==[b'-m',module.encode()] for i in range(len(args)-1))
    except (KeyError,ValueError,TypeError,FileNotFoundError,ProcessLookupError):return False


def verified(record,folder,prefix):
    cases=record.get('cases',[])
    files=record.get('outputs_sha256',{})
    expected={f'{prefix}{i}.npz' for i in range(33)}
    return bool(record.get('passed') and record.get('state')=='checked'
        and [c.get('case') for c in cases]==list(range(33)) and all(c.get('passed') for c in cases)
        and record.get('sources_sha256') and closed(record['sources_sha256'])
        and set(files)==expected and closed({str(folder/n):v for n,v in files.items()}))


def pipeline_status(folder,module):
    folder=Path(folder);r=read_json(folder/'native.json',{});a=read_json(folder/'audit.json',{})
    boundary={'capacity-0','capacity-64','capacity-65','subnormal-signed-zero','nan','inf','negative-inf'}
    expected={f'case-{i}.npz' for i in range(33)}|{f'boundary-{n}.npz' for n in boundary}
    passed=bool(r.get('passed') and r.get('state')=='checked' and r.get('trace_allocation_tracking')
        and r.get('trace_replays')==33 and [c.get('case') for c in r.get('cases',[])]==list(range(33))
        and all(c.get('passed') for c in r.get('cases',[]))
        and {c.get('name') for c in r.get('boundary_cases',[]) if c.get('passed')}==boundary
        and r.get('sources_sha256') and closed(r['sources_sha256'])
        and set(r.get('outputs_sha256',{}))==expected
        and closed({str(folder/k):v for k,v in r.get('outputs_sha256',{}).items()})
        and a.get('passed') and [c.get('case') for c in a.get('cases',[])]==list(range(33))
        and all(c.get('passed') for c in a.get('cases',[])) and set(a.get('boundary_cases',[]))==boundary
        and (not module.endswith('pipeline_native') or r.get('solver_replays',0)>=33)
        and a.get('sources_sha256') and closed(a['sources_sha256']))
    live=worker_live(r,module)
    return dict(verified=passed,state=r.get('state','pending'),cases=len(r.get('cases',[])),
        live=live,pid=r.get('pid') if live else None,error=r.get('error'),
        trace_replays=r.get('trace_replays',0),solver_replays=r.get('solver_replays',0))


def status(folder):
    folder=Path(folder);r=read_json(folder/'reference.json',{});b=read_json(folder/'build.json',{});n=read_json(folder/'native.json',{})
    cpu=bool(verified(r,folder,'case-') and r.get('inputs_sha256') and closed(r['inputs_sha256']))
    native=bool(cpu and verified(n,folder,'native-case-'))
    activity=None;current=n or b or r
    for record,module,name in ((b,'tt_isaac.mujoco_preconstraint_device','export'),(n,'tt_isaac.mujoco_preconstraint_native','native')):
        if worker_live(record,module):activity=name;current=record
    selected_folder=folder.with_name('preconstraint-selected-v1')
    selected=read_json(selected_folder/'native.json',{});audit=read_json(selected_folder/'audit.json',{})
    boundary={'capacity-0','capacity-64','capacity-65','subnormal-signed-zero','nan','inf','negative-inf'}
    expected={f'case-{i}.npz' for i in range(33)}|{f'boundary-{n}.npz' for n in boundary}
    selected_verified=bool(native and selected.get('passed') and selected.get('state')=='checked'
        and [c.get('case') for c in selected.get('cases',[])]==list(range(33))
        and all(c.get('passed') for c in selected.get('cases',[]))
        and {c.get('name') for c in selected.get('boundary_cases',[]) if c.get('passed')}==boundary
        and selected.get('sources_sha256') and closed(selected['sources_sha256'])
        and set(selected.get('outputs_sha256',{}))==expected
        and closed({str(selected_folder/n):v for n,v in selected.get('outputs_sha256',{}).items()})
        and audit.get('passed') and audit.get('sources_sha256') and closed(audit['sources_sha256']))
    if selected and activity is None:current=selected
    if worker_live(selected,'tt_isaac.mujoco_preconstraint_selected_native'):
        activity='selected-native';current=selected
    traced=pipeline_status(folder.with_name('preconstraint-traced-v1'),'tt_isaac.mujoco_preconstraint_traced_native')
    pipeline=pipeline_status(folder.with_name('preconstraint-pipeline-v1'),'tt_isaac.mujoco_preconstraint_pipeline_native')
    for name,phase in [('trace',traced),('pipeline',pipeline)]:
        if phase['live']:activity=name;current=phase
    return dict(traced=traced,pipeline=pipeline,selected_native_verified=selected_verified,selected_cases=len(selected.get('cases',[])),selected_boundaries=len(selected.get('boundary_cases',[])),cpu_verified=cpu,native_verified=native,cpu_cases=len(r.get('cases',[])),native_cases=len(n.get('cases',[])),
        expected_cases=33,state=current.get('state','pending'),error=current.get('error'),
        live=activity is not None,activity=activity,pid=current.get('pid') if activity else None,
        device_selection_verified=selected_verified,full_physics_integration_verified=False,speedup_verified=False,
        scope='Zero-margin device selection and compact constraint component; world integration and speed pending')
