"""Read original-policy task provenance and process handles without NPU use."""
from pathlib import Path

from .storage import read_json
from .decplm_parameter_world import digest


def current_failure(data):
    root=Path(data)/'source_nominal/decplm';proof=root/'mujoco-adaptive/nativeccd-ground-connected-v1/contract.json'
    if not proof.is_file():return None
    sha=digest(proof)
    for path in sorted((root/'rollouts').glob('*/task-contract.json')):
        c=read_json(path,{})
        if c.get('backend')!='mujoco-box-task-v1' or c.get('inputs_sha256',{}).get(str(proof))!=sha:continue
        folder=path.parent
        for name in ('mujoco-task-audit.json','mujoco-prefix-audit.json'):
            a=read_json(folder/name,{})
            if a.get('state')=='checked' and a.get('passed') is False and a.get('counts',{}).get('physics',0)>0 \
                    and a.get('contract_sha256')==digest(path):
                return dict(id=folder.name,audit=name,controls=a.get('controls'),physics_failures=a['counts']['physics'],first_failures=a.get('first_failures',[]))
    return None


def adapter(data,proof):
    root=Path(data)/'source_nominal/decplm';policies=all(read_json(root/f'component-{p}-control-metal.json',{}).get('passed') for p in ('high','low','controller'))
    failure=current_failure(data)
    return dict(ready=bool(proof and proof.get('nativeccd_box',{}).get('ground_storage',{}).get('connected_switching_verified') and policies and failure is None),backend='mujoco-box-task-v1',
        current_physics_failure=failure,
        original_policy_controls=750,physics_batch_size=1,checkpoint_resume_supported=False,rendering='CPU rasterizer',
        physics_cpu_fallback=False,full_task_success_verified=False)


def live(pid,module,identifier):
    try:
        proc=Path('/proc')/str(int(pid));args=[v.decode() for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
        return (proc/'stat').read_text().split()[2]!='Z' and all(
            any(args[i:i+2]==list(pair) for i in range(len(args)-1)) for pair in [('-m',module),('--id',identifier)])
    except (FileNotFoundError,ProcessLookupError,TypeError,ValueError):return False


def read_run(path):
    path=Path(path);c=read_json(path/'task-contract.json',{})
    if c.get('backend')!='mujoco-box-task-v1':return None
    status=read_json(path/'status.json',{});supervisor=read_json(path/'mujoco-followthrough.json',{})
    current=bool(c.get('inputs_sha256')) and all(Path(p).is_file() and digest(p)==sha for p,sha in c['inputs_sha256'].items())
    audit=read_json(path/'mujoco-task-audit.json');verified=bool(current and audit and audit.get('passed')
        and audit.get('contract_sha256')==digest(path/'task-contract.json') and audit.get('controls')==status.get('controls')
        and audit.get('physics_steps')==status.get('controls',0)*4 and audit.get('same_input_dynamics_verified')
        and audit.get('original_policies_verified') and audit.get('original_controller_verified')
        and audit.get('all_original_broadphase_flags_exact') and audit.get('geometry_audit_passed'))
    if verified:
        for filename,key in [('record-manifest.json','manifest_sha256'),('cpu-physics-comparison.npz','comparison_sha256'),('trajectory-audit.json','geometry_audit_sha256')]:
            f=path/filename;verified=verified and f.is_file() and digest(f)==audit.get(key)
        manifest=read_json(path/'record-manifest.json',{})
        expected={'checkpoint.npz','states.npz','worker.log'}
        expected.update(f'policy-{i:05d}.npz' for i in range(1,status['controls']+1))
        expected.update(f'physics/step-{i:05d}.npz' for i in range(1,status['controls']*4+1))
        verified=verified and set(manifest)==expected
        for name,sha in manifest.items():
            f=path/name
            verified=verified and not Path(name).is_absolute() and '..' not in Path(name).parts and f.is_file() and digest(f)==sha
    prefix=read_json(path/'mujoco-prefix-audit.json');prefix_verified=False
    if prefix:
        prefix_verified=bool(current and prefix.get('passed') and prefix.get('prefix_only') and prefix.get('controls',0)<=status.get('controls',0)
            and prefix.get('contract_sha256')==digest(path/'task-contract.json')
            and prefix.get('auditor_sha256')==digest(Path(__file__).with_name('mujoco_box_task_prefix.py')))
        name=prefix.get('prefix_directory','');p=path/name
        prefix_verified=prefix_verified and not Path(name).is_absolute() and '..' not in Path(name).parts
        prefix_verified=prefix_verified and (p/'manifest.json').is_file() and digest(p/'manifest.json')==prefix.get('manifest_sha256')
        prefix_verified=prefix_verified and (p/'comparison.npz').is_file() and digest(p/'comparison.npz')==prefix.get('comparison_sha256')
        for name,sha in read_json(p/'manifest.json',{}).items():
            f=path/name;prefix_verified=prefix_verified and not Path(name).is_absolute() and '..' not in Path(name).parts and f.is_file() and digest(f)==sha
    diagnostics=[]
    for file in sorted((path/'contact-diagnostic').glob('step-*/reference.json')):
        r=read_json(file,{});physical=path/'physics'/f"step-{r.get('control',0):05d}.npz"
        fresh=bool(current and physical.is_file() and r.get('physical_sha256')==digest(physical)
            and r.get('source_sha256')==digest(Path(__file__).with_name('mujoco_task_contact_diagnostic.py'))
            and r.get('task_contract_sha256')==digest(path/'task-contract.json'))
        diagnostics.append(dict(physics_step=r.get('control'),source_current=fresh,
            variants=[{k:v for k,v in c.items() if k in ('name','iterations','converged','max_c_qacc_error','max_native_qacc_error')} for c in r.get('cases',[])],
            scope='Read-only CPU contact/solver ablations; no corrected native trajectory credit'))
    observer=read_json(path/'mujoco-prefix-watch-v2.json')
    observer_module='tt_isaac.mujoco_box_prefix_observer' if observer is not None else 'tt_isaac.mujoco_box_task_watch'
    observer=observer if observer is not None else read_json(path/'mujoco-prefix-watch.json',{})
    return dict(source_current=current,supervisor={**supervisor,'live':live(supervisor.get('pid'),'tt_isaac.mujoco_box_task_run',path.name)},
        prefix_watcher={**observer,'live':live(observer.get('pid'),observer_module,path.name)},
        native_live=live(status.get('pid'),'tt_isaac.mujoco_box_task_rollout',path.name),audit=audit,
        recorded_physics_steps=len(list((path/'physics').glob('step-*.npz'))),recorded_policy_controls=len(list(path.glob('policy-*.npz'))),
        execution_verified=bool(verified),task_success_verified=bool(verified and audit.get('original_task_success_verified')),
        prefix_audit=prefix,prefix_verified=bool(prefix_verified),
        contact_diagnostics=diagnostics,
        checkpoint_resume_supported=False,batched_physics_supported=False,isaac_kit_running=False)

