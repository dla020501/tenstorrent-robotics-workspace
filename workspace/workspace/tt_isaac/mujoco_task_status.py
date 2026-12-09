"""Read original-policy task provenance and process handles without NPU use."""
from pathlib import Path

from .storage import read_json
from .decplm_parameter_world import digest


def live(pid,module,identifier):
    try:
        proc=Path('/proc')/str(int(pid));args=[v.decode() for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
        return (proc/'stat').read_text().split()[2]!='Z' and all(
            any(args[i:i+2]==list(pair) for i in range(len(args)-1)) for pair in [('-m',module),('--id',identifier)])
    except (FileNotFoundError,ProcessLookupError,TypeError,ValueError):return False


def read_run(path):
    path=Path(path);c=read_json(path/'task-contract.json',{})
    if c.get('backend')=='mujoco-box-task-v1':
        from .mujoco_box_task_status import read_run as read_box_run
        return read_box_run(path)
    if c.get('backend')=='mujoco-g29-task-v1':
        from .mujoco_g29_task_status import read_run as read_g29_run
        return read_g29_run(path)
    if c.get('backend')!='mujoco-ground-task-v1':return None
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
            and prefix.get('auditor_sha256')==digest(Path(__file__).with_name('mujoco_task_prefix.py')))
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
    return dict(source_current=current,supervisor={**supervisor,'live':live(supervisor.get('pid'),'tt_isaac.mujoco_task_run',path.name)},
        prefix_watcher={**read_json(path/'mujoco-prefix-watch.json',{}),'live':live(read_json(path/'mujoco-prefix-watch.json',{}).get('pid'),'tt_isaac.mujoco_task_watch',path.name)},
        native_live=live(status.get('pid'),'tt_isaac.mujoco_task_rollout',path.name),audit=audit,
        recorded_physics_steps=len(list((path/'physics').glob('step-*.npz'))),recorded_policy_controls=len(list(path.glob('policy-*.npz'))),
        execution_verified=bool(verified),task_success_verified=bool(verified and audit.get('original_task_success_verified')),
        prefix_audit=prefix,prefix_verified=bool(prefix_verified),
        contact_diagnostics=diagnostics,
        checkpoint_resume_supported=False,batched_physics_supported=False,isaac_kit_running=False)


def known_physics_failures(data):
    failures=[]
    for path in (Path(data)/'source_nominal/decplm/rollouts').glob('*/mujoco-task-audit.json'):
        audit=read_json(path,{});contract=read_json(path.parent/'task-contract.json',{})
        if contract.get('backend')!='mujoco-ground-task-v1' or not audit.get('counts',{}).get('physics'):
            continue
        files=contract.get('inputs_sha256',{})
        if files and audit.get('contract_sha256')==digest(path.parent/'task-contract.json') and all(
                Path(p).is_file() and digest(p)==sha for p,sha in files.items()):
            failures.append(dict(id=path.parent.name,failed_physics_steps=audit['counts']['physics']))
    return failures


def adapter(data,performance,ground):
    root=Path(data);e=next((e for e in performance if e['id']=='fullscene-ground-interleaved-01'),None)
    failures=known_physics_failures(root)
    return dict(ready=bool(e and e['source_current'] and ground and ground['native_numeric_verified']
        and any(m['method']=='ground' and m['measurement_verified'] for m in e['methods']) and not failures),
        known_physics_failures=failures,
        readiness_reason='기존 접촉 경로의 동일 입력 물리 불일치 확인. 수정한 C 접촉 경로의 태스크 어댑터 검증 필요' if failures else None,
        backend='mujoco-ground-task-v1',original_policy_controls=750,physics_batch_size=1,
        isaac_compatibility_compiler=False,rendering='CPU rasterizer',physics_cpu_fallback=False)
