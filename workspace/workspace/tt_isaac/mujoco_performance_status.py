"""Read physical benchmark handles and sealed measurements without device use."""
from pathlib import Path

from .storage import read_json
from .decplm_parameter_world import digest


def process_live(pid,identifier,method):
    try:
        proc=Path('/proc')/str(int(pid))
        args=[v.decode() for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
        if (proc/'stat').read_text().split()[2]=='Z':return False
        dense=any(args[i:i+2]==['-m','tt_isaac.mujoco_dense_bench'] for i in range(len(args)-1))
        required=((('-m','tt_isaac.mujoco_dense_bench' if dense else 'tt_isaac.mujoco_adaptive_bench'),('--id',identifier)) if method=='adaptive'
            else (('-m','tt_isaac.mujoco_ground_bench'),('--id',identifier)) if method=='ground'
            else (('-m','tt_isaac.mujoco_adaptive_profile'),('--id',identifier)) if method=='adaptive-profile'
            else (('-m','tt_isaac.mujoco_step_profile'),('--id',identifier)) if method=='profile'
            else (('-m','tt_isaac.mujoco_performance'),('--id',identifier),('--method',method)))
        return all(any(args[i:i+2]==list(pair) for i in range(len(args)-1)) for pair in required)
    except (FileNotFoundError,ProcessLookupError,TypeError,ValueError):return False


def experiments(data):
    root=Path(data)/'source_nominal/decplm/mujoco-performance';result=[]
    for path in sorted(root.glob('*/contract.json'),key=lambda p:p.stat().st_mtime,reverse=True)[:10]:
        c=read_json(path,{});folder=path.parent;identifier=folder.name
        source_current=bool(c.get('inputs_sha256')) and all(Path(p).is_file() and digest(p)==sha for p,sha in c.get('inputs_sha256',{}).items())
        cpu=read_json(folder/'cpu.json');methods=[]
        cpu_current=bool(source_current and cpu and cpu.get('passed') and cpu.get('contract_sha256')==digest(path)
            and (folder/'cpu-final.npz').is_file() and digest(folder/'cpu-final.npz')==cpu.get('outputs_sha256'))
        for method in ('program-traces','phase-traces','adaptive','ground'):
            record=read_json(folder/(method+'.json'))
            if record is None:continue
            live=process_live(record.get('pid'),identifier,method)
            sealed=bool(cpu_current and record.get('passed') and record.get('numerical_agreement_verified')
                and record.get('contract_sha256')==digest(path) and len(record.get('trials',[]))==c.get('trials'))
            trials=record.get('trials',[])+(record.get('baseline_trials',[]) if method=='ground' else [])
            for trial in trials:
                name=trial.get('file','');file=folder/name
                sealed=sealed and Path(name).name==name and file.is_file() and digest(file)==trial.get('output_sha256')
            if method in ('adaptive','ground'):
                sealed=sealed and bool(record.get('actual_natural_storage_transition_verified')
                    and record.get('forced_switch_state_preservation_verified') and len(record.get('validation',[]))==2)
                for v in record.get('validation',[]):
                    name=v.get('file','');file=folder/name
                    expected={'natural':32,'forced-switch':32 if method=='ground' else 8}.get(v.get('name'))
                    sealed=sealed and v.get('passed') and len(v.get('steps',[]))==expected and Path(name).name==name and file.is_file() and digest(file)==v.get('output_sha256')
                    if c.get('broadphase_variant')=='dense-v1':
                        sealed=sealed and v.get('all_original_broadphase_flags_exact') and all(
                            s.get('all_original_broadphase_flags_exact') for s in v.get('steps',[]))
                if c.get('broadphase_variant')=='dense-v1' and method=='adaptive':
                    for previous,filename,key in [('fullscene-mujoco-01','program-traces.json','baseline_report_sha256'),
                            ('fullscene-adaptive-01','adaptive.json','adaptive_baseline_report_sha256')]:
                        baseline=root/previous/filename
                        sealed=sealed and baseline.is_file() and digest(baseline)==record.get(key)
                if method=='ground':
                    sealed=sealed and record.get('actual_ground_contact_timing_verified') and c.get('kind')=='ground-contact-interleaved'
                    sealed=sealed and len(record.get('baseline_trials',[]))==c.get('trials') and record.get('order')==c.get('order')
                    sealed=sealed and record.get('order')==['baseline','optimized','optimized','baseline','baseline','optimized']
                    sealed=sealed and {t.get('sequence') for t in trials}==set(range(6))
                    for trial in trials:
                        expected_tier='g0-g5' if trial.get('variant')=='optimized' else 'full'
                        sealed=sealed and len(trial.get('steps',[]))==32 and bool(trial.get('storage_counts',{}).get(expected_tier))
                        sealed=sealed and any('g5' in i.get('active_groups',[]) and i.get('contact_storage')==expected_tier for i in trial.get('steps',[]))
                        sequence=trial.get('sequence')
                        sealed=sealed and isinstance(sequence,int) and 0<=sequence<6 and record['order'][sequence]==trial.get('variant')
                    sealed=sealed and {v.get('name') for v in record.get('validation',[])}=={'natural','forced-switch'}
                    for v in record.get('validation',[]):
                        tiers={i.get('contact_storage') for i in v.get('steps',[])}
                        required={'g0','g0-g5'} if v.get('name')=='natural' else {'g0','g0-g5','full'}
                        sealed=sealed and tiers==required and any('g5' in i.get('active_groups',[]) and i.get('contact_storage')=='g0-g5' for i in v.get('steps',[]))
                        if v.get('name')=='forced-switch':
                            sealed=sealed and any('g5' in i.get('active_groups',[]) and i.get('contact_storage')=='full' for i in v.get('steps',[]))
            methods.append({**record,'live':live,'measurement_verified':bool(sealed)})
        profile=read_json(folder/'profile.json')
        if profile is not None:
            kind='adaptive-profile' if profile.get('profiler_kind')=='adaptive' else 'profile'
            current=bool(source_current and profile.get('passed') and profile.get('numerical_agreement_verified')
                and profile.get('contract_sha256')==digest(path) and (folder/'profile-final.npz').is_file()
                and digest(folder/'profile-final.npz')==profile.get('output_sha256'))
            if kind=='adaptive-profile':
                current=current and bool(profile.get('inputs_sha256') and profile.get('both_storage_paths_verified')
                    and len(profile.get('step_measurements',[]))==32 and set(profile.get('by_storage',{}))=={'g0','full'}
                    and all(Path(p).is_file() and digest(p)==sha for p,sha in profile.get('inputs_sha256',{}).items()))
            else:
                current=current and profile.get('profiler_sha256')==digest(Path(__file__).with_name('mujoco_step_profile.py'))
            profile={**profile,'live':process_live(profile.get('pid'),identifier,kind),'measurement_verified':bool(current)}
        result.append(dict(id=identifier,contract=c,source_current=source_current,cpu=cpu,cpu_measurement_verified=cpu_current,
            methods=methods,profile=profile,live=any(m['live'] for m in methods) or bool(profile and profile['live']),task_success=False,
            speedup_verified=bool(cpu_current and any(m['measurement_verified'] and m.get('cpu_seconds_over_npu_seconds',0)>1 for m in methods))))
    return result


def owners(data):
    result=[]
    for e in experiments(data):
        for m in e['methods']+([{**e['profile'],'method':'profile'}] if e['profile'] else []):
            if m['live']:result.append(dict(component='mujoco_performance',id=e['id'],pid=m['pid'],state=m['state'],live=True,method=m['method']))
    v=variant(data)
    if v and v['live']:result.append(dict(component='mujoco_variant',pid=v['build']['pid'],state=v['build']['state'],live=True))
    g=variant(data,ground=True)
    if g and g['live']:result.append(dict(component='mujoco_ground_variant',pid=g['build']['pid'],state=g['build']['state'],live=True))
    b=dense_broadphase(data)
    if b and b['live']:result.append(dict(component='mujoco_broadphase',pid=b['build']['pid'],state=b['build']['state'],live=True))
    from .mujoco_cbox_status import status as cbox_status
    b=cbox_status(data)
    if b and b['live']:result.append(dict(component='mujoco_cbox',pid=b['device']['pid'],state=b['device']['state'],live=True))
    from .mujoco_cbox_scene_status import status as scene_status
    b=scene_status(data)
    if b and b['live']:result.append(dict(component='mujoco_cbox_scene',pid=b['device']['pid'],state=b['device']['state'],live=True))
    from .mujoco_g29_status import status as g29_status
    b=g29_status(data)
    if b and b['live']:result.append(dict(component='mujoco_g29',pid=b['device']['pid'],state=b['device']['state'],live=True))
    from .mujoco_mesh_status import status as mesh_status
    b=mesh_status(data)
    if b and b['live']:result.append(dict(component='mujoco_mesh',pid=b['device']['pid'],state=b['device']['state'],live=True))
    return result


def variant(data,ground=False):
    directory=Path(data)/'source_nominal/decplm/mujoco-adaptive'/('g0-g5-v1' if ground else 'g0-v1')
    build=read_json(directory/'build.json')
    if build is None:return None
    live=False
    try:
        proc=Path('/proc')/str(int(build.get('pid')))
        args=[v.decode() for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
        module='tt_isaac.mujoco_ground_variant' if ground else 'tt_isaac.mujoco_contact_variant'
        live=(proc/'stat').read_text().split()[2]!='Z' and any(args[i:i+2]==['-m',module] for i in range(len(args)-1))
    except (FileNotFoundError,ProcessLookupError,TypeError,ValueError):pass
    reference=read_json(directory/'reference.json');native=read_json(directory/'native.json')
    current=False;verified=False
    if ground:
        current=bool(reference and reference.get('passed') and reference.get('groups')==['g0','g5']
            and reference.get('contact_slots')==70 and reference.get('constraint_rows')==246 and reference.get('limit_rows')==36
            and {c.get('case') for c in reference.get('cases',[])}==set(range(6)) and len(reference.get('cases',[]))==6
            and all(c.get('active_ground_sphere_contacts') for c in reference['cases'] if c['case']>=3)
            and reference.get('inputs_sha256') and reference.get('fixtures_sha256'))
        if current:
            current=all(Path(p).is_file() and digest(p)==sha for p,sha in reference['inputs_sha256'].items())
            current=current and all(Path(n).name==n and (directory/n).is_file() and digest(directory/n)==sha for n,sha in reference['fixtures_sha256'].items())
        export=read_json(directory/'export.json',{});adapter=Path(__file__).with_name('mujoco_ground_variant.py')
        verified=bool(current and native and native.get('passed') and native.get('physics_cpu_fallback') is False
            and native.get('adapter_sha256')==export.get('adapter_sha256')==digest(adapter)
            and native.get('reference_sha256')==export.get('reference_sha256')==digest(directory/'reference.json')
            and native.get('export_sha256')==digest(directory/'export.json')
            and native.get('graphs_sha256')==export.get('graphs_sha256')
            and set(native.get('graphs_sha256',{}))=={'constraints','newton','expand'}
            and len(native.get('cases',[]))==6 and {c.get('case') for c in native['cases']}==set(range(6))
            and native.get('all_rows_force_expansion_exact') and all(c.get('force_expansion_exact') for c in native['cases'])
            and {c.get('group') for c in native.get('contact_cases',[])}=={'g0','g5'}
            and all(c.get('passed') for c in native['contact_cases']) and native.get('outputs_sha256'))
        if verified:
            verified=all((directory/n/'codegen/graph_0/main.py').is_file() and digest(directory/n/'codegen/graph_0/main.py')==sha for n,sha in native['graphs_sha256'].items())
            verified=verified and all(Path(n).name==n and (directory/n).is_file() and digest(directory/n)==sha for n,sha in native['outputs_sha256'].items())
    return dict(build=build,live=live,reference=reference,native=native,
        reference_verified=bool(current),native_numeric_verified=bool(verified),
        full_contact_slots=3218,full_constraint_rows=9690,
        small_contact_slots=reference.get('contact_slots') if reference else None,
        small_constraint_rows=reference.get('constraint_rows') if reference else None,task_success=False)


def dense_broadphase(data):
    directory=Path(data)/'source_nominal/decplm/mujoco-broadphase/dense-v1'
    reference=read_json(directory/'reference.json');build=read_json(directory/'build.json')
    if reference is None and build is None:return None
    live=False
    if build:
        try:
            proc=Path('/proc')/str(int(build.get('pid')))
            args=[v.decode() for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
            live=(proc/'stat').read_text().split()[2]!='Z' and any(
                args[i:i+3]==['-m','tt_isaac.mujoco_broadphase_dense',build.get('mode')] for i in range(len(args)-2))
        except (FileNotFoundError,ProcessLookupError,TypeError,ValueError):pass
    export=read_json(directory/'export.json');native=read_json(directory/'native.json')
    current=bool(reference and reference.get('passed') and reference.get('inputs_sha256')
        and len(reference.get('cases',[]))>=64 and reference.get('pairs')==2402 and reference.get('groups')==185
        and all(Path(p).is_file() and digest(p)==sha for p,sha in reference.get('inputs_sha256',{}).items()))
    if current:
        for case in reference['cases']:
            p=directory/f"case-{case['case']}.npz"
            current=current and case.get('passed') and p.is_file() and digest(p)==case.get('sha256')
    graph=directory/'codegen/graph_0/main.py'
    verified=bool(current and export and native and native.get('passed')
        and native.get('inputs_sha256')==reference['inputs_sha256']==export.get('inputs_sha256')
        and native.get('reference_sha256')==export.get('reference_sha256')==digest(directory/'reference.json')
        and native.get('export_sha256')==digest(directory/'export.json') and graph.is_file()
        and native.get('graph_sha256')==export.get('graph_sha256')==digest(graph)
        and len(native.get('cases',[]))==len(reference['cases'])
        and {v.get('case') for v in native.get('cases',[])}=={v['case'] for v in reference['cases']})
    if verified:
        for case in native['cases']:
            name=case.get('file','');p=directory/name
            verified=verified and case.get('passed') and Path(name).name==name and p.is_file() and digest(p)==case.get('sha256')
    return dict(build=build,live=live,reference=reference,export=export,native=native,
        reference_verified=bool(current),native_numeric_verified=bool(verified),
        integrated_speedup_verified=False,task_success=False)
