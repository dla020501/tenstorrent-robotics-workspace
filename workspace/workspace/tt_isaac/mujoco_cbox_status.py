"""Read exact C collision port proofs independently of full-scene task credit."""
from pathlib import Path

from .storage import read_json
from .decplm_parameter_world import digest


def status(data):
    folder=Path(data)/'cbox-port-v1';reference=read_json(folder/'reference.json')
    if reference is None:return None
    c=read_json(folder/'device-contract.json');native=read_json(folder/'native.json')
    current=bool(reference.get('passed') and len(reference.get('cases',[]))==2073
        and reference.get('stats',{}).get('double',{}).get('failed')==0
        and all(r.get('variants',{}).get('double',{}).get('passed') for r in reference['cases']))
    if current:
        current=all(Path(p).is_file() and digest(p)==sha for p,sha in {**reference['sources_sha256'],**reference['recorded_sources_sha256']}.items())
        current=current and (folder/'all-cases.npz').is_file() and digest(folder/'all-cases.npz')==reference.get('output_sha256')
    compiled=bool(current and c and c.get('passed') and c.get('cpu_reference_sha256')==digest(folder/'reference.json')
        and c.get('expected_sha256')==reference.get('output_sha256') and c.get('capacity')==50 and c.get('cases')==2073
        and c.get('sources_sha256') and c.get('cross_compile',{}).get('passed'))
    if compiled:
        compiled=all(Path(p).is_file() and digest(p)==sha for p,sha in c['sources_sha256'].items())
        for filename,key in [('workspace-actual.npz','workspace_output_sha256'),('workspace-double.so','library_sha256')]:
            compiled=compiled and (folder/filename).is_file() and digest(folder/filename)==c.get(key)
        for filename,key in [('workspace-bh.elf','elf_sha256'),('workspace-bh.su','stack_sha256')]:
            compiled=compiled and (folder/filename).is_file() and digest(folder/filename)==c['cross_compile'].get(key)
    verified=bool(compiled and native and native.get('passed') and native.get('native_verified')
        and native.get('contract_sha256')==digest(folder/'device-contract.json') and native.get('sources_sha256')==c['sources_sha256']
        and len(native.get('cases',[]))==2073 and {r.get('case') for r in native['cases']}==set(range(2073))
        and all(r.get('passed') and r.get('contacts')==r.get('expected_contacts') for r in native['cases'])
        and (folder/'native-output.npz').is_file() and digest(folder/'native-output.npz')==native.get('output_sha256'))
    live=False
    if native:
        try:
            p=Path('/proc')/str(int(native.get('pid')));args=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v]
            live=(p/'stat').read_text().split()[2]!='Z' and any(args[i:i+3]==['-m','tt_isaac.mujoco_cbox_device','native'] for i in range(len(args)-2))
        except (FileNotFoundError,ProcessLookupError,TypeError,ValueError):pass
    return dict(cpu_verified=bool(current),cross_compile_verified=bool(compiled),native_verified=bool(verified),live=live,
        cpu_cases=len(reference.get('cases',[])),native_cases=len(native.get('cases',[])) if native else 0,
        fp32_failed_cases=reference.get('stats',{}).get('float',{}).get('failed'),
        largest_observed_contacts=reference.get('stats',{}).get('double',{}).get('max_contacts'),capacity=50,
        workspace_bytes=c.get('workspace_bytes') if c else None,native_cores=native.get('cores') if native else None,
        maximum_native_error=max((v['max_error'] for v in native.get('cases',[])),default=None) if native else None,
        device={k:v for k,v in native.items() if k!='cases'} if native else None,
        full_physics_integration_verified=False,task_success=False,
        arithmetic='Device scalar RISC software FP64; not Tensor-core FP64',
        scope='Collision-only proof; existing4-slot scene integration needs capacity expansion')
