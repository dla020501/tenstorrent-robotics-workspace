"""Close NoC compile/device evidence; a waiting process does not own the chip."""
import math
from pathlib import Path
from .storage import read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(folder,cpu_verified):
    folder=Path(folder);c=read_json(folder/'device-contract.json',{});r=read_json(folder/'reference.json',{})
    n=read_json(folder/'native.json',{});kernels=c.get('kernels',{})
    outputs={f'{kind}-bh.{suffix}' for kind in ('packed','geometry') for suffix in ('o','d','su')}
    outputs.update({'packed-compile.log','geometry-compile.log'})
    hashes=c.get('outputs_sha256',{});compiler=Path('/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++')
    compiled=bool(cpu_verified and c.get('passed') and c.get('cases')==1633 and c.get('pairs')==59
        and c.get('reference_sha256')==digest(folder/'reference.json') and c.get('audit_sha256')==digest(folder/'audit.json')
        and c.get('sources_sha256',{}).get(str(Path(__file__).with_name('mujoco_nativeccd_noc_device.py')))==digest(Path(__file__).with_name('mujoco_nativeccd_noc_device.py'))
        and closed(c.get('sources_sha256')) and closed(c.get('header_dependencies_sha256'))
        and c.get('compiler_sha256')==digest(compiler) and set(hashes)==outputs
        and closed({str(folder/name):sha for name,sha in hashes.items()}) and set(kernels)=={'packed','geometry'}
        and all(b.get('passed') and 0<b.get('all_emitted_frame_sum_bytes',0)<=6144
            and b.get('all_emitted_frame_sum_bytes')==sum(row.get('bytes',0) for row in b.get('frames',[]))
            and all(row.get('kind')=='static' for row in b.get('frames',[])) for b in kernels.values()))
    current=bool(compiled and n.get('contract_sha256')==digest(folder/'device-contract.json') and n.get('sources_sha256')==c.get('sources_sha256'))
    active=bool(current and live(n,'tt_isaac.mujoco_nativeccd_noc_device'))
    cases=n.get('cases',[]);reference_cases=r.get('cases',[])
    verified=bool(current and n.get('passed') and n.get('native_verified') and n.get('state')=='checked' and len(cases)==1633
        and {row.get('case') for row in cases}==set(range(1633)) and n.get('device')==0
        and (folder/'native-output.npz').is_file() and n.get('output_sha256')==digest(folder/'native-output.npz')
        and n.get('transport_reads',0)>0 and n.get('transport_hits',0)>0)
    if verified:
        for row in cases:
            expected=reference_cases[row['case']]['expected_contacts'];stats=row.get('stats',[])
            verified=bool(verified and row.get('passed') and row.get('contacts')==row.get('expected_contacts')==expected
                and 0<=row.get('maximum_error',math.inf)<=1e-9 and len(stats)==10 and all(math.isfinite(v) for v in stats)
                and stats[3]==stats[7]==0 and 0<stats[6]<=114688 and stats[8]>=0 and stats[9]>=0)
        verified=bool(verified and n.get('maximum_error')==max(row.get('maximum_error',math.inf) for row in cases)
            and n.get('transport_reads')==sum(row['stats'][8] for row in cases)
            and n.get('transport_hits')==sum(row['stats'][9] for row in cases))
    return dict(cross_compile_verified=compiled,source_current=current,live=active,pid=n.get('pid'),
        state=n.get('state','prepared' if compiled else 'pending'),waiting_for_device=bool(active and n.get('state')=='waiting-for-device'),
        device_active=bool(active and n.get('device_lock_acquired_at')),device=0,native_verified=verified,cases=len(cases),
        maximum_error=n.get('maximum_error') if verified else None,transport_reads=n.get('transport_reads') if verified else None,
        transport_hits=n.get('transport_hits') if verified else None,
        static_stack_bytes={k:b.get('all_emitted_frame_sum_bytes') for k,b in kernels.items()} if compiled else {},
        error=n.get('error'),connected_physics_verified=False,speedup_verified=False,task_success=False,
        scope='Packed detector fixtures only; offline objects use representative DRAM CTAs; actual JIT/NoC requires completed physical run')


def scene_status(root,detector_verified):
    folder=Path(root)/'nativeccd-noc-scene-v1';c=read_json(folder/'contract.json',{})
    n=read_json(folder/'native.json',{});a=read_json(folder/'audit.json',{});files=c.get('files_sha256',{})
    prepared=bool(c.get('passed') and c.get('pairs')==59 and c.get('pair_cases')==1298 and len(c.get('cases',[]))==66
        and {row.get('case') for row in c['cases']}==set(range(66)) and closed(c.get('sources_sha256'))
        and closed(c.get('recorded_sources_sha256')) and set(files)=={'metadata.npz',*[f'input-{i}.npz' for i in range(66)]}
        and closed({str(folder/name):sha for name,sha in files.items()}))
    current=bool(prepared and detector_verified and n.get('contract_sha256')==digest(folder/'contract.json')
        and n.get('detector_native_sha256')==digest(Path(root)/'nativeccd-noc-v1/native.json'))
    cases=a.get('cases',[]);native=n.get('cases',[])
    verified=bool(current and a.get('passed') and a.get('native_geometry_verified') and a.get('pair_cases')==1298
        and a.get('contract_sha256')==digest(folder/'contract.json') and a.get('native_sha256')==digest(folder/'native.json')
        and a.get('auditor_sha256')==digest(Path(__file__).with_name('mujoco_nativeccd_noc_scene.py'))
        and len(cases)==66 and len(native)==66 and {row.get('case') for row in cases}==set(range(66))
        and {row.get('case') for row in native}==set(range(66)))
    if verified:
        by_id={row['case']:row for row in native}
        for row in cases:
            name=row.get('output_file','');file=folder/name;physical=by_id[row['case']]
            verified=bool(verified and row.get('passed') and row.get('direct_device_geometry') and physical.get('direct_device_geometry')
                and row.get('output_file')==physical.get('output_file') and row.get('output_sha256')==physical.get('output_sha256')
                and Path(name).name==name and file.is_file() and row.get('output_sha256')==digest(file))
    return dict(prepared=prepared,verified=verified,state=a.get('state',n.get('state','prepared' if prepared else 'pending')),
        cases=len(c.get('cases',[])),recorded_cases=len(native),pair_cases=c.get('pair_cases',0),pid=n.get('pid'),live=bool(current and live(n,'tt_isaac.mujoco_nativeccd_noc_scene')),
        error=a.get('error',n.get('error')),connected_physics_verified=False,speedup_verified=False,task_success=False,
        scope='Direct native geometry detector bridge only; continuous full physics and speed separate')
