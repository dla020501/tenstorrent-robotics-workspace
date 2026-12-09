"""Physical detector and full-row solver evidence; no implicit scene credit."""
import math
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def outputs_closed(folder,hashes):
    return bool(hashes and all(Path(name).name==name for name in hashes) and closed({str(folder/name):sha for name,sha in hashes.items()}))


def detector(folder,plane=False):
    folder=Path(folder);r=read_json(folder/'reference.json',{});a=read_json(folder/'audit.json',{});count,pairs=(3640,46) if plane else (18780,379)
    auditor=ROOT/'tt_isaac'/('mujoco_cplanemesh_audit.py' if plane else 'mujoco_cad_additional_audit.py')
    cpu=bool(r.get('passed') and len(r.get('cases',[]))==count and all(row.get('passed') for row in r['cases'])
        and closed(r.get('sources_sha256')) and closed(r.get('recorded_sources_sha256')) and closed(r.get('oracle_sources_sha256'))
        and outputs_closed(folder,r.get('outputs_sha256',{})) and a.get('passed') and a.get('reference_sha256')==digest(folder/'reference.json')
        and a.get('auditor_sha256')==digest(auditor) and a.get('cases')==count and a.get('pairs')==pairs and a.get('packet_abi_replayed'))
    name='fixture-contract.json' if plane else 'device-contract.json';c=read_json(folder/name,{});n=read_json(folder/'native.json',{})
    compiled=bool(cpu and c.get('passed') and c.get('cases')==count and c.get('pairs')==pairs
        and c.get('reference_sha256')==digest(folder/'reference.json') and c.get('audit_sha256')==digest(folder/'audit.json')
        and closed(c.get('sources_sha256')) and closed(c.get('header_dependencies_sha256')) and outputs_closed(folder,c.get('outputs_sha256',{}))
        and c.get('compiler_sha256')==digest('/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++'))
    builds={'packed':c} if plane else c.get('kernels',{})
    compiled=bool(compiled and set(builds)==({'packed'} if plane else {'packed','geometry'})
        and all(0<b.get('all_emitted_frame_sum_bytes',0)<=6144 and b.get('all_emitted_frame_sum_bytes')==sum(row.get('bytes',0) for row in b.get('frames',[]))
            and all(row.get('kind')=='static' for row in b.get('frames',[])) for b in builds.values()))
    current=bool(compiled and n.get('contract_sha256')==digest(folder/name) and n.get('sources_sha256')==c.get('sources_sha256'))
    cases=n.get('cases',[]);module='tt_isaac.mujoco_cplanemesh_fixture' if plane else 'tt_isaac.mujoco_cad_additional_device'
    verified=bool(current and n.get('passed') and n.get('native_verified') and len(cases)==count
        and {row.get('case') for row in cases}==set(range(count)) and n.get('device')==0 and (folder/'native-output.npz').is_file()
        and n.get('output_sha256')==digest(folder/'native-output.npz') and n.get('transport_reads',0)>0)
    if verified:
        for row in cases:
            stats=row.get('stats',[]);expected=r['cases'][row['case']]['expected_contacts']
            verified=bool(verified and row.get('passed') and row.get('contacts')==row.get('expected_contacts')==expected
                and 0<=row.get('maximum_error',math.inf)<=1e-9 and len(stats)==10 and all(math.isfinite(v) for v in stats)
                and stats[3]==stats[7]==0 and 0<stats[6]<=114688)
        verified=bool(verified and n.get('maximum_error')==max(row.get('maximum_error',math.inf) for row in cases)
            and n.get('transport_reads')==sum(row['stats'][8] for row in cases) and n.get('transport_hits')==sum(row['stats'][9] for row in cases))
    return dict(cpu_verified=cpu,cross_compile_verified=compiled,native_verified=verified,source_current=current,cases=count,pairs=pairs,
        groups=r.get('groups',[]),native_cases=len(cases),state=n.get('state','prepared' if compiled else 'pending'),live=bool(current and live(n,module)),pid=n.get('pid'),
        error=n.get('error'),maximum_error=n.get('maximum_error') if verified else None,static_stack_bytes={k:b.get('all_emitted_frame_sum_bytes') for k,b in builds.items()} if compiled else {},
        connected_physics_verified=False,speedup_verified=False,task_success=False,scope='Physical packed collision fixtures only; full native geometry and continuous world require separate proof')


def allrows(root):
    root=Path(root);reference=root/'allrows-solver-v2';r=read_json(reference/'reference.json',{});contract=read_json(reference/'contract.json',{})
    previous=read_json(root/'allrows-solver-v1/reference.json',{});folder=root/'allrows-solver-device-v1'
    e=read_json(folder/'export.json',{});b=read_json(folder/'build.json',{});n=read_json(folder/'native.json',{})
    cpu=bool(r.get('passed') and r.get('all_original_rows_preserved') and r.get('all_rows_force_expansion_exact')
        and r.get('constraint_rows')==37521 and r.get('contact_slots')==12495 and len(r.get('groups',[]))==185 and len(r.get('cases',[]))==33
        and all(row.get('passed') for row in r['cases']) and closed(r.get('sources_sha256')) and closed(r.get('recorded_sources_sha256'))
        and outputs_closed(reference,r.get('fixtures_sha256',{})) and r.get('cpu_constraints_compiler_options')=={'xla_disable_hlo_passes':'constant_folding'}
        and contract.get('force_expansion')=='identity-full-37521')
    exported=bool(cpu and e.get('passed') and e.get('reference_sha256')==digest(reference/'reference.json') and closed(e.get('sources_sha256'))
        and e.get('reconstructed_cpu_cases')==list(range(33)) and set(e.get('graphs_sha256',{}))=={'constraints','newton'}
        and closed({str(folder/name/'codegen/graph_0/main.py'):sha for name,sha in e.get('graphs_sha256',{}).items()}))
    cases=n.get('cases',[]);verified=bool(exported and n.get('passed') and n.get('native_verified') and n.get('all_original_rows_preserved')
        and n.get('all_rows_force_expansion_exact') and n.get('export_sha256')==digest(folder/'export.json') and n.get('graphs_sha256')==e.get('graphs_sha256')
        and closed(n.get('sources_sha256')) and len(cases)==33 and {row.get('case') for row in cases}==set(range(33)) and all(row.get('passed') for row in cases)
        and outputs_closed(folder,n.get('outputs_sha256',{})))
    if verified:
        for row in cases:
            error=row.get('max_cpu_qacc_error',math.inf);c_error=r['cases'][row['case']]['max_c_qacc_error']
            verified=bool(verified and math.isfinite(error) and error>=0 and 1<=row.get('iterations',0)<=50
                and (c_error is None or (error+c_error)*.005<1e-3))
    owner=n if live(n,'tt_isaac.mujoco_allrows_solver_device') else b if live(b,'tt_isaac.mujoco_allrows_solver_device') else {}
    return dict(cpu_verified=cpu,export_verified=exported,native_verified=verified,cpu_cases=len(r.get('cases',[])),native_cases=len(cases),
        constraint_rows=37521,observer_rows=37521,contact_slots=12495,groups=185,state=owner.get('state',n.get('state',e.get('state',r.get('state','pending')))),
        live=bool(owner),pid=owner.get('pid'),error=n.get('error',b.get('error',r.get('error'))),previous_failed_state=previous.get('state'),previous_error=previous.get('error'),
        connected_physics_verified=False,speedup_verified=False,task_success=False,scope='All original constraint/Newton/force rows; continuous native collision/world integration separate')
