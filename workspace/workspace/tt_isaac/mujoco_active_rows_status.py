"""Zero-row candidate progress, never a full-scene speedup assertion."""
from pathlib import Path
import math
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(folder):
    folder=Path(folder)
    r,d,n,a,e,b,nn=(read_json(folder/name,{}) for name in
        ('reference.json','device-contract.json','native-pack.json','audit-pack.json','export.json','build-newton.json','native-newton.json'))
    previous=nn
    tracked=read_json(folder/'native-newton-tracked.json',{})
    if tracked:nn=tracked
    fixed=read_json(folder/'native-newton-fixed.json',{})
    if fixed:nn=fixed
    cpu=bool(r.get('passed') and len(r.get('cases',[]))==33 and r.get('compact_rows')==228 and r.get('original_rows')==37521
        and r.get('capacity')==64 and r.get('overflow_requires_full_npu') and closed(r.get('sources_sha256'))
        and closed(r.get('inputs_sha256')) and closed({str(folder/k):v for k,v in r.get('outputs_sha256',{}).items()}))
    compiled=bool(cpu and d.get('passed') and closed(d.get('sources_sha256')) and set(d.get('kernels',{}))=={'pack','expand'})
    for k in d.get('kernels',{}).values():
        compiled=bool(compiled and closed(k.get('header_dependencies_sha256'))
            and k.get('compiler_sha256')==digest('/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++')
            and closed({str(folder/p):sha for p,sha in k.get('outputs_sha256',{}).items()}))
    packed=bool(compiled and n.get('passed') and n.get('state')=='checked' and closed(n.get('sources_sha256'))
        and n.get('reference_sha256')==digest(folder/'reference.json') and n.get('device_contract_sha256')==digest(folder/'device-contract.json')
        and a.get('passed') and a.get('independent_numpy_verified') and a.get('native_sha256')==digest(folder/'native-pack.json')
        and a.get('reference_sha256')==digest(folder/'reference.json')
        and a.get('auditor_sha256')==digest(ROOT/'tt_isaac/mujoco_active_rows_audit.py')
        and [c.get('case') for c in n.get('cases',[])]==list(range(37)) and [c.get('case') for c in a.get('cases',[])]==list(range(37)))
    if packed:
        for x,y in zip(n['cases'],a['cases'],strict=True):
            name=x.get('file','');packed=bool(packed and x.get('passed') and y.get('passed') and Path(name).name==name
                and name==y.get('file') and x.get('output_sha256')==y.get('output_sha256') and closed({str(folder/name):x.get('output_sha256')}))
    exported=bool(cpu and e.get('passed') and closed(e.get('sources_sha256')) and e.get('reference_sha256')==digest(folder/'reference.json')
        and e.get('graph_sha256')==digest(folder/'newton/codegen/graph_0/main.py'))
    na=read_json(folder/'audit-newton-fixed.json',{})
    solved=bool(packed and exported and fixed.get('passed') and fixed.get('native_verified') and fixed.get('state')=='checked'
        and fixed.get('trace_allocation_tracking') and fixed.get('persistent_public_pack_slots') and closed(fixed.get('sources_sha256'))
        and fixed.get('export_sha256')==digest(folder/'export.json') and fixed.get('pack_sha256')==digest(folder/'native-pack.json')
        and na.get('passed') and na.get('independent_full_row_reference_verified') and na.get('original_force_addresses_verified')
        and na.get('trace_allocation_tracking_verified') and na.get('native_sha256')==digest(folder/'native-newton-fixed.json')
        and na.get('export_sha256')==digest(folder/'export.json') and na.get('pack_audit_sha256')==digest(folder/'audit-pack.json')
        and na.get('reference_sha256')==digest(folder/'reference.json')
        and na.get('original_reference_sha256')==digest(folder.parent/'allrows-solver-v2/reference.json')
        and na.get('auditor_sha256')==digest(ROOT/'tt_isaac/mujoco_active_rows_newton_audit.py')
        and [x.get('case') for x in fixed.get('cases',[])]==list(range(33)) and [x.get('case') for x in na.get('cases',[])]==list(range(33)))
    if solved:
        for x,y in zip(fixed['cases'],na['cases'],strict=True):
            name=x.get('file','');bound=y.get('conservative_original_c_velocity_error_bound')
            solved=bool(solved and x.get('passed') and y.get('passed') and name==y.get('file') and Path(name).name==name
                and x.get('output_sha256')==y.get('output_sha256') and closed({str(folder/name):x.get('output_sha256')})
                and (bound is None or math.isfinite(bound) and 0<=bound<1e-3))
    owner=None
    for record,module,label in [(n,'tt_isaac.mujoco_active_rows_device','pack/expand'),
        (b,'tt_isaac.mujoco_active_rows_newton','Newton export'),
        (nn,'tt_isaac.mujoco_active_rows_newton_fixed' if fixed else 'tt_isaac.mujoco_active_rows_newton_tracked' if tracked else 'tt_isaac.mujoco_active_rows_newton','Newton native')]:
        if live(record,module):owner=dict(pid=record['pid'],state=record['state'],activity=label)
    return dict(cpu_verified=cpu,compiled=compiled,pack_native_verified=packed,pack_cases=len(n.get('cases',[])),
        newton_export_verified=exported,newton_native_cases=len(nn.get('cases',[])),newton_native_verified=solved,
        live=bool(owner),pid=owner['pid'] if owner else None,activity=owner['activity'] if owner else None,
        state=owner['state'] if owner else nn.get('state',e.get('state',n.get('state','prepared' if cpu else 'pending'))),
        error=nn.get('error',b.get('error',n.get('error'))),original_rows=37521,compact_rows=228,capacity=64,
        previous_newton_error=tracked.get('error',previous.get('error')) if tracked or fixed else None,
        maximum_reference_contacts=max((c.get('contacts',0) for c in r.get('cases',[])),default=0),
        overflow_full_npu_required=True,physics_cpu_fallback=False,connected_physics_verified=False,speedup_verified=False,task_success=False)
