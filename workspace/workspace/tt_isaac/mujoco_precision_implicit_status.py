"""Strict full implicit component evidence; no continuous-physics credit."""
import math
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed,live


def status(folder):
    folder=Path(folder)
    c,d,n,a=(read_json(folder/name,{}) for name in ('contract.json','device-contract.json','native.json','audit.json'))
    cpu=bool(c.get('passed') and len(c.get('cases',[]))==92 and c.get('complete_velocity_dofs')==54 and c.get('actuators')==36
        and c.get('timestep')==.005 and closed(c.get('sources_sha256')) and closed(c.get('inputs_sha256'))
        and closed({str(folder/k):v for k,v in c.get('files_sha256',{}).items()}))
    compiled=bool(cpu and d.get('passed') and closed(d.get('sources_sha256')) and closed(d.get('header_dependencies_sha256'))
        and d.get('compiler_sha256')==digest('/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++')
        and closed({str(folder/k):v for k,v in d.get('outputs_sha256',{}).items()})
        and 0<d.get('all_emitted_frame_sum_bytes',0)<=6144
        and d['all_emitted_frame_sum_bytes']==sum(r['bytes'] for r in d.get('frames',[]))
        and all(r.get('kind')=='static' for r in d.get('frames',[])))
    verified=bool(compiled and n.get('passed') and n.get('native_verified') and n.get('state')=='checked' and n.get('device')==0
        and n.get('physics_cpu_fallback') is False and closed(n.get('sources_sha256'))
        and n.get('contract_sha256')==digest(folder/'contract.json') and n.get('device_contract_sha256')==digest(folder/'device-contract.json')
        and a.get('passed') and a.get('independent_original_c_verified') and a.get('state')=='checked'
        and a.get('native_sha256')==digest(folder/'native.json') and a.get('contract_sha256')==digest(folder/'contract.json')
        and a.get('auditor_sha256')==digest(ROOT/'tt_isaac/mujoco_precision_implicit_audit.py')
        and [r.get('case') for r in n.get('cases',[])]==list(range(92))
        and [r.get('case') for r in a.get('cases',[])]==list(range(92)))
    if verified:
        for actual,audit in zip(n['cases'],a['cases'],strict=True):
            name=actual.get('file','')
            verified=bool(verified and actual.get('passed') and audit.get('passed') and name==audit.get('file')
                and Path(name).name==name and actual.get('output_sha256')==audit.get('output_sha256')
                and closed({str(folder/name):actual.get('output_sha256')})
                and all(math.isfinite(audit.get(k,math.inf)) and 0<=audit[k]<=1e-9 for k in ('original_c_error','numpy_error','residual')))
    running=live(n,'tt_isaac.mujoco_precision_implicit_device')
    return dict(cpu_verified=cpu,compiled=compiled,native_verified=verified,cases=len(n.get('cases',[])),
        dofs=54,actuators=36,static_stack_bytes=d.get('all_emitted_frame_sum_bytes'),
        maximum_raw_error=a.get('maximum_raw_error') if verified else None,
        state='checked' if verified else n.get('state','prepared' if compiled else 'pending'),
        live=running,pid=n.get('pid') if running else None,error=n.get('error',a.get('error')),
        physics_cpu_fallback=False,connected_physics_verified=False,speedup_verified=False,task_success=False)
