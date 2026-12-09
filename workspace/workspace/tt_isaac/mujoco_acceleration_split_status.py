"""Separate audited mass-solve and original-force component evidence."""
from pathlib import Path
from .storage import ROOT,read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def status(folder):
    folder=Path(folder);a=read_json(folder/'audit.json',{})
    mass=read_json(folder.parent/'mass-solve-v1/audit.json',{})
    def valid(record,count,auditor):
        return bool(record.get('passed') and [r.get('case') for r in record.get('cases',[])]==list(range(count)) and all(r.get('passed') for r in record['cases']) and closed(record.get('sources_sha256')) and record.get('sources_sha256',{}).get(str(ROOT/'tt_isaac'/auditor))==digest(ROOT/'tt_isaac'/auditor))
    m=valid(mass,33,'mujoco_mass_solve_audit.py') and mass.get('boundaries')==4 and mass.get('recovery_verified') is True
    native=bool(m and valid(a,12,'mujoco_acceleration_split_audit.py') and a.get('trace_replays')==12)
    return dict(native_verified=native,mass_cases=33 if m else 0,force_cases=12 if native else 0,physics_cpu_fallback=False,connected_physics_verified=False,speedup_verified=False,arithmetic='Original force graph plus FP64 triangular solve on device RISC',failed_attempts=[dict(file=name,error=read_json(folder/name,{}).get('error')) for name in ('native.json','native-v2.json') if read_json(folder/name,{}).get('state')=='failed'])
