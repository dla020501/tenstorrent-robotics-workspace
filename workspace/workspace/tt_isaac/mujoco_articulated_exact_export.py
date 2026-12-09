"""Preserve arithmetic order while replacing closed articulated reduction trees."""
import shutil
from pathlib import Path
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_exact_linear_graph_export import transform


def main():
    root=DATA/'decplm';folder=root/'mujoco-adaptive/articulated-exact-v1'
    if folder.exists():raise FileExistsError('Preserve experiment')
    proof_path=root/'mujoco-adaptive/exact-sfpu-reduce-v2/audit.json';proof=read_json(proof_path)
    assert proof['passed'] and closed(proof['sources_sha256'])
    sources={**proof['sources_sha256'],str(proof_path):digest(proof_path),str(Path(__file__)):digest(__file__)}
    from . import mujoco_exact_linear_graph_export as exporter
    sources[str(Path(exporter.__file__))]=digest(exporter.__file__)
    records={};outputs={}
    for name,count in [('com_pos',28),('crb',11),('fwd_velocity',42)]:
        old=root/'parameterized-core/batch4'/name/'codegen/graph_0';new=folder/name/'codegen/graph_0'
        for p in old.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:sources[str(p)]=digest(p)
        code,records[name]=transform((old/'main.py').read_text());assert len(records[name])==count
        shutil.copytree(old,new,ignore=shutil.ignore_patterns('__pycache__'));(new/'main.py').write_text(code)
        for p in new.rglob('*'):
            if p.is_file():outputs[str(p)]=digest(p)
    write_json(folder/'export.json',dict(passed=True,sources_sha256=sources,outputs_sha256=outputs,replacements=records,checked_at=now(),native_verified=False))
    print({k:len(v) for k,v in records.items()})

if __name__=='__main__':main()
