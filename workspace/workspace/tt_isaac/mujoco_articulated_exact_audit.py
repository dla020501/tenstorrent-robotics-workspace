"""Reproduce transformed graphs and verify the closed source/output inventory."""
from pathlib import Path
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_exact_linear_graph_export import transform


def main():
    root=DATA/'decplm';folder=root/'mujoco-adaptive/articulated-exact-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve audit')
    p=folder/'export.json';a=read_json(p)
    assert a['passed'] and closed(a['sources_sha256']) and closed(a['outputs_sha256'])
    records=[]
    for name,count in [('com_pos',28),('crb',11),('fwd_velocity',42)]:
        old=root/'parameterized-core/batch4'/name/'codegen/graph_0/main.py';new=folder/name/'codegen/graph_0/main.py'
        code,r=transform(old.read_text());assert code==new.read_text() and r==a['replacements'][name] and len(r)==count
        records.append(dict(stage=name,reductions=count,reproduced=True))
    sources={**a['sources_sha256'],**a['outputs_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
    write_json(path,dict(passed=True,sources_sha256=sources,records=records,reductions=81,checked_at=now(),physics_verified=False))
    print('ARTICULATED_TRANSFORM_AUDIT_PASS',81)

if __name__=='__main__':main()
