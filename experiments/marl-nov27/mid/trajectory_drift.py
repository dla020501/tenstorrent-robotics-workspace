"""Align real simulator trajectories before the earlier first terminal; observe when the same weight begins to diverge."""
from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parent

def first(mask):
    ids=np.flatnonzero(mask)
    return int(ids[0]) if ids.size else None

def run():
    comparisons={}
    for trainer in ('original','cpu','xla'):
        group=[json.loads((root/f'eval-{trainer}-{dev}.json').read_text())['episodes'] for dev in ('cpu','xla')]
        rows=[]
        for r,s in zip(*group):
            assert r['initial_sha256']==s['initial_sha256']
            aa,bb=[np.load(root/v['trajectory']) for v in (r,s)]
            l=min(len(aa['actions']),len(bb['actions']))
            cmds=[np.clip(d['actions'][:l]*.5,-1,1)*.5 for d in (aa,bb)]
            err=np.max(np.abs(cmds[0]-cmds[1]),axis=(1,2))
            sep=np.linalg.norm(aa['root'][:l+1,2,:2]-bb['root'][:l+1,2,:2],axis=1)
            rows.append(dict(seed=r['seed'],env_index=r['env_index'],first_command_delta_gt_1e_minus_6=first(err>1e-6),
               first_box_xy_gap_gt_10cm=first(sep>.1),max_box_center_gap_m=float(sep.max()),common_steps=l,
               cpu_steps=r['steps'],xla_steps=s['steps'],cpu_reason=r['reason'],xla_reason=s['reason']))
        comparisons[trainer]=dict(same_success=sum(r['success']==s['success'] for r,s in zip(*group)),
                distinct_termination=sum(r['reason']!=s['reason'] for r,s in zip(*group)),exceeded_10cm=sum(r['first_box_xy_gap_gt_10cm'] is not None for r in rows),rows=rows)
    (root/'trajectory-drift.json').write_text(json.dumps(comparisons,indent=2))
if __name__=='__main__':run()
