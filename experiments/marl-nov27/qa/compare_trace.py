"""Compare time-matched robot and box poses from original PhysX rollouts."""
import json
from pathlib import Path
import numpy as np
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

study=Path(__file__).resolve().parents[1]
base=study/'upper/native_upper'
tag='seed2026_{}_resident_xla_primitive_1'
out={}
for mode in ['cpu','tt','xla']:
    ep=json.loads((base/(tag.format(mode)+'.json')).read_text())
    traj=np.load(base/ep['data'])
    out[mode]=(ep,traj)
ref,tc=out['cpu']
summary={}
series={}
for mode in ['tt','xla']:
    ep,td=out[mode]
    assert ep['start_sha256']==ref['start_sha256']
    t,li,ri=np.intersect1d(tc['frames_t'],td['frames_t'],return_indices=True)
    deltas=tc['root'][li,2,:2].astype('float64')-td['root'][ri,2,:2].astype('float64')
    dist=np.linalg.norm(deltas,axis=1)
    assert t[0]==0 and dist[0]==0
    series[mode]=dict(zip(t,dist))
    events={}
    for threshold in [.01,.1,.5,1,2]:
        hit=np.flatnonzero(dist>=threshold)
        if hit.size:
            j=hit[0]
            events[str(threshold)]=dict(first_recorded_step=int(t[j]),previous_recorded_step=int(t[j-1]),observed_separation_m=float(dist[j]))
    summary[mode]=dict(initial_sha256=ep['start_sha256'],common_recorded_frames=len(t),last_common_recorded_step=int(t[-1]),last_common_separation_m=float(dist[-1]),thresholds=events)
(study/'qa/matched-box-trajectory.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=1))

with (study/'qa/box-separation.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['physics_step','cpu_vs_ttnn_box_xy_m','cpu_vs_ttxla_box_xy_m'])
    for t in sorted(series['tt'].keys() & series['xla'].keys()):
        writer.writerow([t,series['tt'][t],series['xla'][t]])
fig,ax=plt.subplots(figsize=(8.5,3.25),layout='constrained')
for mode,label,color in [('tt','CPU vs TTNN','#156848'),('xla','CPU vs TT-XLA','#805597')]:
    levels=series[mode]
    ax.plot(list(levels.keys()),list(levels.values()),label=label,color=color,lw=1.8)
ax.set(xlim=(0,8000),ylim=(0,None),xlabel='Physics step',ylabel='Box XY separation (m)')
ax.spines[['top','right']].set_visible(False)
ax.grid(axis='y',alpha=.22)
ax.legend(frameon=False,loc='upper left')
fig.savefig(study/'qa/box-separation.png',dpi=160)
