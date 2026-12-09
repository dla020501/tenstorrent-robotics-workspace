"""Rescore original author-weight October 500-episode batches using the same geometry."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from score import clearance


def trial(directory):
    cfg=json.loads((directory/'result.json').read_text())
    rows=[r for r in json.loads((directory/'measurements.json').read_text()) if r['time']>5]
    z=clearance(rows) if rows else np.array([])
    idx=np.flatnonzero(z>=.02)
    segments=[a for a in np.split(idx,np.flatnonzero(np.diff(idx)>1)+1) if len(a)>=25]
    g=segments[0] if segments else []
    held=len(g)>0 and g[-1]==len(rows)-1
    travel=float(np.linalg.norm(np.array(rows[g[-1]]['box_xy'])-rows[g[0]]['box_xy'])) if len(g) else 0.
    return dict(seed=cfg['seed'],success=bool(held and travel>=.1 and cfg['steps']==700 and not cfg['robot_failure']),
                sustained=bool(len(g)),robot_failure=bool(cfg['robot_failure']),
                peak_m=float(z.max()) if len(z) else None)


def wilson(successes,total):
    z=1.959963984540054
    p=successes/total;denom=1+z*z/total
    mid=(p+z*z/(2*total))/denom
    half=(z/denom)*math.sqrt(p*(1-p)/total+z*z/(4*total*total))
    return [mid-half,mid+half]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batchroot',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args()
    summary={};episodes={}
    for backend in ['cpu','tt-xla','ttnn']:
        batch=args.batchroot/f'20261016-material-v2-{backend}-500'
        state=json.loads((batch/'batch.json').read_text())
        rows=[trial(d) for d in sorted(batch.glob('episode-*'))]
        assert len(rows)==500 and len({r['seed'] for r in rows})==500
        episodes[backend]=rows
        count=sum(r['success'] for r in rows)
        summary[backend]=dict(episodes=len(rows),successes=count,success_fraction=count/len(rows),
                              wilson95=wilson(count,len(rows)),sustained_episodes=sum(r['sustained'] for r in rows),
                              robot_failures=sum(r['robot_failure'] for r in rows),pooled_tracking=state['summary']['pooled_metrics'],
                              trained='official pretrained checkpoint',checkpoint_sha256=state['checkpoint_sha256'],
                              scene_sha256=state['scene_sha256'],physical_device=state.get('device_id'))
    paired={}
    ref={r['seed']:r['success'] for r in episodes['cpu']}
    for backend in ['tt-xla','ttnn']:
        match={r['seed']:r['success'] for r in episodes[backend]}
        assert sorted(match)==sorted(ref)
        counts={'both_success':0,'cpu_only':0,'npu_only':0,'both_fail':0}
        for seed in ref:
            a,b=ref[seed],match[seed]
            counts['both_success' if a and b else ('cpu_only' if a else ('npu_only' if b else 'both_fail'))]+=1
        paired[backend]=counts
    result=dict(provenance='2026-10-16 saved closed-loop state trajectories; computed 2026-11-25 local geometric criterion. No new 500-episode training or forward simulation.',summary=summary,paired_with_cpu=paired,episodes=episodes)
    args.output.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
