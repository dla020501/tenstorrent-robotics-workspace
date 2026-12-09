"""Success and no-motion controls through the same policy-action adapter."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import json
import subprocess
from pathlib import Path


def main():
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108');rows=[]
    with (root/'sim_controls_worker.log').open('w') as log:
        process=subprocess.Popen(['/workspace/workspace/.venv/bin/python','-m','experiments.rdt2_sim.worker'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
        for label in ['expert_control','no_motion_control']:
            for seed in [11,29,47]:
                process.stdin.write(json.dumps({'command':'reset','seed':seed,'label':label})+'\n');process.stdin.flush()
                result=json.loads(process.stdout.readline())
                while not result['done']:
                    command={'command':'expert'} if label=='expert_control' else {'command':'chunk','actions':[[0,0,0,1,0,0,0,1,0,.088]*2]*24}
                    process.stdin.write(json.dumps(command)+'\n');process.stdin.flush();result=json.loads(process.stdout.readline())
                    print(label,seed,result['steps'],result['metrics']['max_lift_m'],result['metrics']['success'],flush=True)
                rows.append(result['metrics']);(root/'sim_controls.json').write_text(json.dumps({'completed':False,'episodes':rows},indent=2)+'\n')
        process.stdin.write(json.dumps({'command':'close'})+'\n');process.stdin.flush();process.stdin.close();assert process.wait()==0
    report={'completed':True,'episodes':rows,'expert_successes':sum(r['success'] for r in rows if r['label']=='expert_control'),
        'expert_stable_successes':sum(r['stable_success'] for r in rows if r['label']=='expert_control'),
        'no_motion_successes':sum(r['success'] for r in rows if r['label']=='no_motion_control'),'policy_model_used':False,
        'npu_executions':0,'scope':'Controls only. Scripted expert has privileged object state; never count as learned policy success.'}
    (root/'sim_controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
