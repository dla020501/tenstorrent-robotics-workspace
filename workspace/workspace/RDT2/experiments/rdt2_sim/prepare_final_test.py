"""Pre-register and render five unused final-test initial states, no policy calls."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import subprocess
from datetime import datetime,timezone
from pathlib import Path


def main():
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108')
    seeds=[223,227,229,233,239]
    for manifest in [root/'sim_dataset/collection.json',root/'short_yaw_run/sim_dataset/collection.json']:
        data=json.loads(manifest.read_text())
        assert all(not set(split['seeds'])&set(seeds) for split in data['splits'].values())
    report={'registered_utc':datetime.now(timezone.utc).isoformat(),'completed':False,'scope':__doc__,
        'seeds':seeds,'model_selection':'Final1000-step short-yaw checkpoint, selected before seeing these task outcomes',
        'original_environment_success_unchanged':True,'stable_success':'15consecutive30Hz frames with environment success AND both grasps',
        'horizon':600,'action_chunk':24,'euler_steps':5,'npu_executions':0,'policy_queries':0,'cases':[]}
    path=root/'final_test_registration.json';assert not path.exists();path.write_text(json.dumps(report,indent=2)+'\n')
    with (root/'final_fixture_physics.log').open('w') as log:
        process=subprocess.Popen(['/workspace/workspace/.venv/bin/python','-m','experiments.rdt2_sim.worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
        for seed in seeds:
            process.stdin.write(json.dumps({'command':'reset','seed':seed,'label':'short_yaw_final_fixture'})+'\n');process.stdin.flush()
            observation=json.loads(process.stdout.readline());assert observation['steps']==0
            image=Path(observation['image'])
            report['cases'].append({'seed':seed,'image':str(image),'instruction':observation['instruction'],
                'image_sha256':hashlib.file_digest(image.open('rb'),'sha256').hexdigest(),
                'initial_state_qpos':observation['metrics']['initial_state_qpos']})
        process.stdin.write(json.dumps({'command':'close'})+'\n');process.stdin.flush();process.stdin.close();assert process.wait()==0
    report['completed']=True;report['source_sha256']={str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in [Path(__file__),Path('experiments/rdt2_sim/worker.py'),Path('experiments/rdt2_sim/bridge.py')]}
    path.write_text(json.dumps(report,indent=2)+'\n');print('Final five initial states registered; no policy actions executed',flush=True)


if __name__=='__main__':main()
