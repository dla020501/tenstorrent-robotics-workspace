"""Record stable short-yaw scripted demonstrations; learned evaluation physics unchanged."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path
import numpy as np


def main():
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108/short_yaw_run');root.mkdir(exist_ok=True);dataset=root/'sim_dataset';dataset.mkdir(exist_ok=True)
    selected_steps={0,24,48,72,96,120,192,360,384,408,432,456};episodes=[];samples=[]
    (dataset/'instructions.json').write_text(json.dumps({'sim_two_arm_lift':'Lift the pot with both hands.'},indent=2)+'\n')
    with (root/'demo_worker.log').open('w') as log:
        process=subprocess.Popen(['/workspace/workspace/.venv/bin/python','-m','experiments.rdt2_sim.short_yaw_worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
        for seed in [151,157,163,167,173,179,181,191,193,197,199]:
            process.stdin.write(json.dumps({'command':'reset','seed':seed,'label':'short_yaw_demonstrations'})+'\n');process.stdin.flush()
            before=json.loads(process.stdout.readline());query=0;episode_samples=[]
            while not before['done']:
                process.stdin.write(json.dumps({'command':'expert'})+'\n');process.stdin.flush();after=json.loads(process.stdout.readline())
                if before['steps'] in selected_steps:
                    path=Path(before['image']);action=np.load(path.parent/f'action_{query:03d}.npz')['actions']
                    assert action.shape==(24,20) and action.dtype==np.float32
                    key=f'{seed:03d}_{before["steps"]:04d}';directory=dataset/key;directory.mkdir(exist_ok=True)
                    shutil.copy2(path,directory/'image.jpg');np.save(directory/'action.npy',action)
                    meta={'sub_task_instruction_key':'sim_two_arm_lift','sim_seed':seed,'sim_step':before['steps'],'source':'privileged scripted oracle; not learned policy','action_representation':'UMI relative 24x20, inverse calibrated TCP mapping'}
                    (directory/'meta.json').write_text(json.dumps(meta,indent=2)+'\n');episode_samples.append({'key':key,'seed':seed,'step':before['steps']})
                before=after;query+=1
            episodes.append(before['metrics'])
            if before['metrics']['stable_success']:samples.extend(episode_samples)
            (dataset/'collection.json').write_text(json.dumps({'completed':False,'episodes':episodes,'accepted_samples':samples},indent=2)+'\n')
            print(seed,'scripted success',before['metrics']['stable_success'],'accepted',len(episode_samples) if before['metrics']['stable_success'] else 0,flush=True)
        process.stdin.write(json.dumps({'command':'close'})+'\n');process.stdin.flush();process.stdin.close();assert process.wait()==0
    splits={}
    for split,seeds in [('train',{151,157,163,167,173,179,181,191}),('heldout',{193,197,199})]:
        directory=dataset/split/'shards';directory.mkdir(parents=True,exist_ok=True);target=directory/'shard-000000.tar'
        records=[r for r in samples if r['seed'] in seeds]
        with tarfile.open(target,'w') as archive:
            for record in records:
                for name in ['image.jpg','action.npy','meta.json']:
                    archive.add(dataset/record['key']/name,arcname=record['key']+'.'+name)
        splits[split]={'samples':len(records),'seeds':sorted(seeds),'path':str(target),'sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest()}
        assert records
    report={'completed':True,'scope':__doc__,'splits':splits,'episodes':episodes,'accepted_samples':samples,
        'curation_rule':'Accept only scripted episodes with15consecutive frames of original environment success AND both grasps; failed episodes retained. Only teacher yaw choice changes; evaluation physics/adapter unchanged.',
        'evaluation_seeds_disjoint':[11,29,47],'npu_executions':0,'learned_policy_success_claimed':False,'teacher_orientation':'nearest equivalent yaw modulo180deg; original timing and width mapping unchanged'}
    (dataset/'collection.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(splits,indent=2),flush=True)


if __name__=='__main__':main()
