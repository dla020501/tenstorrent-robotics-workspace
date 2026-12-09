"""Run the untouched FlowPolicy with its native Conv1d against the prior matched rollout traces."""
from multiprocessing.connection import Listener
from pathlib import Path
import hashlib,json,os,subprocess,sys,tempfile
import numpy as np
import torch
from torch import nn
root=Path(__file__).resolve().parent
src=Path('/data/s2/minseok/fp32-nov29/policies-c');sys.path.insert(0,str(src))
import flow
m,head=flow.build()
w=torch.load(src/'weights/flow-cpu.pt',weights_only=True)
layer=nn.Conv1d(w['weight'].shape[1],w['weight'].shape[0],1);layer.load_state_dict(w);m.model.final_conv[-1]=layer
h=hashlib.sha256(w['weight'].numpy().tobytes()+w['bias'].numpy().tobytes()).hexdigest()
assert h==json.loads((root/'results/flow-policy.json').read_text())['rows']['original']['updated_sha256']
old=json.loads((src/'records/flow-roll.json').read_text())
out=[]
with tempfile.TemporaryDirectory() as d,Listener(d+'/s') as server:
    cmd='source "$1"; exec /data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python -u "$2" "$3"'
    with (root/'logs/flow-original-sim.log').open('w') as log:
        child=subprocess.Popen(['bash','-c',cmd,'sim',str(src/'flow_simenv.sh'),str(src/'flow_physics.py'),d+'/s'],stdout=log,stderr=log)
        with server.accept() as conn:
            for seed in [42,43]:
                vid=root/'results'/f'flow-original-{seed}.mp4'
                conn.send(('start',seed,str(vid)))
                count=0;torch.manual_seed(88)
                while True:
                    msg=conn.recv()
                    if msg[0]=='done':break
                    _,cloud,state=msg
                    if not count:first=hashlib.sha256(cloud.tobytes()+state.tobytes()).hexdigest()
                    with torch.no_grad():ac=m.predict_action({'point_cloud':torch.from_numpy(cloud[None]),'agent_pos':torch.from_numpy(state[None])})['action'][0]
                    conn.send(ac.numpy());count+=1
                rec=dict(seed=seed,trained_weights_sha256=h,original_native=True,initial_observation_sha256=first,steps=msg[4],queries=count,success=msg[1],ever_achieved=msg[2],video=vid.name,video_sha256=hashlib.sha256(vid.read_bytes()).hexdigest(),compared_archival=[])
                saved=np.load(vid.with_suffix('.npz'))
                for v in old:
                    if v['seed']!=seed or v['train']!='cpu':continue
                    other=np.load(src/v['state_trajectory'])
                    assert first==v['initial_observation_sha256']
                    dact=np.abs(saved['actions']-other['actions'])
                    rec['compared_archival'].append(dict(evaluator=v['eval'],weights_same=True,success=v['success'],physics_steps=v['physics_steps'],actions_identical=np.array_equal(saved['actions'],other['actions']),max_action_diff=float(dact.max()),archival_video=v['video']))
                out.append(rec);print(rec,flush=True)
                (root/'results/flow-original-episodes.json').write_text(json.dumps(out,indent=2))
            conn.send('stop')
        assert child.wait()==0
