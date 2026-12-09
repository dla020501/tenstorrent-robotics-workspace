"""Use unmodified LeRobot ACT on CPU with exactly the state dictionaries previously run through the skill port."""
from pathlib import Path
from multiprocessing.connection import Listener
import hashlib,json,os,socket,subprocess,tempfile
import numpy as np
import torch
import act_reference as ref
root=Path(__file__).resolve().parent
prior=Path('/data/s2/minseok/fp32-nov29/tasks')
checkpoint=ref.root/'downloads/act_aloha_sim_transfer_cube_human'
torch.set_num_threads(4);rows=[]
for tag in ['release','cpu','tt']:
    scope='act-release' if tag=='release' else 'act-full'
    saved=prior/scope/(tag+'.pt')
    arm=json.loads((prior/scope/'rollout.json').read_text());assert hashlib.sha256(saved.read_bytes()).hexdigest()==arm['checkpoint_sha256'][tag]
    model=ref.configured(checkpoint)
    model.load_state_dict(torch.load(saved,weights_only=True,map_location='cpu'))
    model.eval()
    vid=root/'results'/('act-original-'+tag+'.mp4')
    with tempfile.TemporaryDirectory() as td, Listener(td+'/s') as server:
        ev=dict(os.environ,MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1')
        for k in ('PYTHONPATH','LD_LIBRARY_PATH'):ev.pop(k,None)
        with (root/'logs'/('act-sim-'+tag+'.log')).open('w') as log:
            proc=subprocess.Popen(['bash',str(prior/'act_full_sim.sh'),td+'/s',str(vid)],env=ev,stdout=log,stderr=log)
            with server.accept() as conn,torch.no_grad():
                while True:
                    msg=conn.recv()
                    if msg[0]=='done':break
                    _,im,st=msg
                    x=torch.from_numpy(im.copy()).permute(2,0,1)[None].float()/255
                    states=torch.tensor(st.copy(),dtype=torch.float32)[None]
                    conn.send(model.predict_action_chunk({'observation.images.top':x,'observation.state':states})[0].numpy())
            assert proc.wait(timeout=90)==0
    rec=dict(weights=tag,checkpoint_sha256=arm['checkpoint_sha256'][tag],original_cpu=msg[1],video_sha256=hashlib.sha256(vid.read_bytes()).hexdigest(),archived_skill=[])
    for r in arm['rollouts']:
        if r['train']!=tag:continue
        assert r['initial_observation_sha256']==msg[1]['initial_observation_sha256']
        rec['archived_skill'].append(r)
    rows.append(rec);(root/'results/act-original-rollouts.json').write_text(json.dumps(rows,indent=2));print(tag,msg[1]['success'],msg[1]['max_reward'],flush=True)
