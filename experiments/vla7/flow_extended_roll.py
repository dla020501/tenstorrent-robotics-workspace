import os,subprocess,tempfile,hashlib
from multiprocessing.connection import Listener
from flow_trial import *
import time
m=make().eval()
output=output.parent/'flow_extended_rollout.json'
res={'scope':'4 crossed evaluations after 128 full-policy updates from random initialization. Original Adroit Hammer simulator.','rollouts':[]}
with tempfile.TemporaryDirectory(dir='/tmp') as d,Listener(d+'/s') as ln:
    sim=subprocess.Popen(['bash','-c','source flow_simenv.sh && exec /data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python flow_physics.py "$1"','sim',d+'/s'],cwd=root,stdout=open(root/'logs/flow_extended_physics.log','w'),stderr=subprocess.STDOUT)
    try:
        with ln.accept() as conn:
            for tr,ev in [('cpu','cpu'),('tt','tt'),('cpu','tt'),('tt','cpu')]:
                be.enabled=ev=='tt';m.load_state_dict(torch.load(root/'generated'/('flow-extended-'+tr+'.pt'),map_location='cpu',weights_only=True))
                torch.manual_seed(88);conn.send('start');n=0;start=time.monotonic()
                while True:
                    row=conn.recv()
                    if row[0]=='done':break
                    _,cloud,st=row
                    if not n:digest=hashlib.sha256(cloud.tobytes()+st.tobytes()).hexdigest()
                    with torch.no_grad():a=m.predict_action({'point_cloud':torch.from_numpy(cloud[None]),'agent_pos':torch.from_numpy(st[None])})['action'][0]
                    conn.send(a.tolist());n+=1
                res['rollouts'].append(dict(train=tr,eval=ev,success=row[1],ever_achieved=row[2],steps=row[3],policy_calls=n,initial_sha256=digest,seconds=time.monotonic()-start));output.write_text(json.dumps(res,indent=2));print(res['rollouts'][-1])
            conn.send('stop')
    finally:
        sim.terminate();sim.wait()
be.close()
