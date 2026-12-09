import subprocess,tempfile
from multiprocessing.connection import Listener
from flow import *
m,head=build()
out=[]
with tempfile.TemporaryDirectory(dir='/tmp') as td,Listener(td+'/s') as server:
    cmd='source "$1"; exec /data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python -u "$2" "$3"'
    with (ROOT/'logs/flow-physics.log').open('w') as log:
        child=subprocess.Popen(['bash','-c',cmd,'sim',str(ROOT/'flow_simenv.sh'),str(ROOT/'flow_physics.py'),td+'/s'],stdout=log,stderr=log)
        with server.accept() as conn:
            for seed in (42,43):
                for train,ev in [('cpu','cpu'),('cpu','tt'),('tt','cpu'),('tt','tt')]:
                    head.load_state_dict(torch.load(ROOT/'weights'/('flow-'+train+'.pt'),weights_only=True))
                    be.enabled=ev=='tt';torch.manual_seed(88)
                    vp=ROOT/'videos'/f'flow-{train}-{ev}-seed{seed}.mp4'
                    conn.send(('start',seed,str(vp)));calls=0
                    while True:
                        row=conn.recv()
                        if row[0]=='done':break
                        _,cloud,st=row
                        if not calls:h=hashlib.sha256(cloud.tobytes()+st.tobytes()).hexdigest()
                        with torch.no_grad():action=fp(m.predict_action({'point_cloud':torch.from_numpy(cloud[None]),'agent_pos':torch.from_numpy(st[None])})['action'][0])
                        conn.send(action.numpy());calls+=1
                    out.append(dict(train=train,eval=ev,seed=seed,initial_observation_sha256=h,success=row[1],ever_achieved=row[2],
                       action_decisions=row[3],physics_steps=row[4],policy_queries=calls,video=str(vp.relative_to(ROOT)),state_trajectory=str(vp.with_suffix('.npz').relative_to(ROOT))))
                    save('flow-roll',out);print(out[-1],flush=True)
            conn.send('stop')
        assert child.wait(timeout=30)==0
be.close()
