import torch,subprocess,sys,tempfile,json,hashlib
from multiprocessing.connection import Listener
from pathlib import Path
d=Path(__file__).resolve().parent;src=Path('/data/s2/minseok/vla7/src/FlowPolicy/third_party/VRL3')
sys.path.insert(0,str(src/'src'))
from vrl3_agent import VRL3Agent
ck=src/'vrl3_ckpts/vrl3_hammer.pt'
agent=torch.load(ck,map_location='cpu',weights_only=False)['agent'];agent.to('cpu');agent.train(False)
torch.set_num_threads(2)
with tempfile.TemporaryDirectory() as td,Listener(td+'/s') as srv:
    cmd='source "$1"; exec /data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python -u "$2" "$3"'
    with (d/'logs/expert-control-sim.log').open('w') as log:
        child=subprocess.Popen(['bash','-c',cmd,'sim',str(d/'flow_simenv.sh'),str(d/'expert_sim.py'),td+'/s'],stdout=log,stderr=log)
        with srv.accept() as con:
            arr=[]
            while True:
                msg=con.recv()
                if msg is None:break
                if msg[0]=='done':arr.append(msg[1]);continue
                with torch.no_grad():a=agent.act(msg[1],step=0,eval_mode=True,obs_sensor=msg[2])
                con.send(a)
        assert child.wait(timeout=30)==0
with ck.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
(d/'records/flow-expert-control.json').write_text(json.dumps(dict(label='Separate published VRL3 expert from the author repository, no FlowPolicy weights; CPU-positive-control on exactly matching initial qpos in the Adroit harness.',checkpoint=h,rows=arr),indent=2))
