from policy import *
from hashlib import sha256
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('arm',choices=['initial','tt'])
parser.add_argument('indices',nargs='+',type=int)
args=parser.parse_args()
fc=head.model.fc2
if args.arm=='tt':
    w=torch.load(root/'trained-tt.pt',weights_only=True);fc.load_state_dict(w)
run=root/('roll-'+args.arm+'-'+str(args.indices[0]));run.mkdir(exist_ok=True)
os.environ['FP32_RUN']=str(run)
rows=[]
for index in args.indices:
    os.environ['ROLLOUT_INIT']=str(index)
    os.environ['REPLAY_SERIES']=f'extended-{args.arm}-{index}'
    torch.manual_seed(66)
    row=evaluate(action,'libero_object')
    rows.append(dict(index=index,evaluator='CPU default',weights=args.arm,**row))
    (run/'rows.json').write_text(json.dumps(rows,indent=2))
    print(index,row['success'],row['steps'],flush=True)
