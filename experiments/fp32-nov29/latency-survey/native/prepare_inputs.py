"""Recreate timing fixtures from the seven measured hidden states and the OpenVLA LM head shard."""
import argparse, json
from pathlib import Path
import torch
from safetensors import safe_open
parser=argparse.ArgumentParser()
parser.add_argument('checkpoint',type=Path,help='Public OpenVLA LIBERO Spatial checkpoint folder with shard index and LM head shard')
parser.add_argument('hidden',type=Path,help='openvla-hidden.pt from the public latency fixtures ZIP')
parser.add_argument('output',type=Path)
args=parser.parse_args()
key='language_model.lm_head.weight'
base=args.checkpoint.resolve()
shard=json.loads((base/'model.safetensors.index.json').read_text())['weight_map'][key]
with safe_open(base/shard,framework='pt',device='cpu') as f:
    w=f.get_tensor(key)
x=torch.load(args.hidden,weights_only=True,map_location='cpu')
assert x.shape==(7,4096) and w.shape==(32064,4096)
args.output.mkdir(exist_ok=True,parents=True)
torch.save({'hidden':x,'action_rows':w[31744:32000].float().contiguous()},args.output/'head_inputs.pt')
(args.output/'cpu_fp32.json').write_text(json.dumps({'checkpoint':str(base)}))
