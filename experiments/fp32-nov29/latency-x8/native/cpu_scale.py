"""Re-time the FP32 projection baseline at 8, 16 or all 32 physical cores. No NPU work."""
import argparse, hashlib, json, os, statistics, time
from pathlib import Path
import torch
from safetensors import safe_open

parser=argparse.ArgumentParser()
parser.add_argument('threads',type=int)
parser.add_argument('--fixtures',type=Path,default=Path('/data/s2/minseok/fp32-nov29/openvla'))
args=parser.parse_args()
torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
torch.set_float32_matmul_precision('highest')
torch.manual_seed(9322)
here=Path(__file__).resolve().parent
original=json.loads((here/'results.json').read_text())['results']
r={'cpu_affinity':sorted(os.sched_getaffinity(0)),'torch':torch.__version__,'threads':torch.get_num_threads(),'results':{}}
def digest(t):
    return hashlib.sha256(memoryview(t.contiguous().view(torch.uint8).numpy())).hexdigest()
def measure(k,x,w):
    assert digest(x)==original[k]['inputs'][0]['sha256']
    assert digest(w)==original[k]['weight_sha256']
    durations=[]
    for block in range(3):
        for _ in range(6):torch.nn.functional.linear(x,w)
        for _ in range(25):
            start=time.perf_counter_ns()
            y=torch.nn.functional.linear(x,w)
            durations.append((time.perf_counter_ns()-start)/1000)
            del y
    s=sorted(durations)
    r['results'][k]={'n':len(s),'p50_us':statistics.median(s),'p95_us':s[70]+0.3*(s[71]-s[70]),'samples_us':durations}
    print(k,r['results'][k]['p50_us'],flush=True)
for n in (32,256,1024,2048):
    x=torch.randn(n,n);w=torch.randn(n,n)/n**0.5
    measure('mm'+str(n),x,w)
d=torch.load(args.fixtures/'head_inputs.pt',weights_only=True)
measure('openvla_action',d['hidden'],d['action_rows'])
base=Path(json.loads((args.fixtures/'cpu_fp32.json').read_text())['checkpoint'])
key='language_model.lm_head.weight';shard=json.loads((base/'model.safetensors.index.json').read_text())['weight_map'][key]
with safe_open(base/shard,framework='pt',device='cpu') as f:w=f.get_tensor(key).float()
measure('openvla_vocab',d['hidden'],w)
(here/('cpu-'+str(args.threads)+'.json')).write_text(json.dumps(r))
