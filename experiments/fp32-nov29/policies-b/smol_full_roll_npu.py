"""An entire 250-step LIBERO episode using the trained expert's 117 FP32 vector projections on a physical Blackhole."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from sim_eval import evaluate
from tt_smolvla.model import load_policy
from tt_smolvla.data import BatchProcessor
from vector_backend import TTBackend,TTLinear
R=Path(__file__).resolve().parent
source=Path('/workspace/workspace/outputs/posttrain_libero')
p=argparse.ArgumentParser();p.add_argument('trained',choices=['cpu','tt']);arg=p.parse_args()
torch.set_num_threads(4);torch.manual_seed(372)
model=load_policy(source/'checkpoints/step_001000/pretrained_model')
s=torch.load(R/'generated'/f'smol_full_expert_{arg.trained}.pt',weights_only=True)
expected=json.loads((R/'results/smol_full_expert.json').read_text())
h=hashlib.sha256()
with torch.no_grad():
    for name,v in model.named_parameters():
        if v.requires_grad:
            v.copy_(s[name]);h.update(v.detach().contiguous().numpy().tobytes())
weight_checksum=h.hexdigest();assert weight_checksum==expected['arms'][arg.trained]['weight_sha256']
del s
backend=TTBackend();layers=[]
for name,parent in list(model.named_modules()):
    for key,layer in list(parent.named_children()):
        if isinstance(layer,torch.nn.Linear) and layer.weight.requires_grad:
            setattr(parent,key,TTLinear(layer,backend));layers.append(name+'.'+key)
assert layers==expected['layers']
proc=BatchProcessor(model,json.loads((source/'stats.json').read_text()));model.eval()
rng=torch.Generator().manual_seed(42)
def inputs(task,img,wrist,state,generator):
    def convert(pic):return torch.tensor(np.array(Image.fromarray(pic[:,::-1]).resize((128,128),Image.Resampling.BILINEAR)))[None]
    batch=proc(dict(task=[task],image=convert(img),image2=convert(wrist),state=torch.tensor(state)[None]))
    noise=torch.randn(1,model.config.chunk_size,model.config.max_action_dim,generator=generator)
    return batch,noise
def sha(t):return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
def predict(batch,noise):
    with torch.no_grad():return proc.unnormalize(model.predict_action_chunk(dict(batch),noise=noise)).clamp(-1,1).float()
fixture=np.load(R/'generated/smol_initial_fixture.npz')
base,noise0=inputs(str(fixture['task']),fixture['front'],fixture['hand'],fixture['state'],torch.Generator().manual_seed(42))
base_hashes={k:sha(v) for k,v in base.items()}
raw_hash=hashlib.sha256(b''.join(fixture[k].tobytes() for k in ['front','hand','state'])).hexdigest()
known=json.loads((R/'results/smol_full_expert_roll_cpu_cpu.json').read_text())['initial_observation_sha256']
assert raw_hash==known
backend.enabled=False
cpu_start=predict(base,noise0)
backend.enabled=True
trace=[]
fast=__import__('os').getenv('FP32_VECTOR_FAST')=='1'
original=R/'results'/f'smol_full_progress_{arg.trained}_tt.json'
original_rows=json.loads(original.read_text())['replans'] if fast and original.exists() else []
variant='_fast' if fast else ''
dest=R/'results'/f'smol_full_progress_{arg.trained}_tt{variant}.json'
values=[]
info=dict(contraction_algorithm='bit-reversed contiguous-halves with device-resident weights' if fast else 'adjacent pairs with transposed tiles',train=arg.trained,eval='tt',weight_sha256=weight_checksum,chip=__import__('os').environ['TT_VISIBLE_DEVICES'],layers=len(layers),noise_generator_seed=42,seed=7,init=0,horizon=10,denoising_steps=10,suite='libero_spatial',raw_initial_sha256=raw_hash,expected_processed_tensor_sha256=base_hashes,expected_noise_sha256=sha(noise0),replans=trace)
def save():dest.write_text(json.dumps(info,indent=2)+'\n')
save()
def action(task,img,wrist,state):
    batch,noise=inputs(task,img,wrist,state,rng)
    digests={k:sha(v) for k,v in batch.items()}
    if not trace:
        assert digests==base_hashes and sha(noise)==sha(noise0) and task==str(fixture['task'])
    before=backend.counts.copy();start=time.monotonic()
    y=predict(batch,noise);seconds=time.monotonic()-start
    assert torch.isfinite(y).all()
    calls=backend.counts['forward']-before['forward'];assert calls==1161
    rec=dict(control_start=len(trace)*10,seconds=seconds,calls=calls,obs_sha256=hashlib.sha256(b''.join(z.tobytes() for z in (img,wrist,state))).hexdigest(),noise_sha256=sha(noise),token_sha256=digests['observation.language.tokens'],action_sha256=sha(y[0,:10]))
    if not trace:
        err=(y-cpu_start).abs()
        rec['matched_cpu_mae']=float(err.mean(dtype=torch.float32));rec['matched_cpu_max']=float(err.max())
    if len(trace)<len(original_rows):
        ref=original_rows[len(trace)]
        assert all(rec[k]==ref[k] for k in ['obs_sha256','noise_sha256','token_sha256','action_sha256'])
        rec['exact_original_npu_replan']=True
    values.append(y[0].numpy().copy())
    np.savez_compressed(R/'generated'/f'smol_full_episode_actions_{arg.trained}_tt{variant}.npz',chunks=np.stack(values))
    trace.append(rec);save();print('replan',len(trace),seconds,flush=True)
    return y[0,:10].numpy()
try:
    row=evaluate(action,'libero_spatial');row.update(train=arg.trained,eval='tt',scope='All trainable expert projections: original complete 10-step denoising for every 10-action LIBERO replan; frozen VLM and noncontraction ops on host',tt_forward_calls=backend.counts['forward'],progress=dest.name,clip_series=__import__('os').environ['REPLAY_SERIES'],chip=info['chip'],weight_sha256=weight_checksum)
    (R/'results'/f'smol_full_expert_roll_{arg.trained}_tt.json').write_text(json.dumps(row,indent=2)+'\n')
    print(row,flush=True)
finally:backend.close()
