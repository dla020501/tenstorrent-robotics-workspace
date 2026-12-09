"""One matched ALOHA closed loop using the retained genuinely trained complete ACT weights and native LayerNorm."""
import argparse,hashlib,json,os,socket,subprocess,tempfile,time
from pathlib import Path
from multiprocessing.connection import Listener
import torch,numpy as np
from pilot import S,R,ACTPolicy,ACTConfig,PolicyFeature,FeatureType,NormalizationMode
import torch_xla
from torch_xla.debug.metrics import executed_fallback_ops
p=argparse.ArgumentParser();p.add_argument('variant');p.add_argument('tr',choices=['cpu','tt']);p.add_argument('ev',choices=['cpu','tt']);a=p.parse_args()
torch.set_num_threads(2)
base=R/'pilots'/a.variant
root=base/'evaluation';root.mkdir(exist_ok=True)
weights=R/'pilots'/'projection'/'cpu.pt' if a.tr=='cpu' else base/'tt.pt'
with weights.open('rb') as f:wh=hashlib.file_digest(f,'sha256').hexdigest()
cfg=json.loads((S/'downloads/act_aloha_sim_transfer_cube_human/config.json').read_text());cfg.pop('type');cfg.update(device='cpu',pretrained_backbone_weights=None)
for k in ['input_features','output_features']:cfg[k]={j:PolicyFeature(FeatureType(v['type']),tuple(v['shape'])) for j,v in cfg[k].items()}
cfg['normalization_mapping']={k:NormalizationMode(v) for k,v in cfg['normalization_mapping'].items()}
model=ACTPolicy(ACTConfig(**cfg));model.load_state_dict(torch.load(weights,weights_only=True),strict=True);model.eval()
device='cpu'
if a.ev=='tt':
 torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true','enable_const_eval':'false'});device=torch_xla.device()
model.to(device);tag=f'{a.tr}_{a.ev}'
def act(batch):
 with torch.no_grad():return model.predict_action_chunk({k:v.to(device) for k,v in batch.items()}).detach().cpu()
batches=torch.load(S/'generated/act_train_inputs.pt',weights_only=True)
fixed=torch.cat([act({k:v for k,v in b.items() if k.startswith('observation.')}) for b in batches])
assert fixed.dtype==torch.float32 and torch.isfinite(fixed).all()
np.save(root/(tag+'_fixed.npy'),fixed.numpy())
clip=root/(tag+'.mp4');env=dict(os.environ,MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1')
for k in ['PYTHONPATH','LD_LIBRARY_PATH']:env.pop(k,None)
with tempfile.TemporaryDirectory() as tmpdir:
 with Listener(tmpdir+'/s') as listener:
  listener._listener._socket.settimeout(2)
  with (root/(tag+'_sim.log')).open('w') as f:
   proc=subprocess.Popen([R/'act_full_sim.sh',tmpdir+'/s',clip],env=env,stdout=f,stderr=subprocess.STDOUT)
   try:
    while proc.poll() is None:
     try:conn=listener.accept();break
     except socket.timeout:continue
    else:raise RuntimeError(f'sim startup {proc.returncode}')
    with conn:
     start=time.monotonic();actions=[]
     while True:
      row=conn.recv()
      if row[0]=='done':break
      im,st=row[1:];b={'observation.images.top':torch.from_numpy(im.copy()).permute(2,0,1)[None].float()/255,'observation.state':torch.from_numpy(st.copy()).float()[None]};y=act(b)[0];assert y.shape==(100,14) and y.isfinite().all();actions.append(y.numpy().copy());conn.send(actions[-1])
     rec=dict(train=a.tr,evaluation=a.ev,physical_chip=os.getenv('TT_VISIBLE_DEVICES') if a.ev=='tt' else None,variant=a.variant,checkpoint_sha256=wh,fallback=executed_fallback_ops() if a.ev=='tt' else [],seconds=time.monotonic()-start,**row[1])
     assert rec['initial_observation_sha256']=='e8e838bc5900b7fd66dd40a5c03e2adf1392a97416d10165cd42a7c8371eb210'
     np.savez_compressed(root/(tag+'_actions.npz'),chunks=np.stack(actions))
     (root/(tag+'.json')).write_text(json.dumps(rec,indent=2)+'\n');print(rec)
    proc.wait(timeout=50);assert proc.returncode==0
   finally:
    if proc.poll() is None:proc.terminate();proc.wait()
