"""Actual upstream HumanVLA get_action: original CPU, original device, custom action-head device."""
from pathlib import Path
import hashlib,sys,json,traceback,os
import torch
D=Path(__file__).resolve().parent;src=Path('/data/s2/minseok/vla7/src/HumanVLA');weights=Path('/data/s2/minseok/vla7/downloads/HumanVLA/student.pth')
sys.path.extend(['/workspace/workspace/.venv/lib/python3.12/site-packages',str(src),'/workspace/workspace'])
from omegaconf import OmegaConf
from models.dagger.vla_network import VLANetwork
arm=sys.argv[1];torch.set_num_threads(4)
r={'arm':arm,'scope':'Complete unmodified HumanVLA VLANetwork.get_action on actual author egocentric demonstration frame at 2s and its task text (training-mean proprioception, zero previous action); second batch element uses real OMOMO 011 frame 24 motion/proprioception, no RGB/text, supervised next-joint target. Only last actor layer learns. No camera-in-simulator rollout. Hybrid has original CPU policy/host SGD and only its action readout forward/weight gradient on NPU.'}
try:
 cfg=OmegaConf.load(src/'cfg/student_rearrangement.yaml').student_network;cfg.prop_dim=223;cfg.text_dim=768
 model=VLANetwork(cfg).eval().requires_grad_(False);model.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu')['weight']);head=model.actor_mlp[-1];head.requires_grad_(True)
 cpu=torch.device('cpu');dev=cpu
 if arm!='cpu':
  import torch_xla
  from torch_xla.debug.metrics import executed_fallback_ops
  from linkcheck import check
  if arm=='native':dev=torch_xla.device()
  else:
   from tt_smolvla.tt_backend import TTLinear
   from smol_head import HeadBackend
   head=TTLinear(head,HeadBackend());model.actor_mlp[-1]=head
 model.to(dev);q=torch.load(D/'fixtures/human-original-input.pt',weights_only=True);obs={k:v.to(dev) for k,v in q['obs'].items()}
 r['inputs']={k:hashlib.sha256(v.detach().contiguous().numpy().tobytes()).hexdigest() for k,v in q['obs'].items()}
 r['stage']='official visual/proprioceptive get_action';pred=model.get_action(obs);out=pred.detach().cpu();r['stage']='supervised motion backward';loss=(pred[1]-q['target'].to(dev)).square().mean();r['loss']=float(loss.detach().cpu());loss.backward();g=head.weight.grad.detach().cpu();r['grad_l2']=float(g.norm());r['stage']='SGD update';torch.optim.SGD(head.parameters(),lr=.001,foreach=False).step();w=head.weight.detach().cpu()
 if arm=='cpu':torch.save({'pred':out,'grad':g,'weight_after':w},D/'work/human-full-ref.pt')
 base=torch.load(D/'work/human-full-ref.pt',weights_only=True);r['error']={}
 for k,a,b in [('camera_action',out[0],base['pred'][0]),('motion_action',out[1],base['pred'][1]),('grad',g,base['grad']),('weight_after',w,base['weight_after'])]:r['error'][k]={'max':float((a-b).abs().max()),'mae':float((a-b).abs().mean())}
 r['status']='completed'
except Exception as ex:r.update(status='error',exception=type(ex).__name__,message=str(ex)[:1400]);traceback.print_exc()
if arm!='cpu' and 'torch_xla' in globals():
 try:r.update(pcie=check(),fallback=executed_fallback_ops())
 except Exception as ex:r['hardware_check_error']=str(ex)
(D/'results'/f'human-full-{arm}.json').write_text(json.dumps(r,indent=2,allow_nan=False));print(r)
