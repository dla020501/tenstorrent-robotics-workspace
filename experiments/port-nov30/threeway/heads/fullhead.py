"""Original author action head vs the head with only the verified last projection implemented on TT."""
import hashlib,json,sys,os,types,traceback
from pathlib import Path
import torch
from torch import nn
base=Path(__file__).parent;demo=base.parents[1]/'demo'
name,arm=sys.argv[1:]
torch.set_num_threads(6);torch.set_float32_matmul_precision('highest')
tree={'adapter_torch':'VLA-Adapter','merge_tall':'MergeVLA','oft_torch':'openvla-oft'}[name]
src=demo/'src'/tree
for n in ['prismatic','prismatic.models','prismatic.vla']:
 mod=types.ModuleType(n);mod.__path__=[str(src/n.replace('.','/'))];sys.modules[n]=mod
from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.projectors import ProprioProjector
sys.path.insert(0,str(demo))
from vector_backend import TTLinear,TTBackend
from hardware import attest_worker
report=dict(model=name,arm=arm,scope='Author complete action head on a real 2-camera frozen-VLM feature; L1 with only final original projection trainable; previous merged checkpoint construction kept fixed for MergeVLA. All three use same native inference-mode head function and target.')
record=base/(name+'-'+arm+'.json')
def save():record.write_text(json.dumps(report,indent=2))
def digest(t):return hashlib.sha256(t.contiguous().detach().cpu().numpy().tobytes()).hexdigest()
try:
 r=torch.load(base/(name+'-features.pt'),weights_only=True)
 params=torch.load(base/(name+'-head.pt'),weights_only=True,mmap=True)
 width=4096 if name=='oft_torch' else 896
 args=dict(input_dim=width,hidden_dim=width,action_dim=7)
 if name=='adapter_torch':args['use_pro_version']=True
 model=L1RegressionActionHead(**args);model.load_state_dict(params['head']);model=model.float().eval().requires_grad_(False)
 prop=ProprioProjector(llm_dim=width,proprio_dim=8);prop.load_state_dict(params['proprio']);prop=prop.float().eval().requires_grad_(False)
 assert type(model.model.fc2) is nn.Linear
 report.update(source_sha256=hashlib.sha256((src/'prismatic/models/action_heads.py').read_bytes()).hexdigest(),features_sha256=digest(r['h']),target_sha256=digest(r['y']),proj_weight_sha256=digest(model.model.fc2.weight),nparams=sum(p.numel() for p in model.parameters()))
 dev=torch.device('cpu')
 if arm=='native-tt':
  import torch_xla
  from torch_xla.debug.metrics import executed_fallback_ops
  dev=torch_xla.device()
  report['stage']='place author action head and proprio projector on device';save()
  model.to(dev);prop.to(dev)
 elif arm=='skill-tt':
  be=TTBackend();model.model.fc2=TTLinear(model.model.fc2,be)
 layer=model.model.fc2;layer.requires_grad_(True);x=r['h'].to(dev)
 if name!='oft_torch':pr=r['pr'].to(dev)
 report['stage']='author head.predict_action forward';save()
 with torch.enable_grad():
  y=model.predict_action(x) if name=='oft_torch' else model.predict_action(x,proprio=pr,proprio_projector=prop)
  loss=(y-r['y'].reshape(y.shape).to(dev)).abs().mean()
  report.update(loss=float(loss.detach().cpu()),finite=bool(torch.isfinite(y.detach().cpu()).all()),output_shape=list(y.shape))
  report['stage']='original L1 backward and optimizer';save()
  opt=torch.optim.SGD(layer.parameters(),lr=1e-5);loss.backward()
  grad=layer.weight.grad.detach().cpu().clone();opt.step();w1=layer.weight.detach().cpu().clone()
  torch.save({'output':y.detach().cpu(),'dw':grad,'w_after':w1},base/(name+'-'+arm+'.pt'))
  report.update(stage='complete',grad_finite=bool(torch.isfinite(grad).all()),changed=int((w1!=r['weight']).sum()),original_cpu_reference_output_max=float((y.detach().cpu()-r['pred'].reshape(y.shape)).abs().max()))
 if arm=='native-tt':attest_worker(Path(os.environ['FP32_RUN']));report.update(hardware=json.loads((Path(os.environ['FP32_RUN'])/'hardware.json').read_text()),fallback=executed_fallback_ops())
 elif arm=='skill-tt':
  be.close();report.update(worker=json.loads((Path(os.environ['FP32_RUN'])/'worker.json').read_text()),hardware=json.loads((Path(os.environ['FP32_RUN'])/'hardware.json').read_text()))
 save()
except Exception as e:
 report.update(error_type=type(e).__name__,error=str(e)[:2500]);save();traceback.print_exc();sys.exit(1)
