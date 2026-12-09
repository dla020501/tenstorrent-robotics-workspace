from pathlib import Path
import json
import torch
from safetensors import safe_open
R=Path(__file__).resolve().parent
report={}
for name in ('groot','octo','dream','smol'):
    sd={m:torch.load(R/'generated'/f'{name}_{m}.pt',weights_only=True) for m in ('cpu','tt')}
    if name=='smol':
        with safe_open('/workspace/workspace/outputs/posttrain_libero/checkpoints/step_001000/pretrained_model/model.safetensors',framework='pt',device='cpu') as f:
            init={k:f.get_tensor('model.action_out_proj.'+k) for k in sd['cpu']}
    elif name=='dream':
        full=torch.load(R/'downloads/DreamVLA/libero_obj_94.pth',weights_only=True,mmap=True,map_location='cpu')['model_state_dict']
        init={k:next(v for n,v in full.items() if n.endswith('action_model.net.final_layer.linear.'+k)) for k in sd['cpu']}
    else:init={k:torch.zeros_like(v) for k,v in sd['cpu'].items()}
    def flat(d):return torch.cat([d[k].detach().float().reshape(-1) for k in sorted(d)])
    original=flat(init);host=flat(sd['cpu']);npu=flat(sd['tt']);delta=host-npu
    def compare(d):return {'l2':float(torch.linalg.vector_norm(d)),'mae':float(d.abs().mean(dtype=torch.float32)),'max':float(d.abs().max()),'changed_elements':int(d.count_nonzero())}
    report[name]=dict(trainable=original.numel(),all_finite=bool(torch.isfinite(host).all() and torch.isfinite(npu).all()),dtype='float32',host_vs_initial=compare(host-original),npu_vs_initial=compare(npu-original),trained_cpu_vs_trained_npu=compare(delta))
(R/'checkpoint_measure.json').write_text(json.dumps(report,indent=2)+'\n')
