"""Independent original-model FP32 Math attention oracle; NPU access denied."""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from models.rdt_runner import RDTRunner


def capture_block(trace,module,args,output):
    trace.append(output.detach().clone())


def main():
    from functools import partial
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/fm_fp32_resident')
    source=Path('outputs/tenstorrent/checkpoint')
    cfg=json.loads((source/'source.json').read_text())['config']
    weights_path=Path((source/'weights_path.txt').read_text())
    weights=torch.load(weights_path,weights_only=True,mmap=True,map_location='cpu')
    inputs=torch.load('/data/s2/minseok/rdt2-assets/evidence/fm_resident_expert_training/cpu_evidence.pt',weights_only=True)
    model=RDTRunner(cfg['action_dim'],cfg['pred_horizon'],
        {k:cfg[k] for k in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
        cfg['act_pos_emb_config'],state_dim=cfg['state_dim'],dtype=torch.float32)
    model.load_state_dict({name:value.float() for name,value in weights.items()},strict=True,assign=True)
    trace=[]
    for block in model.model.blocks:block.register_forward_hook(partial(capture_block,trace))
    data={name:inputs[name].float() for name in ['state','actions','noise','timestep']}
    data['cache']=[tuple(v.float() for v in pair) for pair in inputs['cache']]
    data['mask']=inputs['mask']
    time=data['timestep'].reshape(1,1,1)
    noisy=data['actions']*time+data['noise']*(1-time)
    with sdpa_kernel(SDPBackend.MATH):
        prediction=model.predict_velocity(None,data['cache'],data['mask'],None,data['state'],noisy,data['timestep'])
        loss=torch.nn.functional.mse_loss(prediction,data['actions']-data['noise'])
        loss.backward()
    gradients={name:p.grad.detach() for name,p in model.named_parameters() if p.grad is not None}
    assert len(gradients)==250 and all(torch.isfinite(v).all() for v in gradients.values())
    data.update(prediction=prediction.detach(),loss=loss.detach(),blocks=trace,gradients=gradients)
    torch.save(data,root/'cpu.pt')
    report={'passed':True,'npu_executions':0,'scope':__doc__,'dtype':'float32','attention':'SDPBackend.MATH',
        'checkpoint':str(weights_path),'checkpoint_values':'Original checkpoint cast to FP32, no additional BF16 quantization',
        'inputs':'Same saved fixture as BF16 audit, promoted to FP32 before noise mixing and target subtraction',
        'parameter_values':sum(p.numel() for p in model.parameters()),'gradient_tensors':len(gradients),
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),Path('models/rdt_runner.py'),*sorted(Path('models/rdt').glob('*.py'))]}}
    (root/'cpu_result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
