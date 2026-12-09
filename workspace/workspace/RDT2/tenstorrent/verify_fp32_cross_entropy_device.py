"""Independent FP32 CE losses and VJPs, actual full-vocab logits and tails."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from tenstorrent.fp32_cross_entropy import FP32CrossEntropy
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4);torch.manual_seed(20261105)
    assets=Path('/data/s2/minseok/rdt2-assets/evidence');root=assets/'vq_fp32_cross_entropy_device';root.mkdir(exist_ok=True)
    data=torch.load(assets/'vq_global_fp32_reference/evidence.pt',weights_only=True,mmap=True)
    paths=[Path(__file__),Path('tenstorrent/fp32_cross_entropy.py'),Path('tenstorrent/resident_program.py'),
        Path('tenstorrent/resident_expert.py'),*sorted(Path('tenstorrent/kernels').glob('fp32_ce_*.cpp')),
        *sorted(Path('tenstorrent/kernels').glob('resident_program*')),
        Path('/workspace/repos/tt-metal/tt-train/sources/ttml/metal/common/dataflow_utils.hpp')]
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,'cases':[],
        'thresholds':{'gradient_nrmse':0.0001,'gradient_cosine':0.9999999,'loss_atol':0.0001,'loss_rtol':0.00001},
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'original_cpu_gradient_gates_waived':False}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device();programs={}
        for index in range(4):
            if index==2:
                logits=torch.randn(7,513);labels=torch.tensor([0,1,127,255,256,511,512])
            else:
                micro=min(index,1);logits=data['selected_logits'][micro].reshape(33,152064).clone()
                labels=data['raw_inputs'][micro]['labels'][0,1:];labels=labels[labels!=-100]
                if index==3:logits.zero_()
            logits.requires_grad_();scale=0.375 if index==1 else 1.0
            expected=torch.nn.functional.cross_entropy(logits,labels);expected.backward(torch.tensor(scale))
            native=ttml.autograd.Tensor.from_numpy(logits.detach().reshape(1,1,*logits.shape).numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
            native.set_requires_grad(True)
            target=ttml.autograd.Tensor.from_numpy(labels.to(torch.uint32).reshape(1,-1).numpy(),ttnn.ROW_MAJOR_LAYOUT,ttnn.uint32)
            target.set_requires_grad(False)
            report['stage']=f'FP32 CE case {index}';result.write_text(json.dumps(report,indent=2))
            loss=FP32CrossEntropy.apply(native,target,programs)
            actual_loss=float(ttnn.to_torch(loss.get_value(ttml.autograd.PreferredPrecision.NATIVE)).reshape(-1)[0])
            if index==1:
                loss.set_grad(ttnn.full((1,1,1,1),scale,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device))
            loss.backward(False)
            assert native.get_grad().dtype==ttnn.float32
            actual=ttnn.to_torch(native.get_grad()).reshape_as(logits)
            a,b=actual.double().flatten(),logits.grad.double().flatten()
            record={'index':index,'shape':list(logits.shape),'upstream_scale':scale,
                'uses_default_backward_seed':index!=1,'loss':actual_loss,'cpu_loss':float(expected.detach()),
                'gradient_nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
                'gradient_cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30))}
            report['cases'].append(record);print(record,flush=True)
            torch.save({'actual_gradient':actual,'expected_gradient':logits.grad,'loss':actual_loss},root/f'case_{index}.pt')
            result.write_text(json.dumps(report,indent=2));context.reset_graph()
        report['passed']=all(c['gradient_nrmse']<=0.0001 and c['gradient_cosine']>=0.9999999 and
            abs(c['loss']-c['cpu_loss'])<=0.0001+0.00001*abs(c['cpu_loss']) for c in report['cases'])
        report['stage']='complete' if report['passed'] else 'FP32 CE numerical gate remains open'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    assert report['passed'],report['cases']


if __name__=='__main__':main()
