"""Full resident FM: preserved BF16 regression and independent FP32 VJPs on PCI 5."""
import gc
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

import torch
import ttnn
import ttml
from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.checkpoint_layout import from_ttml_layout
from tenstorrent.verify_fusion_device import device_handles


def fixture(data,cfg,device,dtype):
    leaves=[ttml.autograd.Tensor.from_numpy(data[name].float().reshape(shape).numpy(),ttnn.TILE_LAYOUT,dtype)
        for name,shape in [('state',(1,1,1,cfg['state_dim'])),('actions',(1,1,24,20)),('noise',(1,1,24,20))]]
    time=ttnn.from_torch(data['timestep'].reshape(1,1,1,1),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
    cache=[tuple(ttml.autograd.Tensor.from_numpy(torch.nn.functional.pad(v.float(),(0,0,0,32-v.shape[-2])).numpy(),
        ttnn.TILE_LAYOUT,dtype) for v in pair) for pair in data['cache']]
    mask=torch.nn.functional.pad(data['mask'].float(),(0,32-data['mask'].shape[-1]))
    mask=mask.reshape(1,1,1,32).expand(1,1,32,32).contiguous()
    return leaves,time,cache,ttml.autograd.Tensor.from_numpy(mask.numpy(),ttnn.TILE_LAYOUT,dtype)


def error(actual,expected):
    a,b=actual.double().flatten(),expected.double().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return {'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
        'cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30)),'max_abs':float((a-b).abs().max())}


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/fm_fp32_resident')
    baseline=Path('/data/s2/minseok/rdt2-assets/evidence/fm_resident_expert_training')
    source=Path('outputs/tenstorrent/checkpoint')
    cfg=json.loads((source/'source.json').read_text())['config']
    weights=torch.load((source/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,'watcher_enabled':True,
        'thresholds':{'fp32_forward_nrmse':1e-4,'fp32_gradient_nrmse':1e-3,'fp32_gradient_cosine':0.999999},
        'original_bf16_cpu_gradient_gates_waived':False,'cases':[],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),*[Path('tenstorrent')/n for n in ['ttml_fm.py','ttml_ops.py','resident_program.py','resident_expert.py',
             'resident_block.py','projected_attention.py','modulated_ffn.py']],*sorted(Path('tenstorrent/kernels').glob('resident_program*'))]}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        for dtype in [ttnn.bfloat16,ttnn.float32]:
            bf16=dtype==ttnn.bfloat16
            label='bf16_regression' if bf16 else 'fp32_independent'
            data=torch.load(baseline/'cpu_evidence.pt' if bf16 else root/'cpu.pt',weights_only=True,mmap=True)
            expected=torch.load(baseline/'device_evidence.pt',weights_only=True) if bf16 else data
            gradients=torch.load(baseline/'gradients.pt',weights_only=True,mmap=True)['actual'] if bf16 else data['gradients']
            model=TTMLFMExpert(cfg,weights,dtype=dtype)
            leaves,time_value,cache,mask=fixture(data,cfg,device,dtype)
            report['stage']=label+' forward';result.write_text(json.dumps(report,indent=2))
            loss=model.loss(*leaves,time_value,cache,mask)
            prediction=torch.from_numpy(model.trace['prediction'].to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE)).reshape(1,24,20)
            actual_loss=torch.from_numpy(loss.to_numpy(ttnn.float32)).reshape(())
            ref=expected['actual_forward'] if bf16 else expected['prediction']
            case={'name':label,'forward':error(prediction,ref),'loss':float(actual_loss),'gradient_errors':{}}
            report['cases'].append(case)
            target=torch.from_numpy(model.trace['loss_target'].to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE)).reshape(1,24,20)
            target_ref=(data['actions']-data['noise']).float()
            case['target_bitwise_exact']=torch.equal(target,target_ref)
            assert case['target_bitwise_exact'],error(target,target_ref)
            if bf16:
                case['forward_bitwise_exact']=torch.equal(prediction,ref)
                case['loss_bitwise_exact']=torch.equal(actual_loss,expected['actual_loss'])
                assert case['forward_bitwise_exact'] and case['loss_bitwise_exact'],case
            else:
                case['blocks']=[error(torch.from_numpy(model.trace[f'block_{i}'].to_numpy(ttnn.float32)).reshape(1,32,1024)[:,:28],v)
                    for i,v in enumerate(data['blocks'])]
            report['stage']=label+' backward';result.write_text(json.dumps(report,indent=2))
            loss.backward(False)
            names={name for name,p in model.parameters.items() if p.is_grad_initialized()}
            assert names==set(gradients) and len(names)==250
            actual_gradients={}
            for name in sorted(names):
                tensor=model.parameters[name].get_grad()
                assert tensor.dtype==dtype,(name,tensor.dtype)
                grad=from_ttml_layout(name,ttnn.to_torch(tensor),model.original_shapes[name],model.kv_heads,model.head_dim)
                actual_gradients[name]=grad
                case['gradient_errors'][name]=error(grad,gradients[name])
            if bf16:
                case['gradient_bitwise_failures']=[name for name,v in actual_gradients.items() if not torch.equal(v,gradients[name])]
                case['passed']=not case['gradient_bitwise_failures']
            else:
                case['gradient_gate_failures']=[name for name,e in case['gradient_errors'].items() if e['nrmse']>1e-3 or e['cosine']<0.999999]
                case['passed']=not case['gradient_gate_failures'] and case['forward']['nrmse']<=1e-4
                torch.save({'prediction':prediction,'loss':actual_loss,'gradients':actual_gradients},root/'device.pt')
            result.write_text(json.dumps(report,indent=2));print(label,case['passed'],case['forward'],flush=True)
            assert case['passed'],label
            context.reset_graph()
            del model,leaves,time_value,cache,mask,loss,data,expected,gradients,actual_gradients,tensor
            gc.collect()
        report['passed']=True;report['stage']='complete'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print('Full FM BF16 regression and FP32 independent gradients passed.',flush=True)


if __name__=='__main__':main()
