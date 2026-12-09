"""Real-image complete vision VJPs: native BF16 regression and independent FP32."""
import gc
import hashlib
import json
import os
import time
from functools import partial
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

import torch
import ttnn
import ttml
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig
from tenstorrent.ttml_qwen_vision import TTMLQwenVision
from tenstorrent.staged_vision import StagedQwenVision
from tenstorrent.verify_fusion_device import device_handles


def error(actual,expected):
    a,b=actual.double().flatten(),expected.double().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return {'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
        'cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30)),'max_abs':float((a-b).abs().max())}


def record_callback(calls):calls.append(True)


def main(staged=False):
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence')/('qwen_vision_staged_fp32' if staged else 'qwen_vision_fp32');root.mkdir(exist_ok=True)
    assets=Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    baseline=Path('/data/s2/minseok/rdt2-assets/evidence/qwen_vision_device_original')
    config=Qwen2_5_VLConfig.from_pretrained(assets,local_files_only=True).vision_config
    index=json.loads((assets/'model.safetensors.index.json').read_text())['weight_map']
    weights={}
    for shard in sorted({v for k,v in index.items() if k.startswith('visual.')}):
        with safe_open(assets/shard,framework='pt',device='cpu') as stream:
            for key in stream.keys():
                if key.startswith('visual.'):weights[key.removeprefix('visual.')]=stream.get_tensor(key)
    paths=[Path(__file__),*[Path('tenstorrent')/n for n in ['vision_fp32.py','ttml_qwen_vision.py','ttml_attention.py',
        'resident_program.py','resident_expert.py','sfpu_linear.py']],*sorted(Path('tenstorrent/kernels').glob('resident_program*')),
        Path('/workspace/repos/tt-metal/tt-train/sources/ttml/models/common/transformer_common.hpp'),
        Path('/workspace/repos/tt-metal/tt-train/sources/ttml/autograd/callback.cpp'),
        Path('/workspace/state/rdt2/metal-build/tt-train/sources/ttml/_ttml.abi3.so')]
    if staged:paths.extend([Path('tenstorrent/staged_vision.py'),Path('tenstorrent/staged_bilateral_matmul.py'),
        *sorted(Path('tenstorrent/kernels/staged_bilateral_matmul').glob('*.cpp'))])
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,'watcher_enabled':True,
        'parameter_values':sum(v.numel() for v in weights.values()),'thresholds':{'forward_nrmse':1e-4,
        'gradient_nrmse':1e-3,'gradient_cosine':0.999999,'pixel_gradient_nrmse':1e-3},'cases':[],
        'original_bf16_gradient_gates_waived':False,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        for dtype in ([ttnn.float32] if staged else [ttnn.bfloat16,ttnn.float32]):
            bf16=dtype==ttnn.bfloat16
            label='bf16_regression' if bf16 else 'fp32_independent'
            reference=Path('/data/s2/minseok/rdt2-assets/evidence')/('qwen_vision_reference_original' if bf16 else 'qwen_vision_reference_fp32')
            e=torch.load(reference/'evidence.pt',weights_only=True,mmap=True,map_location='cpu')
            gold=torch.load(baseline/'gradients.pt',weights_only=True,mmap=True,map_location='cpu') if bf16 else None
            case={'name':label,'parameter_errors':{}};report['cases'].append(case)
            model=(StagedQwenVision if staged else TTMLQwenVision)(config,weights,dtype=dtype)
            inputs=list(model.prepare_inputs(e['pixel_values'],e))
            pixels=inputs[0];callback_calls=[]
            inputs[0]=ttml.autograd.callback(pixels,partial(record_callback,callback_calls))
            assert inputs[0].get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype==dtype
            report['stage']=label+' full 32-block forward';result.write_text(json.dumps(report,indent=2))
            prediction=model.forward(*inputs)
            actual=torch.from_numpy(prediction.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE)).reshape_as(e['expected'])
            expected=torch.load(baseline/'forward.pt',weights_only=True,map_location='cpu')['actual'] if bf16 else e['expected']
            case['forward']=error(actual,expected)
            if bf16:assert torch.equal(actual,expected)
            case['blocks']=[error(torch.from_numpy(model.trace[f'block_{i}'].to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE)).reshape(-1,1280)[:v.shape[0]],v)
                for i,v in enumerate(e['block_outputs'])]
            report['stage']=label+' full 32-block backward';result.write_text(json.dumps(report,indent=2))
            prediction.set_grad(ttnn.from_torch(e['seed'].reshape(1,1,*e['seed'].shape),dtype=dtype,layout=ttnn.TILE_LAYOUT,device=device))
            prediction.backward(False)
            assert set(e['gradients'])==set(model.parameters) and len(model.parameters)==390
            gradients={}
            for name,param in model.parameters.items():
                assert param.is_grad_initialized() and param.get_grad().dtype==dtype,name
                gradient=ttnn.to_torch(param.get_grad()).reshape_as(e['gradients'][name])
                gradients[name]=gradient
                case['parameter_errors'][name]=error(gradient,gold['actual'][name] if bf16 else e['gradients'][name])
            assert callback_calls==[True]
            case['native_dtype_callback_forward_and_backward_passed']=True
            value=ttnn.to_torch(pixels.get_grad()).reshape(-1,e['pixel_values'].shape[-1])[:e['pixel_values'].shape[0]]
            value=value.reshape(-1,4,value.shape[-1])[torch.argsort(e['window_index'])].reshape_as(e['pixel_grad'])
            case['pixel_gradient']=error(value,gold['pixel_grad'] if bf16 else e['pixel_grad'])
            if bf16:
                case['parameter_failures']=[n for n,v in gradients.items() if not torch.equal(v,gold['actual'][n])]
                case['passed']=not case['parameter_failures'] and torch.equal(value.float(),gold['pixel_grad'])
            else:
                case['parameter_failures']=[n for n,v in case['parameter_errors'].items() if v['nrmse']>1e-3 or v['cosine']<0.999999]
                case['passed']=not case['parameter_failures'] and case['forward']['nrmse']<=1e-4 and case['pixel_gradient']['nrmse']<=1e-3
                torch.save({'actual':actual,'gradients':gradients,'pixel_grad':value},root/'device.pt')
            result.write_text(json.dumps(report,indent=2));print(label,case['passed'],case['forward'],case['pixel_gradient'],case['parameter_failures'],flush=True)
            assert case['passed'],label
            context.reset_graph()
            del model,inputs,prediction,e,gold,gradients,param,gradient,pixels
            gc.collect()
        report['passed']=True;report['stage']='complete'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print('Full real-image staged FP32 vision VJPs passed.' if staged else 'Full real-image BF16 regression and FP32 vision VJPs passed.',flush=True)


if __name__=='__main__':main()
