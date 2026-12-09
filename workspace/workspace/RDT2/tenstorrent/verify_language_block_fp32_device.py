"""FP32 decoder-layer VJPs with BF16-stored weights; BF16 default regression."""
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
from tenstorrent.verify_fusion_device import device_handles


def error(actual,expected):
    a,b=actual.double().flatten(),expected.double().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return {'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
        'cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30))}


def main():
    torch.set_num_threads(4)
    assets=Path('/data/s2/minseok/rdt2-assets');source=assets/'rdt2_vq';root=assets/'evidence/qwen_language_block_fp32_device';root.mkdir(exist_ok=True)
    config=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map'];weights={}
    for shard in sorted({v for k,v in index.items() if k.startswith('model.layers.0.')}):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                if name.startswith('model.layers.0.'):weights[name]=stream.get_tensor(name)
    baseline=assets/'evidence/language_fp32_primitives/prechange/ttml_qwen_language.py'
    spec=importlib.util.spec_from_file_location('qwen_language_before_fp32_compute',baseline)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    files=[Path(__file__),*[Path('tenstorrent')/n for n in ['ttml_qwen_language.py','ttml_qwen_vision.py','qwen_metadata.py',
        'language_fp32.py','vision_fp32.py','sfpu_rms.py','resident_expert.py','resident_program.py']],
        *sorted(Path('tenstorrent/kernels').glob('resident_program*')),*sorted(Path('tenstorrent/kernels').glob('sfpu_rms_*'))]
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,
        'thresholds':{'forward_nrmse':0.0001,'gradient_nrmse':0.001,'gradient_cosine':0.999999},
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'original_cpu_gradient_gates_waived':False}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device();regression=[]
        reference=torch.load(assets/'evidence/qwen_language_block_reference/evidence.pt',weights_only=True,mmap=True)
        metadata=torch.load(assets/'evidence/qwen_language_reference/evidence.pt',weights_only=True,mmap=True)
        for implementation in [old.TTMLQwenLanguage,TTMLQwenLanguage]:
            model=implementation(config,weights);_,rotations,mask,_,_=model.prepare_inputs(metadata)
            x=ttml.autograd.Tensor.from_numpy(reference['input'].float().reshape(1,1,416,3584).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16);x.set_requires_grad(True)
            y=model.block(x,None,0,rotations,mask,False)
            forward=ttnn.to_torch(y.get_value(ttml.autograd.PreferredPrecision.NATIVE))
            y.set_grad(ttnn.from_torch(reference['seed'].reshape(1,1,416,3584),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device));y.backward(False)
            regression.append((forward,ttnn.to_torch(x.get_grad()),{n:ttnn.to_torch(p.get_grad()) for n,p in model.parameters.items()}))
            context.reset_graph()
        assert all(torch.equal(a,b) for a,b in zip(regression[0][:2],regression[1][:2]))
        assert all(torch.equal(regression[0][2][n],regression[1][2][n]) for n in weights)
        report['bf16_forward_input_and_all_12_parameter_gradients_bitwise_unchanged']=True
        report['stage']='independent FP32 decoder forward/backward';result.write_text(json.dumps(report,indent=2))
        reference=torch.load(assets/'evidence/qwen_language_block_fp32_reference/evidence.pt',weights_only=True,mmap=True)
        model=TTMLQwenLanguage(config,weights,compute_dtype=ttnn.float32)
        _,rotations,mask,_,_=model.prepare_inputs(reference['metadata'])
        x=ttml.autograd.Tensor.from_numpy(reference['input'].reshape(1,1,416,3584).numpy(),ttnn.TILE_LAYOUT,ttnn.float32);x.set_requires_grad(True)
        y=model.block(x,None,0,rotations,mask,False)
        report['forward']=error(ttnn.to_torch(y.get_value(ttml.autograd.PreferredPrecision.NATIVE)),reference['expected'])
        y.set_grad(ttnn.from_torch(reference['seed'].reshape(1,1,416,3584),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device));y.backward(False)
        report['input_gradient']=error(ttnn.to_torch(x.get_grad()),reference['input_grad']);report['gradient_errors']={}
        for name,p in model.parameters.items():
            assert p.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype==ttnn.bfloat16 and p.get_grad().dtype==ttnn.float32
            report['gradient_errors'][name]=error(ttnn.to_torch(p.get_grad()),reference['gradients'][name])
        report['passed']=report['forward']['nrmse']<=0.0001 and report['input_gradient']['nrmse']<=0.001 and all(
            e['nrmse']<=0.001 and e['cosine']>=0.999999 for e in report['gradient_errors'].values())
        report['stage']='complete' if report['passed'] else 'FP32 decoder numerical gate remains open'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True);assert report['passed']


if __name__=='__main__':main()
