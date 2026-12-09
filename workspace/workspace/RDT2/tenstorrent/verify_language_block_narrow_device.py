"""Independent complete decoder VJPs with exact BF16 narrow high-component splits."""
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
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig
from tenstorrent.narrow_qwen_language import NarrowQwenLanguage
from tenstorrent.verify_fusion_device import device_handles
from tenstorrent.verify_language_block_fp32_device import error


def main():
    torch.set_num_threads(4)
    assets=Path('/data/s2/minseok/rdt2-assets');source=assets/'rdt2_vq'
    root=assets/'evidence/qwen_language_block_narrow_device';root.mkdir(exist_ok=True)
    config=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map'];weights={}
    for shard in sorted({v for k,v in index.items() if k.startswith('model.layers.0.')}):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                if name.startswith('model.layers.0.'):weights[name]=stream.get_tensor(name)
    reference=assets/'evidence/qwen_language_block_fp32_reference'
    data=torch.load(reference/'evidence.pt',weights_only=True,mmap=True)
    paths=[Path(__file__),*[Path('tenstorrent')/name for name in ['narrow_qwen_language.py','split_narrow_product.py','mantissa_split.py','split_qwen_language.py','split_high_product.py','split_matmul.py',
        'ttml_qwen_language.py','ttml_qwen_vision.py','vision_fp32.py','language_fp32.py','sfpu_rms.py',
        'sfpu_linear.py','resident_expert.py','resident_program.py']],
        *sorted(Path('tenstorrent/kernels').glob('*.cpp')),*sorted(Path('tenstorrent/kernels').glob('*.hpp')),
        Path('tenstorrent/kernels/mantissa_split/worker.cpp'),reference/'result.json',Path('/workspace/state/rdt2/metal-build/ttnn/_ttnncpp.so')]
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,
        'thresholds':{'forward_nrmse':0.0001,'gradient_nrmse':0.001,'gradient_cosine':0.999999},
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},
        'production_backend_changed':False,'full_model_qualification_claimed':False,
        'stage':'opening device'}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device()
        model=NarrowQwenLanguage(config,weights,compute_dtype=ttnn.float32)
        _,rotations,mask,_,_=model.prepare_inputs(data['metadata'])
        x=ttml.autograd.Tensor.from_numpy(data['input'].reshape(1,1,416,3584).numpy(),ttnn.TILE_LAYOUT,ttnn.float32);x.set_requires_grad(True)
        report['stage']='decoder forward';result.write_text(json.dumps(report,indent=2))
        y=model.block(x,None,0,rotations,mask,False)
        report['forward']=error(ttnn.to_torch(y.get_value(ttml.autograd.PreferredPrecision.NATIVE)),data['expected'])
        report['stage']='all decoder VJPs';result.write_text(json.dumps(report,indent=2))
        y.set_grad(ttnn.from_torch(data['seed'].reshape(1,1,416,3584),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device));y.backward(False)
        report['input_gradient']=error(ttnn.to_torch(x.get_grad()),data['input_grad'])
        report['gradient_errors']={name:error(ttnn.to_torch(p.get_grad()),data['gradients'][name]) for name,p in model.parameters.items()}
        report['passed']=report['forward']['nrmse']<=0.0001 and report['input_gradient']['nrmse']<=0.001 and all(
            e['nrmse']<=0.001 and e['cosine']>=0.999999 for e in report['gradient_errors'].values())
        report['stage']='complete' if report['passed'] else 'decoder numerical gates remain open'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2),flush=True);assert report['passed']


if __name__=='__main__':main()
