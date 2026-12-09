"""Actual 33-row supervised-suffix geometry for matrix-core weight gradients."""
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
from tenstorrent.split_qwen_language import MatrixWeightGradient
from tenstorrent.verify_language_block_fp32_device import error
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets/evidence');root=base/'matrix_weight_gradient_padding_device';root.mkdir(exist_ok=True)
    case=torch.load(base/'split_matmul/cpu.pt',weights_only=True,mmap=True)[0]
    x=case['input'][:33].clone().requires_grad_();weight=case['weight'].float().requires_grad_()
    bias=case['bias'].clone().requires_grad_();seed=case['dy'][:33]
    expected=torch.nn.functional.linear(x,weight,bias);expected.backward(seed)
    paths=[Path(__file__),*[Path('tenstorrent')/n for n in ['split_qwen_language.py','split_matmul.py','vision_fp32.py',
        'resident_expert.py','resident_program.py']],*sorted(Path('tenstorrent/kernels').glob('resident_program*'))]
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},
        'thresholds':{'forward_nrmse':0.0001,'gradient_nrmse':0.001,'gradient_cosine':0.999999}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device();native=[]
        for value,dtype in [(x,ttnn.float32),(weight,ttnn.bfloat16),(bias,ttnn.bfloat16)]:
            shape=(1,1,1,value.numel()) if value.ndim==1 else (1,1,*value.shape)
            tensor=ttml.autograd.Tensor.from_numpy(value.detach().reshape(shape).float().numpy(),ttnn.TILE_LAYOUT,dtype)
            tensor.set_requires_grad(True);native.append(tensor)
        output=MatrixWeightGradient.apply(*native,{})
        report['forward']=error(ttnn.to_torch(output.get_value(ttml.autograd.PreferredPrecision.NATIVE)),expected.detach())
        output.set_grad(ttnn.from_torch(seed.reshape(1,1,33,512),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device));output.backward(False)
        report['gradients']={name:error(ttnn.to_torch(t.get_grad()),reference) for name,t,reference in
            zip(['input','weight','bias'],native,[x.grad,weight.grad,bias.grad])}
        report['passed']=report['forward']['nrmse']<=0.0001 and all(
            e['nrmse']<=0.001 and e['cosine']>=0.999999 for e in report['gradients'].values())
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2),flush=True);assert report['passed']


if __name__=='__main__':main()
