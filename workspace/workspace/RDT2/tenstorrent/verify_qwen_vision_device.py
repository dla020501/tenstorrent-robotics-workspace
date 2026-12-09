"""Full real-checkpoint Qwen vision forward/all-parameter VJP, only PCI 5.

Raw pixels and positional metadata are prepared on host. Every learned
projection, attention/MLP/norm and adjoint executes through TTML/TTNN.
"""
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig
from tenstorrent.ttml_qwen_vision import TTMLQwenVision
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    source = Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    root = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_vision_reference_original')
    e = torch.load(root/'evidence.pt',weights_only=True,mmap=True,map_location='cpu')
    weights = {}
    index = json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    for shard in sorted({v for k,v in index.items() if k.startswith('visual.')}):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for key in stream.keys():
                if key.startswith('visual.'):
                    weights[key.removeprefix('visual.')] = stream.get_tensor(key)
    assert set(weights) == set(e['gradients'])
    config = Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True).vision_config
    output = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_vision_device_original')
    output.mkdir(exist_ok=True)
    report = {'passed':False,'pid':os.getpid(),'restricted_pci_device':5,
              'scope':'Full 32-block pretrained RDT2-VQ vision encoder forward and all-parameter VJP on a real robot image',
              'sample_key':e['sample_key'],'checkpoint_revision':'ec7e7f3aa4259224481c3cbd5816cc3f35354bec',
              'thresholds':{'forward_nrmse':0.03,'forward_atol':0.15,'forward_rtol':0.1,
                            'gradient_nrmse':0.08,'gradient_cosine':0.995},
              'source_sha256':hashlib.sha256(Path('tenstorrent/ttml_qwen_vision.py').read_bytes()).hexdigest(),
              'metric_accumulation_dtype':'float64',
              'stage':'opening single device'}
    (output/'result.json').write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1,1],[0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        device = context.get_device()
        report['stage'] = 'staging trained weights and raw input metadata'
        (output/'result.json').write_text(json.dumps(report,indent=2))
        model = TTMLQwenVision(config,weights)
        inputs = model.prepare_inputs(e['pixel_values'],e)
        report['stage'] = 'full native vision forward'
        (output/'result.json').write_text(json.dumps(report,indent=2))
        prediction = model.forward(*inputs)
        observed = torch.from_numpy(prediction.to_numpy(ttnn.float32)).reshape_as(e['expected'])
        report['forward_nrmse'] = ((observed-e['expected'].float()).norm()/e['expected'].float().norm()).item()
        report['forward_max_abs'] = (observed-e['expected'].float()).abs().max().item()
        report['block_nrmse'] = []
        traces = {}
        patch = torch.from_numpy(model.trace['patch'].to_numpy(ttnn.float32)).reshape(-1,config.hidden_size)
        traces['patch'] = patch[:e['pixel_values'].shape[0]].bfloat16()
        for i,ref in enumerate(e['block_outputs']):
            value = torch.from_numpy(model.trace[f'block_{i}'].to_numpy(ttnn.float32)).reshape(-1,config.hidden_size)[:ref.shape[0]]
            report['block_nrmse'].append(((value-ref.float()).norm()/ref.float().norm()).item())
            traces[f'block_{i}'] = value.bfloat16()
        torch.save({'actual':observed,'expected':e['expected']},output/'forward.pt')
        report['stage'] = 'checking full native vision forward'
        (output/'result.json').write_text(json.dumps(report,indent=2))
        report['forward_elementwise_passed'] = bool(torch.all((observed-e['expected'].float()).abs() <= 0.15+0.1*e['expected'].float().abs()))
        assert report['forward_nrmse'] <= 0.03
        report['stage'] = 'full native vision backward'
        (output/'result.json').write_text(json.dumps(report,indent=2))
        prediction.set_grad(ttnn.from_torch(e['seed'].reshape(1,1,*e['seed'].shape),dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,device=device))
        prediction.backward(False)
        trace_seeds = {name:ttnn.to_torch(value.get_grad()).reshape(-1,config.hidden_size)[:e['pixel_values'].shape[0]].bfloat16()
                       for name,value in model.trace.items()}
        evidence = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_vision_device_original')
        evidence.mkdir(exist_ok=True)
        torch.save({'values':traces,'seeds':trace_seeds},evidence/'states.pt')
        actual,report['gradient_errors'] = {},{}
        for name,ref in e['gradients'].items():
            assert model.parameters[name].is_grad_initialized(),name
            value = ttnn.to_torch(model.parameters[name].get_grad()).float().reshape_as(ref)
            actual[name] = value.bfloat16()
            ref,value = ref.double(),value.double()
            report['gradient_errors'][name] = {
                'nrmse':((value-ref).norm()/ref.norm().clamp_min(1e-12)).item(),
                'cosine':torch.nn.functional.cosine_similarity(value.flatten(),ref.flatten(),dim=0).item()}
        value = ttnn.to_torch(inputs[0].get_grad()).reshape(-1,e['pixel_values'].shape[-1])[:e['pixel_values'].shape[0]]
        value = value.reshape(-1,4,value.shape[-1])[torch.argsort(e['window_index'])].reshape_as(e['pixel_grad']).float()
        report['pixel_gradient_nrmse'] = ((value-e['pixel_grad'].float()).norm()/e['pixel_grad'].float().norm()).item()
        report['gradient_gate_failures'] = [name for name,err in report['gradient_errors'].items()
            if not math.isfinite(err['nrmse']) or err['nrmse'] > 0.08 or err['cosine'] < 0.995]
        torch.save({'actual':actual,'pixel_grad':value},evidence/'gradients.pt')
        report['evidence_path'] = str(evidence/'gradients.pt')
        report['passed'] = (report['forward_elementwise_passed'] and not report['gradient_gate_failures']
                            and report['pixel_gradient_nrmse'] <= 0.08)
        report['stage'] = 'complete' if report['passed'] else 'gradient numerical gate remains open'
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic()-start
        (output/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != 'gradient_errors'},indent=2))
    assert report['passed']


if __name__ == '__main__':
    main()
