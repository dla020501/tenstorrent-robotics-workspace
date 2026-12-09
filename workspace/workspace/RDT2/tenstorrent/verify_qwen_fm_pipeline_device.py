"""Real-image native 32-layer vision -> 28-layer Qwen -> five-step FM.

Host inputs are raw pixels, token IDs, robot state and explicit initial
noise. Learned conditioning and caches pass directly between native graphs.
RVQ autoregressive action-token decoding and training are separate scope.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig


def metrics(actual,expected):
    a,b = actual.double().flatten(),expected.double().flatten()
    a0,b0 = a-a.mean(),b-b.mean()
    return {'nrmse':((a-b).norm()/b.norm().clamp_min(1e-30)).item(),
            'max_abs':(a-b).abs().max().item(),'pearson':((a0@b0)/(a0.norm()*b0.norm())).item()}


def main():
    torch.set_num_threads(4)
    source = Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    root = Path('/data/s2/minseok/rdt2-assets/evidence')
    e = torch.load(root/'qwen_language_reference/evidence.pt',weights_only=True,mmap=True)
    fm_fixture = torch.load('outputs/tenstorrent/real_fixture/fm_inputs.pt',weights_only=True)
    expected = torch.load('outputs/tenstorrent/fm_inference_device/direct_sfpu_attention/evidence_real.pt',weights_only=True)['expected']
    index = json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    weights = {}
    for shard in sorted(set(index.values())):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                weights[name] = stream.get_tensor(name)
    assert set(weights) == set(index)
    config = Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    checkpoint = Path('outputs/tenstorrent/checkpoint')
    fm_config = json.loads((checkpoint/'source.json').read_text())['config']
    fm_weights = torch.load((checkpoint/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    import ttnn
    import ttml
    from ttml.common.utils import no_grad
    from tenstorrent.ttml_qwen_conditioner import TTMLQwenConditioner
    from tenstorrent.ttml_fm import TTMLFMExpert
    from tenstorrent.verify_fusion_device import device_handles
    previous = torch.load(root/'qwen_fm_pipeline_device/evidence.pt',weights_only=True)
    output = root/'qwen_fm_resident_expert_device'
    output.mkdir(exist_ok=True)
    report = {'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,
              'checkpoint_revision':'ec7e7f3aa4259224481c3cbd5816cc3f35354bec',
              'sample_key':e['sample_key'],'parameters':sum(value.numel() for value in weights.values())+sum(value.numel() for value in fm_weights.values()),
              'source_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                               [*[Path('tenstorrent')/name for name in ['ttml_qwen_conditioner.py','qwen_metadata.py','ttml_qwen_language.py','ttml_qwen_vision.py','ttml_fm.py','resident_expert.py','resident_block.py','projected_attention.py','modulated_ffn.py','persistent_ffn.py','persistent_attention.py','resident_program.py','sfpu_swiglu.py']],
                                *sorted(Path('tenstorrent/kernels').glob('resident_program*')),
                                *sorted(Path('tenstorrent/kernels').glob('sfpu_swiglu_*.cpp'))]},
              'thresholds':{'action_nrmse':0.03,'action_atol':0.04,'action_rtol':0.04,'logits_nrmse':0.03},
              'stage':'opening device'}
    (output/'result.json').write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1,1],[0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        report['stage'] = 'staging complete Qwen and FM checkpoints'
        (output/'result.json').write_text(json.dumps(report,indent=2))
        conditioner = TTMLQwenConditioner(config,weights)
        expert = TTMLFMExpert(fm_config,fm_weights)
        device = context.get_device()
        report['stage'] = 'native vision and all 28 language layers'
        (output/'result.json').write_text(json.dumps(report,indent=2))
        with no_grad():
            hidden,cache,features,length = conditioner.forward(e['raw_inputs'])
            logits = conditioner.language.last_logits(hidden,length)
            report['stage'] = 'direct native KV to five-step FM inference'
            (output/'result.json').write_text(json.dumps(report,indent=2))
            state,noise = [ttml.autograd.Tensor.from_numpy(value.float().reshape(shape).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
                           for value,shape in [(fm_fixture['state'],(1,1,1,fm_config['state_dim'])),
                                              (fm_fixture['noise'],(1,1,fm_config['pred_horizon'],fm_config['action_dim']))]]
            mask = torch.nn.functional.pad(e['raw_inputs']['attention_mask'].float(),(0,416-length))
            mask = mask.reshape(1,1,1,416).expand(1,1,expert.padded_tokens,416).contiguous()
            mask = ttml.autograd.Tensor.from_numpy(mask.numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
            actions = expert.predict_action(state,noise,cache[:expert.depth],mask)
        observed = torch.from_numpy(actions.to_numpy(ttnn.float32)).reshape_as(expected)
        observed_logits = torch.from_numpy(logits.to_numpy(ttnn.float32)).reshape_as(e['expected_logits'])
        report['actions'] = metrics(observed,expected)
        report['logits'] = metrics(observed_logits,e['expected_logits'])
        report['pre_fusion_actions_bitwise_exact'] = torch.equal(observed.contiguous().view(torch.int32),
            previous['actual_actions'].contiguous().view(torch.int32))
        report['pre_fusion_logits_bitwise_exact'] = torch.equal(observed_logits.contiguous().view(torch.int32),
            previous['actual_logits'].contiguous().view(torch.int32))
        report['vision_features'] = metrics(torch.from_numpy(features.to_numpy(ttnn.float32)),e['vision_features'])
        report['language_layers'] = [metrics(torch.from_numpy(conditioner.language.trace[f'layer_{layer}'].to_numpy(ttnn.float32)).reshape(1,416,3584)[:,:length],value)
                                     for layer,value in enumerate(e['layers'])]
        report['cache_errors'] = [[metrics(torch.from_numpy(value.to_numpy(ttnn.float32)).reshape(1,4,416,128)[:,:,:length],ref)
                                  for value,ref in zip(pair,expected_pair)] for pair,expected_pair in zip(cache,e['cache'])]
        report['action_elementwise_passed'] = bool(torch.all((observed-expected.float()).abs() <= 0.04+0.04*expected.float().abs()))
        torch.save({'actual_actions':observed,'expected_actions':expected,'actual_logits':observed_logits,
                    'expected_logits':e['expected_logits']},output/'evidence.pt')
        report['passed'] = (report['action_elementwise_passed'] and report['actions']['nrmse'] <= 0.03
            and report['logits']['nrmse'] <= 0.03 and report['pre_fusion_actions_bitwise_exact']
            and report['pre_fusion_logits_bitwise_exact'])
        report['stage'] = 'complete' if report['passed'] else 'numerical gate remains open'
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic()-start
        (output/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    assert report['passed']


if __name__ == '__main__':
    main()
