"""Real RGB/instruction -> native BF16 conditioner/FP32 FM -> physical actions.

Independent original CPU Qwen/FM references cover two explicit states/noise.
The nonzero state is synthetic, not measured robot proprioception. A third
request checks the native default RNG and retention of earlier outputs.
"""
import hashlib
import io
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from PIL import Image
from models.normalizer.normalizer import LinearNormalizer
from tenstorrent.fm_policy import NativeFMPolicy
from tenstorrent.verify_fusion_device import device_handles


def error(actual,expected):
    a,b=actual.double().flatten(),expected.double().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return {'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),'max_abs':float((a-b).abs().max())}


def main():
    torch.set_num_threads(4)
    assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/fm_policy_device';root.mkdir(exist_ok=True)
    reference=assets/'evidence/fm_policy_reference';cpu=json.loads((reference/'result.json').read_text());assert cpu['passed']
    data=torch.load(reference/'evidence.pt',weights_only=True,mmap=True)
    fixture=torch.load('outputs/tenstorrent/real_fixture/evidence.pt',weights_only=True)
    prepared=torch.load('outputs/tenstorrent/real_fixture/qwen_inputs.pt',weights_only=True)
    sample=next(s for s in fixture['samples'] if s['key']==data['sample_key'])
    image=Image.open(io.BytesIO(sample['image_jpeg'])).convert('RGB')
    checkpoint=Path('outputs/tenstorrent/checkpoint');weights_path=Path((checkpoint/'weights_path.txt').read_text().strip())
    with weights_path.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==cpu['source_sha256'][str(weights_path)]
    weights=torch.load(weights_path,weights_only=True,mmap=True,map_location='cpu')
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        parameters=torch.load(assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',weights_only=True,map_location='cpu')
    normalizer=LinearNormalizer();normalizer.params_dict=parameters;normalizer.requires_grad_(False)
    files=[Path(__file__),*[Path('tenstorrent')/n for n in ['fm_policy.py','ttml_fm.py','ttml_qwen_conditioner.py',
        'ttml_qwen_language.py','ttml_qwen_vision.py','qwen_metadata.py','resident_program.py','resident_expert.py',
        'resident_block.py','projected_attention.py','modulated_ffn.py','checkpoint_layout.py']],
        *sorted(Path('tenstorrent/kernels').glob('resident_program*'))]
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'cases':[],
        'thresholds':{'normalized_nrmse':0.03,'normalized_atol':0.04,'normalized_rtol':0.04,
            'physical_nrmse':0.03,'native_normalization_atol':2e-6,'native_normalization_rtol':1e-6},
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        'robot_task_quality_qualified':False,'measured_proprioception_claimed':False}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device()
        policy=NativeFMPolicy(device,weights=weights);report['asset_sha256']=policy.asset_sha256
        # Export a real FP32 parameter value that BF16 cannot represent, and
        # check all original-layout tensors before restoring the test model.
        name='state_adaptor.0.bias';p=policy.expert.parameters[name]
        original=p.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        changed=ttnn.to_torch(original).clone();changed.reshape(-1)[0]=1.0001
        assert changed.reshape(-1)[0]!=changed.reshape(-1)[0].bfloat16().float()
        p.set_value(ttnn.from_torch(changed,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device))
        exported=policy.expert.export_checkpoint();assert set(exported)==set(weights) and len(exported)==292
        for key,value in exported.items():
            expected=changed.reshape_as(weights[key]) if key==name else weights[key].float()
            assert value.dtype==torch.float32 and torch.equal(value,expected),key
        p.set_value(original);del exported
        report['all_292_original_layout_exports_exact']=True;report['fp32_sub_bf16_export_precision_preserved']=True
        for raw,expected in zip(fixture['samples'],prepared['samples']):
            rgb=Image.open(io.BytesIO(raw['image_jpeg'])).convert('RGB')
            inputs=policy.prepare_inputs(rgb,raw['instruction'])
            assert inputs.keys()==expected['inputs'].keys()
            assert all(torch.equal(v,expected['inputs'][k]) for k,v in inputs.items())
        report['all_three_original_processor_inputs_exact']=True
        outputs=[];saved=[]
        for case in data['cases']:
            report['stage']='native FM policy '+case['name'];result.write_text(json.dumps(report,indent=2))
            output=policy.predict(image,sample['instruction'],case['state'],case['noise'])
            normalized=ttnn.to_torch(output['normalized_actions']).reshape(1,24,20)
            actions=ttnn.to_torch(output['actions']).reshape(1,24,20)
            torch.testing.assert_close(normalized,case['normalized'],atol=0.04,rtol=0.04)
            torch.testing.assert_close(actions,normalizer['action'].unnormalize(normalized),atol=2e-6,rtol=1e-6)
            record={'name':case['name'],'normalized':error(normalized,case['normalized']),'physical':error(actions,case['actions'])}
            report['cases'].append(record);print(record,flush=True)
            assert record['normalized']['nrmse']<=0.03 and record['physical']['nrmse']<=0.03
            outputs.append(output);saved.append({'normalized':normalized,'actions':actions})
        assert not torch.equal(saved[0]['normalized'],saved[1]['normalized'])
        report['stage']='native default RNG and retained outputs';result.write_text(json.dumps(report,indent=2))
        output=policy.predict(image,sample['instruction'],data['cases'][0]['state'])
        assert torch.isfinite(ttnn.to_torch(output['actions'])).all() and policy.requests==3
        assert not torch.equal(ttnn.to_torch(output['normalized_actions']).reshape(1,24,20),saved[0]['normalized'])
        for output,expected in zip(outputs,saved):
            assert torch.equal(ttnn.to_torch(output['actions']).reshape(1,24,20),expected['actions'])
            assert torch.equal(ttnn.to_torch(output['normalized_actions']).reshape(1,24,20),expected['normalized'])
        report.update(passed=True,stage='complete',default_native_rng_finite=True,prior_outputs_retained=True,
            native_conditioner_tensors=729,native_expert_tensors=292,requests=3,physical_action_shape=[1,24,20])
        torch.save({'cases':saved},root/'evidence.pt')
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
