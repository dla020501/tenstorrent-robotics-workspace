"""One real RGB image -> native Qwen greedy IDs -> native RVQ physical actions.

Standalone original CPU RVQ references gate the same generated IDs. CPU free
greedy/task equivalence is separate: BF16 top ties can change token trajectories.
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
from tenstorrent.vq_policy import NativeVQPolicy
from tenstorrent.verify_fusion_device import device_handles
from tenstorrent.verify_rvq_decode_device import metrics


def main():
    torch.set_num_threads(4)
    fixture=torch.load('outputs/tenstorrent/real_fixture/evidence.pt',weights_only=True)
    inputs=torch.load('outputs/tenstorrent/real_fixture/qwen_inputs.pt',weights_only=True)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/vq_policy_device');root.mkdir(exist_ok=True)
    prior=json.loads(Path('/data/s2/minseok/rdt2-assets/evidence/qwen_decode_device/result.json').read_text())
    reference=torch.load('/data/s2/minseok/rdt2-assets/evidence/rvq_decode_reference/evidence.pt',weights_only=True)
    expected=next(c for c in reference['cases'] if c['name']=='native_greedy')
    files=[Path(__file__),*[Path('tenstorrent')/name for name in ['vq_policy.py','rvq_decode.py','qwen_decode.py',
        'qwen_metadata.py','ttml_qwen_conditioner.py','ttml_qwen_language.py','ttml_qwen_vision.py','sfpu_linear.py','sfpu_rms.py','sfpu_swiglu.py']],
        *sorted(Path('tenstorrent/kernels').glob('sfpu_*.cpp'))]
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'sample_key':fixture['samples'][0]['key'],
        'thresholds':{'same_ids_decoder_nrmse':2e-4,'atol':2e-4,'rtol':2e-4},
        'cpu_free_greedy_equivalence_qualified':False,'robot_task_quality_qualified':False,
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'stage':'opening device'}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        report['stage']='loading pinned native policy';result.write_text(json.dumps(report,indent=2))
        policy=NativeVQPolicy(context.get_device());report['asset_sha256']=policy.asset_sha256
        for sample,prepared in zip(fixture['samples'],inputs['samples']):
            image=Image.open(io.BytesIO(sample['image_jpeg'])).convert('RGB')
            raw=policy.prepare_inputs(image,sample['instruction'])
            assert raw.keys()==prepared['inputs'].keys()
            assert all(torch.equal(value,prepared['inputs'][name]) for name,value in raw.items())
        report['all_three_original_processor_inputs_exact']=True
        sample=fixture['samples'][0];image=Image.open(io.BytesIO(sample['image_jpeg'])).convert('RGB')
        report['stage']='native image, 27 greedy IDs and RVQ decoding';result.write_text(json.dumps(report,indent=2))
        output=policy.predict(image,sample['instruction'])
        assert output['generated_ids']==prior['generated_ids']
        assert ttnn.to_torch(output['action_ids']).reshape(-1).tolist()==prior['generated_ids']
        observed=ttnn.to_torch(output['actions']).reshape(1,24,20)
        normalized=ttnn.to_torch(output['normalized_actions']).reshape(1,24,20)
        tokens=ttnn.to_torch(output['rvq_tokens']).reshape(1,27).long()
        assert torch.equal(tokens,expected['ids']) and bool(torch.isfinite(observed).all())
        for a,b in [(observed,expected['actions']),(normalized,expected['normalized'])]:
            torch.testing.assert_close(a,b,atol=2e-4,rtol=2e-4);assert metrics(a,b)['nrmse']<=2e-4
        report.update(passed=True,stage='complete native VQ action path passed on one real image',
            generated_ids=output['generated_ids'],rvq_tokens=tokens[0].tolist(),
            normalized=metrics(normalized,expected['normalized']),physical_actions=metrics(observed,expected['actions']),
            native_decoder_values=policy.rvq.parameter_count,output_shape=list(observed.shape),
            same_generated_ids_as_standalone_native_qwen=True)
        torch.save({'actions':observed,'normalized':normalized,'tokens':tokens,'language_ids':output['generated_ids']},root/'evidence.pt')
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
