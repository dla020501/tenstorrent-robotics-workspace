"""Explicit mixed-storage checkpoint -> native policy versus original FP32 CPU.

All 27 free greedy IDs must match. Same-ID normalized and physical actions keep
the existing 2e-4 decoder gates. This is one image, not robot-task qualification.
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
from safetensors import safe_open
from tenstorrent.vq_policy import NativeVQPolicy
from tenstorrent.verify_fusion_device import device_handles
from tenstorrent.verify_rvq_decode_device import metrics


def main(weights_path=None):
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');source=base/'rdt2_vq'
    trained=weights_path is not None
    root=base/'evidence'/('vq_mlp_weight_gradient_trained_policy_device' if trained else 'vq_mlp_weight_gradient_policy_device');root.mkdir(exist_ok=True)
    reference_root=base/'evidence'/('vq_mlp_weight_gradient_trained_policy_reference' if trained else 'vq_fp32_policy_reference')
    oracle=json.loads((reference_root/'result.json').read_text());assert oracle['passed']
    reference=torch.load(reference_root/'evidence.pt',weights_only=True)
    weights={}
    if trained:
        weights_path=Path(weights_path)
        assert oracle['source_sha256'][str(weights_path)]==hashlib.file_digest(weights_path.open('rb'),'sha256').hexdigest()
        weights=torch.load(weights_path,weights_only=True,mmap=True,map_location='cpu')
    else:
        index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
        for shard in sorted(set(index.values())):
            with safe_open(source/shard,framework='pt',device='cpu') as stream:
                for name in stream.keys():
                    value=stream.get_tensor(name);weights[name]=value.float() if name.startswith('visual.') else value
    fixture=torch.load('outputs/tenstorrent/real_fixture/evidence.pt',weights_only=True)['samples'][0]
    assert fixture['key']==reference['sample_key']
    image=Image.open(io.BytesIO(fixture['image_jpeg'])).convert('RGB')
    qualified=json.loads((base/'evidence/vq_global_mlp_weight_gradient_production_device/result.json').read_text());assert qualified['passed']
    paths=[Path(__file__),Path('tenstorrent/vq_policy.py'),Path('tenstorrent/qwen_decode.py'),Path('tenstorrent/rvq_decode.py'),source/'generation_config.json']
    sources={**qualified['source_sha256'],**{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    for name,digest in sources.items():assert hashlib.file_digest(open(name,'rb'),'sha256').hexdigest()==digest,name
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'trained_weights':trained,
        'source_sha256':sources,'cpu_reference_result_sha256':hashlib.file_digest((reference_root/'result.json').open('rb'),'sha256').hexdigest(),
        'robot_task_quality_qualified':False,'stage':'opening device','action_nrmse_gate':2e-4}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5]
        policy=NativeVQPolicy(context.get_device(),weights)
        report['precision_recipe']=policy.precision_recipe;report['asset_sha256']=policy.asset_sha256
        report['stage']='checking all 729 explicit checkpoint values';result.write_text(json.dumps(report,indent=2))
        for name,parameter in policy.conditioner.parameters.items():
            observed=ttnn.to_torch(parameter.get_value(ttml.autograd.PreferredPrecision.NATIVE)).reshape(weights[name].shape)
            assert observed.dtype==weights[name].dtype and torch.equal(observed,weights[name]),name
        report['all_729_loaded_parameters_exact']=True;del weights
        report['stage']='public native image-to-action policy';result.write_text(json.dumps(report,indent=2))
        output=policy.predict(image,fixture['instruction'])
        report['generated_ids']=output['generated_ids']
        report['cpu_free_greedy_ids_exact']=output['generated_ids']==reference['ids'][0].tolist()
        assert ttnn.to_torch(output['action_ids']).reshape(-1).tolist()==output['generated_ids']
        actions=ttnn.to_torch(output['actions']).reshape(1,24,20)
        normalized=ttnn.to_torch(output['normalized_actions']).reshape(1,24,20)
        tokens=ttnn.to_torch(output['rvq_tokens']).reshape(1,27).long()
        report['physical_actions']=metrics(actions,reference['actions']);report['normalized']=metrics(normalized,reference['normalized'])
        torch.save({'actions':actions,'normalized':normalized,'tokens':tokens,'ids':output['generated_ids']},root/'evidence.pt')
        assert report['cpu_free_greedy_ids_exact'],report['generated_ids']
        assert torch.equal(tokens,reference['tokens']) and bool(torch.isfinite(actions).all())
        for observed,expected in [(actions,reference['actions']),(normalized,reference['normalized'])]:
            torch.testing.assert_close(observed,expected,atol=2e-4,rtol=2e-4)
            assert metrics(observed,expected)['nrmse']<=2e-4
        report.update(passed=True,stage='all 27 CPU greedy IDs and native physical actions passed')
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['source_sha256','asset_sha256']},indent=2))


if __name__=='__main__':main()
