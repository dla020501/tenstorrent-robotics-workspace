"""Same CPU250 weights/KV/noise: mixed-precision native Euler qualification."""
import hashlib
import json
import os
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ.pop('TT_METAL_WATCHER',None)

import torch
import ttnn
import ttml
from tenstorrent.autocast_fm import AutocastFMExpert
from tenstorrent.verify_fusion_device import device_handles
from experiments.audit_native_reactive_autocast import stage_record


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    result=root/'native_sampling.json';assert not result.exists()
    given=torch.load(root/'cpu_sampling.pt',weights_only=True,mmap=True)
    cpu=json.loads((root/'cpu_sampling.json').read_text())
    cfg=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    weights=root.parent/'cpu_reactive_teacher_20261108/weights_step_000250.pt'
    report={'scope':__doc__,'completed':False,'comparisons':{},'key':given['record']['key'],
        'same_CPU_Qwen_cache_not_native_conditioner':True,'optimizer_updates':0,
        'source_sha256':hashlib.file_digest(Path('tenstorrent/autocast_fm.py').open('rb'),'sha256').hexdigest()}
    result.write_text(json.dumps(report,indent=2)+'\n')
    assert not device_handles();context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0]);assert device_handles()==[5]
    device=context.get_device();model=AutocastFMExpert(cfg,torch.load(weights,weights_only=True,mmap=True))
    for p in model.parameters.values():p.set_requires_grad(False)
    time=ttnn.zeros((1,1,1,1),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
    report['native_grid']=[]
    for _ in range(5):
        report['native_grid'].append(float(ttnn.to_torch(time).float().reshape(-1)[0]))
        time=ttnn.add(time,.2,fast_and_approximate_mode=False)
    assert report['native_grid']==[row['value'][0] for row in cpu['times']['default']]
    state,_,noise,_,cache,mask=stage_record(given['record'],given['noise'],torch.tensor([.5]),device)
    output=model.predict_action(state,noise,cache,mask)
    actual=torch.from_numpy(output.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE)).reshape(1,24,20)
    assert torch.isfinite(actual).all()
    for label,expected in given['predictions'].items():
        a,b=actual.double(),expected.double()
        report['comparisons'][label]={'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
            'maximum_abs':float((a-b).abs().max()),'allclose_atol_rtol_004':torch.allclose(actual,expected,atol=.04,rtol=.04)}
    report['existing_numeric_gates_passed']={label:row['nrmse']<=.03 and row['allclose_atol_rtol_004']
        for label,row in report['comparisons'].items()}
    torch.save(actual,root/'native_sampling_output.pt')
    context.reset_graph();ttml.close_device_mesh();report.update(completed=True,actual_grid_bitwise_equal_CPU=True)
    result.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
