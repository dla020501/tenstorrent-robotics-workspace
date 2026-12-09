"""Compare actual matched CPU/NPU checkpoint values and learned deltas."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import json
from pathlib import Path
import torch


def compare(root,step):
    output=root/f'weight_comparison_{step:06d}.json';assert not output.exists()
    cpu=torch.load(root/f'cpu_replay_step{step:06d}_weights.pt',weights_only=True,mmap=True)
    npu=torch.load(root/f'native_step{step:06d}_weights.pt',weights_only=True,mmap=True)
    initial_path=Path(Path('outputs/tenstorrent/checkpoint/weights_path.txt').read_text().strip())
    initial=torch.load(initial_path,weights_only=True,mmap=True,map_location='cpu')
    inactive={f'model.blocks.{i}.{suffix}' for i in range(14)
        for suffix in ['cond_norm.weight','cross_attn.wkv.weight','cross_attn.norm_k.weight']}
    error=reference=cpu_delta=npu_delta=dot=0.;maximum=0.;different=[]
    for name,value in cpu.items():
        a=npu[name].double();b=value.double();start=initial[name].double()
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        if not torch.equal(npu[name],value):different.append(name)
        if name in inactive:
            assert torch.equal(npu[name],initial[name]) and torch.equal(value,initial[name]);continue
        d=(a-b).square().sum();error+=float(d);reference+=float(b.square().sum())
        x,y=a-start,b-start
        cpu_delta+=float(y.square().sum());npu_delta+=float(x.square().sum());dot+=float((x*y).sum())
        maximum=max(maximum,float((a-b).abs().max()))
    report={'scope':__doc__,'step':step,'active_parameter_count':250,'inactive_parameter_count':42,
        'global_parameter_nrmse':(error/reference)**.5,'relative_learned_delta_error':(error/cpu_delta)**.5,
        'learned_delta_cosine':dot/(npu_delta*cpu_delta)**.5,'max_abs_parameter_difference':maximum,
        'different_parameter_tensors':len(different),'all42_inactive_tensors_unchanged':True,
        'CPU_process_NPU_access_denied':True,'policy_success_not_implied_by_parameter_similarity':True}
    output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


def main():
    torch.set_num_threads(8)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    native=json.loads((root/'training.json').read_text());cpu=json.loads((root/'cpu_replay.json').read_text())
    for step in [50,100,150,200,250]:
        native_ready=native['actual_optimizer_updates']>step or native['completed'] and native['actual_optimizer_updates']==step
        cpu_ready=cpu['actual_optimizer_updates']>step or cpu['completed'] and cpu['actual_optimizer_updates']==step
        if native_ready and cpu_ready and not (root/f'weight_comparison_{step:06d}.json').exists():compare(root,step)


if __name__=='__main__':main()
