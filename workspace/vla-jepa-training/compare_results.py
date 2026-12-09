import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file


def compare(work, initial):
    cpu = load_file(work / 'cpu.safetensors')
    npu = load_file(work / 'npu.safetensors')
    assert set(cpu) == set(npu)
    with safe_open(initial, framework='pt') as base:
        delta = torch.cat([(cpu[k].float()-base.get_tensor(k).float()).flatten() for k in cpu])
    diff = torch.cat([(cpu[k].float()-npu[k].float()).flatten() for k in cpu])
    rows = {}
    for backend in ('cpu','npu'):
        metrics = json.loads((work / (backend+'-training.json')).read_text())
        runs = [json.loads(line) for line in (work/backend/'episodes.jsonl').read_text().splitlines()]
        rows[backend] = dict(metrics=metrics, episodes={str(r['episode']): dict(success=r['success'],
            steps=r['policy_steps'],noise_seed=r['first_call']['seed'],state=r['first_call']['state'],
            first_chunk=r['first_call']['normalized']) for r in runs})
    paired = []
    for i in rows['cpu']['episodes']:
        c,n = [rows[b]['episodes'][i] for b in ('cpu','npu')]
        assert c['state'] == n['state'] and c['noise_seed'] == n['noise_seed']
        paired.append(dict(episode=int(i),cpu=c['success'],npu=n['success'],
                           first_chunk_maxdiff=float(np.max(np.abs(np.array(c['first_chunk'])-n['first_chunk'])))))
    return dict(cpu_delta_from_public_l2=delta.norm().item(),cpu_npu_weight_diff_max=diff.abs().max().item(),
                cpu_npu_weight_diff_rms=diff.square().mean().sqrt().item(), paired=paired, runs=rows)


if __name__ == '__main__':
    work = Path(__file__).parent
    root = Path('/data/s2/minseok/vla-jepa/single-task')
    initial = root.parent/'VLA-JEPA-Pretrain-e946c3e5/model.safetensors'
    report = dict(task='libero_goal/0 open the middle drawer of the cabinet',base_weight_sha256=
                  '7872e3f4d805d81382b7bde4c394041fbda5776e024906d20c249288d38e30ed',
                  evaluation='Blackhole Galaxy, same physical chip, same 4-step forward, camera-only',
                  skill='/workspace/repos/tt-forge/skills/ttnn/SKILL.md',
                  baseline=json.loads((work/'pretrain/summary.json').read_text())['total'],
                  cpu_reference_first_setting=json.loads((work/'cpu-reference/summary.json').read_text())['total'],
                  baseline_ten=json.loads((work/'decoder/pretrain/summary.json').read_text())['total'],
                  public_libero_positive_control=json.loads((work/'decoder/public-libero/summary.json').read_text())['total'],
                  teacher_flow=compare(work,initial), model_generated_flow=compare(work/'refinement',initial),
                  two_decoder_layers=compare(work/'decoder',initial))
    cpu_trials = {}
    for p in sorted((work/'decoder/cpu-inference').glob('*/episodes.jsonl')):
        for line in p.read_text().splitlines():
            rec = json.loads(line)
            idx = str(rec['episode'])
            paired = report['two_decoder_layers']['runs']['cpu']['episodes'][idx]
            assert idx not in cpu_trials and rec['first_call']['state'] == paired['state']
            assert rec['first_call']['seed'] == paired['noise_seed']
            cpu_trials[idx] = dict(success=rec['success'], steps=rec['policy_steps'])
    assert len(cpu_trials) == 10
    report['two_decoder_layers']['cpu_training_cpu_reference_rollouts'] = cpu_trials
    (work/'comparison.json').write_text(json.dumps(report,indent=2))
