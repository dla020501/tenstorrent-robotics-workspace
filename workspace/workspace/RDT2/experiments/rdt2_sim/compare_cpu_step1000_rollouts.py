"""Posthoc CPU250-vs-CPU1000 checkpoint comparison on the same five scenes.

Weights are already fixed; no retraining or task-based checkpoint selection.
These reuse the CPU250 final seeds and are not five new independent test scenes.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import subprocess
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from models.normalizer import LinearNormalizer
from models.rdt_runner import RDTRunner


def main():
    torch.set_num_threads(16); torch.set_num_interop_threads(1)
    assert torch.__version__ == '2.7.1+cpu' and not torch.cuda.is_available()
    assets = Path('/data/s2/minseok/rdt2-assets'); root = assets / 'evidence/cpu_reactive_teacher_20261108'
    path = root / 'cpu_step1000_paired_final_rollouts.json'; assert not path.exists()
    original = json.loads((root / 'cpu_trained_rollouts.json').read_text()); assert original['completed']
    seeds = [row['seed'] for row in original['episodes'] if row['split'] == 'final']; assert seeds == [1201, 1213, 1217, 1223, 1229]
    weights = root / 'weights_step_001000.pt'
    bank = torch.load(assets / 'evidence/native_cpu_weights_20261108/cpu_noise_bank.pt', weights_only=True, map_location='cpu')
    sources = [Path(__file__), Path('experiments/rdt2_sim/paper_camera_worker.py'), Path('experiments/rdt2_sim/worker.py'),
        Path('experiments/rdt2_sim/bridge.py'), Path('models/rdt_runner.py'), *Path('models/rdt').glob('*.py')]
    report = {'completed': False, 'scope': __doc__, 'posthoc_checkpoint_comparison': True,
        'cpu_process_npu_access_denied': True, 'npu_executions': 0, 'cuda_executions': 0, 'actual_cpu_optimizer_updates_in_checkpoint': 1000,
        'weights': str(weights), 'weights_sha256': hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest(),
        'comparison_cpu250_report': str(root / 'cpu_trained_rollouts.json'), 'stage': 'loading CPU1000', 'episodes': [],
        'source_sha256': {str(source): hashlib.file_digest(source.open('rb'), 'sha256').hexdigest() for source in sources}}
    path.write_text(json.dumps(report, indent=2) + '\n')
    processor = AutoProcessor.from_pretrained(assets / 'qwen_processor', padding_side='left', use_fast=True, local_files_only=True)
    qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(assets / 'rdt2_vq', local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').eval().requires_grad_(False)
    qwen.model.layers = torch.nn.ModuleList(qwen.model.layers[:14]); qwen.lm_head = torch.nn.Identity()
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    expert = RDTRunner(config['action_dim'], config['pred_horizon'],
        {key: config[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
        config['act_pos_emb_config'], state_dim=config['state_dim'], dtype=torch.float32).eval()
    expert.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True, mmap=True), strict=True)
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params = torch.load(assets / 'rvq/umi_normalizer_wo_downsample_indentity_rot.pt', map_location='cpu', weights_only=True)
    normalizer = LinearNormalizer(); normalizer.params_dict = params; normalizer.requires_grad_(False)
    with (root / 'cpu_step1000_paired_final_physics.log').open('w') as log:
        process = subprocess.Popen(['/workspace/workspace/.venv/bin/python', '-m', 'experiments.rdt2_sim.paper_camera_worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        for seed in seeds:
            process.stdin.write(json.dumps({'command': 'reset', 'seed': seed, 'label': 'cpu_reactive_step1000_paired_final'}) + '\n'); process.stdin.flush()
            obs = json.loads(process.stdout.readline()); query = 0
            before = next(row for row in original['episodes'] if row['seed'] == seed)
            before_image = Path(before['video']).parent / 'observation_000.jpg'
            assert hashlib.file_digest(Path(obs['image']).open('rb'), 'sha256').hexdigest() == hashlib.file_digest(before_image.open('rb'), 'sha256').hexdigest()
            assert obs['metrics']['initial_state_qpos'] == before['initial_state_qpos']
            while not obs['done']:
                image = Image.open(obs['image']).convert('RGB')
                messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': obs['instruction']}]}]
                text = processor.apply_chat_template(messages, add_generation_prompt=False) + '<|im_start|>assistant\n<|quad_start|>'
                raw = dict(processor(text=[text], images=[[image]], return_tensors='pt', padding=True))
                with torch.inference_mode():
                    features = qwen(**raw, use_cache=True)
                    cache = [features.past_key_values[index] for index in range(14)]
                    with torch.autocast('cpu', dtype=torch.bfloat16):
                        normalized = expert.predict_action(lang_kv_cache=cache, lang_attn_mask=raw['attention_mask'].bool(),
                            state_tokens=torch.zeros(1, 1, 20), noisy_action=bank[str(seed)][query].clone())
                    actions = normalizer['action'].unnormalize(normalized.float()).reshape(24, 20)
                assert torch.isfinite(actions).all()
                process.stdin.write(json.dumps({'command': 'chunk', 'actions': actions.tolist()}) + '\n'); process.stdin.flush()
                obs = json.loads(process.stdout.readline()); query += 1
                report['stage'] = f'CPU1000 paired seed{seed} frame{obs["steps"]}/600'; path.write_text(json.dumps(report, indent=2) + '\n')
            report['episodes'].append(dict(obs['metrics'], initial_inputs_match_cpu250=True,
                video=str(Path(obs['image']).parent / 'rollout.mp4')))
            path.write_text(json.dumps(report, indent=2) + '\n')
        process.stdin.write(json.dumps({'command': 'close'}) + '\n'); process.stdin.flush(); process.stdin.close(); assert process.wait() == 0
    assert all(hashlib.file_digest(Path(source).open('rb'), 'sha256').hexdigest() == digest for source, digest in report['source_sha256'].items())
    report.update(completed=True, all_declared_sources_unchanged=True, stage='CPU1000 paired checkpoint simulation complete',
        successes=sum(row['success'] for row in report['episodes']), stable_successes=sum(row['stable_success'] for row in report['episodes']))
    path.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
