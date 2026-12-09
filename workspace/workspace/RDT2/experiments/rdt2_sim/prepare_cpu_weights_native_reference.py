"""Exact CPU inputs and BF16/FP32 references for CPU-trained weights on NPU.

Five final seeds were fixed before CPU training. Three additional recorded frames
from successful development scene53 are diagnostics, not new independent trials.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from models.normalizer import LinearNormalizer
from models.rdt_runner import RDTRunner


def main():
    torch.set_num_threads(16); torch.set_num_interop_threads(1)
    assert torch.__version__ == '2.7.1+cpu' and not torch.cuda.is_available()
    assets = Path('/data/s2/minseok/rdt2-assets')
    root = assets / 'evidence/native_cpu_weights_20261108'; root.mkdir(exist_ok=True)
    output = root / 'cpu_reference.json'; assert not output.exists()
    training_root = assets / 'evidence/cpu_reactive_teacher_20261108'
    training = json.loads((training_root / 'training.json').read_text()); assert training['completed'] and training['best_step'] == 250
    protocol = json.loads((training_root / 'registration.json').read_text())
    weights = training_root / 'weights_step_000250.pt'
    sources = [Path(__file__), Path('experiments/rdt2_sim/paper_camera_worker.py'), Path('experiments/rdt2_sim/worker.py'),
        Path('experiments/rdt2_sim/bridge.py'), Path('models/rdt_runner.py'), *Path('models/rdt').glob('*.py')]
    report = {'completed': False, 'scope': __doc__, 'cpu_process_npu_access_denied': True, 'npu_executions': 0,
        'weights': str(weights), 'weights_sha256': hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest(),
        'training_device': 'CPU', 'cpu_optimizer_updates': 250, 'npu_training_updates': 0,
        'final_seeds': protocol['final_rollout_seeds'], 'cases': [],
        'source_sha256': {str(path): hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() for path in sources},
        'npu_comparison_gate_registered_before_execution': {'normalized_nrmse_max': .03, 'normalized_atol': .04, 'normalized_rtol': .04},
        'primary_numeric_reference': 'Original CPU FP32 expert and BF16 Qwen; also compare the actual CPU BF16 expert policy'}
    output.write_text(json.dumps(report, indent=2) + '\n')
    cases = []
    with (root / 'initial_physics.log').open('w') as log:
        process = subprocess.Popen(['/workspace/workspace/.venv/bin/python', '-m', 'experiments.rdt2_sim.paper_camera_worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        for seed in protocol['final_rollout_seeds']:
            process.stdin.write(json.dumps({'command': 'reset', 'seed': seed, 'label': 'native_cpu_weights_reference_initial'}) + '\n'); process.stdin.flush()
            obs = json.loads(process.stdout.readline())
            cases.append({'role': 'final_initial', 'seed': seed, 'query': 0, 'image': obs['image'],
                'instruction': obs['instruction'], 'initial_state_qpos': obs['metrics']['initial_state_qpos']})
        process.stdin.write(json.dumps({'command': 'close'}) + '\n'); process.stdin.flush(); process.stdin.close(); assert process.wait() == 0
    successful = assets / 'evidence/paper_cpu_20261108/simulation/reactive_cpu_trained_final_step250_threads16_development/seed_53'
    for query in [0, 6, 10]:
        cases.append({'role': 'recorded_success_diagnostic', 'seed': 53, 'query': query,
            'image': str(successful / f'observation_{query:03d}.jpg'), 'instruction': 'Lift the pot with both hands.',
            'recorded_actions': str(successful / f'action_{query:03d}.npz')})
    processor = AutoProcessor.from_pretrained(assets / 'qwen_processor', padding_side='left', use_fast=True, local_files_only=True)
    qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(assets / 'rdt2_vq', local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').eval().requires_grad_(False)
    qwen.model.layers = torch.nn.ModuleList(qwen.model.layers[:14]); qwen.lm_head = torch.nn.Identity()
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    expert = RDTRunner(config['action_dim'], config['pred_horizon'],
        {key: config[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
        config['act_pos_emb_config'], state_dim=config['state_dim'], dtype=torch.float32).eval()
    expert.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu', mmap=True), strict=True)
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params = torch.load(assets / 'rvq/umi_normalizer_wo_downsample_indentity_rot.pt', map_location='cpu', weights_only=True)
    normalizer = LinearNormalizer(); normalizer.params_dict = params; normalizer.requires_grad_(False)
    tensors = []
    for case in cases:
        image = Image.open(case['image']).convert('RGB')
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': case['instruction']}]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=False) + '<|im_start|>assistant\n<|quad_start|>'
        raw = dict(processor(text=[text], images=[[image]], return_tensors='pt', padding=True))
        noise = torch.randn((1, 24, 20), generator=torch.Generator().manual_seed(20261108 + case['seed'] * 1000 + case['query']))
        with torch.inference_mode():
            features = qwen(**raw, use_cache=True)
            cache = [features.past_key_values[index] for index in range(14)]
            with torch.autocast('cpu', dtype=torch.bfloat16):
                bf16 = expert.predict_action(lang_kv_cache=cache, lang_attn_mask=raw['attention_mask'].bool(),
                    state_tokens=torch.zeros(1, 1, 20), noisy_action=noise.clone()).float()
            actions_bf16 = normalizer['action'].unnormalize(bf16)
        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
            fp32 = expert.predict_action(lang_kv_cache=[tuple(value.float() for value in pair) for pair in cache],
                lang_attn_mask=raw['attention_mask'].bool(), state_tokens=torch.zeros(1, 1, 20), noisy_action=noise.clone())
            actions_fp32 = normalizer['action'].unnormalize(fp32)
        if case['role'] == 'recorded_success_diagnostic':
            actual = torch.from_numpy(np.load(case['recorded_actions'])['actions']).reshape(1, 24, 20)
            case['reproduces_actual_successful_cpu_policy_actions_bitwise'] = torch.equal(actions_bf16, actual)
            assert case['reproduces_actual_successful_cpu_policy_actions_bitwise']
        assert all(torch.isfinite(value).all() for value in [bf16, fp32, actions_bf16, actions_fp32])
        case['image_sha256'] = hashlib.file_digest(Path(case['image']).open('rb'), 'sha256').hexdigest()
        tensors.append(dict(case=case, raw_inputs=raw, noise=noise, normalized_bf16=bf16,
            normalized_fp32=fp32, actions_bf16=actions_bf16, actions_fp32=actions_fp32))
        report['cases'].append(case); output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(case), flush=True)
    path = root / 'cpu_reference.pt'; torch.save(tensors, path)
    bank = {str(seed): torch.stack([torch.randn((1, 24, 20), generator=torch.Generator().manual_seed(
        20261108 + seed * 1000 + query)) for query in range(25)]) for seed in [53, *protocol['final_rollout_seeds']]}
    bank_path = root / 'cpu_noise_bank.pt'; torch.save(bank, bank_path)
    assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest for path, digest in report['source_sha256'].items())
    report.update(completed=True, all_declared_sources_unchanged=True,
        evidence_sha256=hashlib.file_digest(path.open('rb'), 'sha256').hexdigest(),
        noise_bank_sha256=hashlib.file_digest(bank_path.open('rb'), 'sha256').hexdigest(),
        noise_bank_scope='All25 queries for each of six seeds generated in actual CPU policy Torch2.7.1, not regenerated in NPU Torch2.14')
    output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
