"""CPU FP32 expert control on the BF16-successful development scene53.

Posthoc precision diagnostic motivated by CPU BF16 success and NPU FP32 failure.
Uses the same CPU-trained weights, image contract, state and saved CPU noise bank.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import subprocess
from pathlib import Path

import torch
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from models.normalizer import LinearNormalizer
from models.rdt_runner import RDTRunner


def main():
    torch.set_num_threads(16); torch.set_num_interop_threads(1)
    assert torch.__version__ == '2.7.1+cpu' and not torch.cuda.is_available()
    assets = Path('/data/s2/minseok/rdt2-assets'); root = assets / 'evidence/native_cpu_weights_20261108'
    output = root / 'cpu_math_scene53.json'; assert not output.exists()
    reference = json.loads((root / 'cpu_reference.json').read_text()); assert reference['completed']
    weights = Path(reference['weights'])
    assert hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest() == reference['weights_sha256']
    bank = torch.load(root / 'cpu_noise_bank.pt', weights_only=True, map_location='cpu')
    first = next(row for row in torch.load(root / 'cpu_reference.pt', weights_only=True, map_location='cpu')
                 if row['case']['seed'] == 53 and row['case']['query'] == 0)
    sources = [Path(__file__), Path('experiments/rdt2_sim/paper_camera_worker.py'),
        Path('experiments/rdt2_sim/worker.py'), Path('experiments/rdt2_sim/bridge.py'),
        Path('models/rdt_runner.py'), *Path('models/rdt').glob('*.py')]
    report = {'completed': False, 'scope': __doc__, 'posthoc': True, 'training_device': 'CPU',
        'cpu_updates_in_checkpoint': 250, 'npu_executions': 0, 'cuda_executions': 0,
        'cpu_process_npu_access_denied': True, 'qwen_attention_backend': 'CPU Math, compared with prior default/Flash Qwen', 'expert_precision': 'FP32', 'conditioner_precision': 'BF16',
        'weights_sha256': reference['weights_sha256'], 'stage': 'loading CPU precision control', 'episodes': [],
        'source_sha256': {str(path): hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() for path in sources}}
    output.write_text(json.dumps(report, indent=2) + '\n')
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
    with (root / 'cpu_math_scene53_physics.log').open('w') as log:
        process = subprocess.Popen(['/workspace/workspace/.venv/bin/python', '-m', 'experiments.rdt2_sim.paper_camera_worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        process.stdin.write(json.dumps({'command': 'reset', 'seed': 53, 'label': 'cpu_trained250_math_development_diagnostic'}) + '\n'); process.stdin.flush()
        obs = json.loads(process.stdout.readline()); query = 0
        assert hashlib.file_digest(Path(obs['image']).open('rb'), 'sha256').hexdigest() == first['case']['image_sha256']
        while not obs['done']:
            image = Image.open(obs['image']).convert('RGB')
            messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': obs['instruction']}]}]
            text = processor.apply_chat_template(messages, add_generation_prompt=False) + '<|im_start|>assistant\n<|quad_start|>'
            raw = dict(processor(text=[text], images=[[image]], return_tensors='pt', padding=True))
            with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
                features = qwen(**raw, use_cache=True)
                cache = [tuple(value.float() for value in features.past_key_values[index]) for index in range(14)]
            with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
                normalized = expert.predict_action(lang_kv_cache=cache, lang_attn_mask=raw['attention_mask'].bool(),
                    state_tokens=torch.zeros(1, 1, 20), noisy_action=bank['53'][query].clone())
                actions = normalizer['action'].unnormalize(normalized).reshape(24, 20)
            if query == 0:
                report['first_normalized_actions_bitwise_match_registered_fp32_reference'] = torch.equal(normalized, first['normalized_fp32'])
                report['first_normalized_nrmse_vs_default_conditioner'] = float((normalized.double()-first['normalized_fp32'].double()).norm()/first['normalized_fp32'].double().norm())
            assert torch.isfinite(actions).all()
            process.stdin.write(json.dumps({'command': 'chunk', 'actions': actions.tolist()}) + '\n'); process.stdin.flush()
            obs = json.loads(process.stdout.readline()); query += 1
            report['stage'] = f'CPU FP32 development scene53 frame{obs["steps"]}/600'; output.write_text(json.dumps(report, indent=2) + '\n')
        report['episodes'].append(dict(obs['metrics'], split='development_diagnostic', video=str(Path(obs['image']).parent / 'rollout.mp4')))
        process.stdin.write(json.dumps({'command': 'close'}) + '\n'); process.stdin.flush(); process.stdin.close(); assert process.wait() == 0
    assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest for path, digest in report['source_sha256'].items())
    report.update(completed=True, all_declared_sources_unchanged=True, stage='CPU Math Qwen precision control complete')
    output.write_text(json.dumps(report, indent=2) + '\n'); print(json.dumps(report['episodes'], indent=2), flush=True)


if __name__ == '__main__':
    main()
