"""Original CPU FP32 policy on recorded NPU trajectory inputs, before/after tuning.

Diagnostic only: no NPU model fallback, simulator rerun or checkpoint selection.
Includes later failed inputs, beyond the original eight fixed-input comparisons.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from experiments.rdt2_sim.bridge import decode_chunk
from models.normalizer import LinearNormalizer
from models.rdt_runner import RDTRunner


def main():
    torch.set_num_threads(16); torch.set_num_interop_threads(1)
    assert torch.__version__ == '2.7.1+cpu' and not torch.cuda.is_available()
    assets = Path('/data/s2/minseok/rdt2-assets'); evidence = assets / 'evidence'
    root = evidence / 'native_cpu_initialized_20261108'
    after = json.loads((root / 'rollouts_after200.json').read_text()); assert after['completed']
    baseline = json.loads((root / 'rollouts_before.json').read_text()); assert baseline['completed']
    transfer_root = evidence / 'native_cpu_weights_20261108'
    transfer = json.loads((transfer_root / 'native_rollouts.json').read_text()); assert transfer['completed']
    path = root / 'cpu_numeric_on_native_trajectories.json'; assert not path.exists()
    sources = [Path(__file__), Path('experiments/rdt2_sim/bridge.py'), Path('models/rdt_runner.py'), *Path('models/rdt').glob('*.py')]
    report = {'completed': False, 'scope': __doc__, 'cpu_process_npu_access_denied': True, 'npu_executions': 0,
        'used_for_checkpoint_selection': False, 'posthoc': True, 'records': [],
        'reference_precision': 'Original CPU FP32 expert with BF16 Qwen,official Torch2.7.1/Transformers4.51.3',
        'native_normalized_values': 'Recovered from recorded physical actions with original affine normalizer; adds only affine FP32 round-trip rounding',
        'existing_gate': {'normalized_nrmse_max': .03, 'normalized_atol': .04, 'normalized_rtol': .04},
        'source_sha256': {str(source): hashlib.file_digest(source.open('rb'), 'sha256').hexdigest() for source in sources}}
    processor = AutoProcessor.from_pretrained(assets / 'qwen_processor', padding_side='left', use_fast=True, local_files_only=True)
    qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(assets / 'rdt2_vq', local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').eval().requires_grad_(False)
    qwen.model.layers = torch.nn.ModuleList(qwen.model.layers[:14]); qwen.lm_head = torch.nn.Identity()
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    expert = RDTRunner(config['action_dim'], config['pred_horizon'],
        {key: config[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
        config['act_pos_emb_config'], state_dim=config['state_dim'], dtype=torch.float32).eval()
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params = torch.load(assets / 'rvq/umi_normalizer_wo_downsample_indentity_rot.pt', map_location='cpu', weights_only=True)
    normalizer = LinearNormalizer(); normalizer.params_dict = params; normalizer.requires_grad_(False)
    batches = [('cpu250_development53', transfer, 53, transfer_root / 'cpu_noise_bank.pt', [6, 24]),
        ('cpu250_paired_before', baseline, 1301, root / 'paired_noise_bank.pt', None),
        ('cpu250_native200_after', after, 1301, root / 'paired_noise_bank.pt', None)]
    tensors = []
    for label, native, seed, noise_path, queries in batches:
        weights = Path(native['weights']); assert hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest() == native['weights_sha256']
        expert.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True, mmap=True), strict=True)
        bank = torch.load(noise_path, weights_only=True, map_location='cpu')
        episode = next(row for row in native['episodes'] if row['seed'] == seed); directory = Path(episode['video']).parent
        count = len(list(directory.glob('action_*.npz')))
        if queries is None: queries = sorted(set([0, count // 2, count - 1]))
        for query in queries:
            image_path = directory / f'observation_{query:03d}.jpg'; image = Image.open(image_path).convert('RGB')
            instruction = 'Lift the pot with both hands.'
            messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': instruction}]}]
            text = processor.apply_chat_template(messages, add_generation_prompt=False) + '<|im_start|>assistant\n<|quad_start|>'
            raw = dict(processor(text=[text], images=[[image]], return_tensors='pt', padding=True))
            with torch.inference_mode():
                features = qwen(**raw, use_cache=True)
                cache = [tuple(value.float() for value in features.past_key_values[index]) for index in range(14)]
            with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
                expected = expert.predict_action(lang_kv_cache=cache, lang_attn_mask=raw['attention_mask'].bool(),
                    state_tokens=torch.zeros(1, 1, 20), noisy_action=bank[str(seed)][query].clone())
                cpu_actions = normalizer['action'].unnormalize(expected).reshape(24, 20)
            stored = np.load(directory / f'action_{query:03d}.npz'); native_actions = torch.from_numpy(stored['actions']).reshape(1, 24, 20)
            actual = normalizer['action'].normalize(native_actions).float()
            difference = actual.double() - expected.double()
            error = float(difference.norm() / expected.double().norm().clamp_min(1e-30))
            within_close = bool(torch.all((actual - expected).abs() <= .04 + .04 * expected.abs()))
            native_targets = decode_chunk(stored['anchors'], native_actions.reshape(24, 20).numpy())
            cpu_targets = decode_chunk(stored['anchors'], cpu_actions.numpy())
            tcp_rmse = float(np.mean([(a[:, :3, 3] - b[:, :3, 3]) ** 2 for a, b in zip(native_targets, cpu_targets)]) ** .5)
            row = {'phase': label, 'seed': seed, 'query': query, 'image': str(image_path),
                'weights_sha256': native['weights_sha256'], 'normalized_nrmse': error,
                'normalized_max_abs': float(difference.abs().max()), 'tcp_target_position_rmse_m': tcp_rmse,
                'existing_allclose_gate_passed': within_close, 'existing_nrmse_gate_passed': error <= .03}
            report['records'].append(row); path.write_text(json.dumps(report, indent=2) + '\n')
            tensors.append({'case': row, 'raw_inputs': raw, 'instruction': instruction,
                'cpu_normalized': expected, 'cpu_actions': cpu_actions, 'native_actions': native_actions})
            print(json.dumps(row), flush=True)
    artifact = root / 'cpu_numeric_on_native_trajectories.pt'; torch.save(tensors, artifact)
    assert all(hashlib.file_digest(Path(source).open('rb'), 'sha256').hexdigest() == digest for source, digest in report['source_sha256'].items())
    report.update(completed=True, all_declared_sources_unchanged=True,
        all_existing_numeric_gates_passed=all(row['existing_allclose_gate_passed'] and row['existing_nrmse_gate_passed'] for row in report['records']),
        artifact_sha256=hashlib.file_digest(artifact.open('rb'), 'sha256').hexdigest())
    path.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
