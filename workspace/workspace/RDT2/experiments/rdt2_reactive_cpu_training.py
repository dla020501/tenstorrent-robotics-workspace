"""CPU fine-tuning on state-triggered noisy simulated demonstrations.

This starts from the public FM checkpoint, never from our NPU-trained weights.
Practical data/learning variant; not a paper reproduction or matched CPU/NPU training comparison.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import gc
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers
from accelerate import Accelerator
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from models.normalizer import LinearNormalizer
from models.rdt_runner import RDTRunner
from rdt.dataset import collate_fn
from rdt.sample import compute_action_errors
from tenstorrent.shard_data import RobotShardStream


def validation(expert, records, normalizer, accelerator):
    expert.eval()
    rows = []
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026110837)
        for record in records:
            inputs = dict(lang_kv_cache=record['cache'], lang_attn_mask=record['mask'],
                          state_tokens=record['states'])
            with torch.autocast('cpu', dtype=torch.bfloat16):
                loss = expert.compute_loss(action_gt=record['normalized'], **inputs)
                noise = torch.randn(record['actions'].shape)
                normalized = expert.predict_action(noisy_action=noise, **inputs)
            predicted = normalizer['action'].unnormalize(normalized.float())
            errors = compute_action_errors(accelerator, predicted, record['actions'], 2)
            errors.update(flow_loss=float(loss), normalized_action_mse=float(
                torch.nn.functional.mse_loss(normalized.float(), record['normalized'])))
            assert all(np.isfinite(value) for value in errors.values())
            rows.append(errors)
    expert.train()
    summary = {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}
    summary.update(position_rmse_m=summary['action_mse_error_pos'] ** .5,
                   gripper_width_rmse_m=summary['action_mse_error_width'] ** .5)
    return summary


def main():
    assert torch.__version__ == '2.7.1+cpu' and transformers.__version__ == '4.51.3'
    assert not torch.cuda.is_available()
    torch.set_num_threads(16)
    torch.set_num_interop_threads(1)
    torch.manual_seed(2026110836)
    assets = Path('/data/s2/minseok/rdt2-assets')
    root = assets / 'evidence/cpu_reactive_teacher_20261108'
    root.mkdir(exist_ok=True)
    output = root / 'training.json'
    assert not output.exists(), 'Preserve existing training attempts'
    data_root = root / 'sim_dataset'
    collection = json.loads((data_root / 'collection.json').read_text())
    assert collection['completed'] and collection['dataset_qualified']
    data_protocol = json.loads((root / 'dataset_registration.json').read_text())
    datasets = {split: RobotShardStream([data_root / split / 'shards/shard-000000.tar'],
                                      data_root / 'instructions.json', seed=2026110835)
                for split in ['train', 'heldout']}
    assert len(collection['accepted_seeds']['train']) >= 8 and len(collection['accepted_seeds']['heldout']) >= 2
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    weights_path = Path(Path('outputs/tenstorrent/checkpoint/weights_path.txt').read_text().strip())
    paths = [Path(__file__), Path('models/rdt_runner.py'), Path('rdt/dataset.py'), Path('rdt/sample.py'),
             Path('tenstorrent/shard_data.py'), *Path('models/rdt').glob('*.py')]
    hashes = {str(path): hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() for path in paths}
    registration = {
        'registered_utc': datetime.now(timezone.utc).isoformat(), 'scope': __doc__,
        'initialization': 'original published RDT2-FM, no prior NPU training',
        'initial_weights': str(weights_path),
        'initial_weights_sha256': hashlib.file_digest(weights_path.open('rb'), 'sha256').hexdigest(),
        'datasets': {key: value.manifest for key, value in datasets.items()},
        'camera_correction': 'Native camera1,left then camera0,right JPEG; no post-decode swapping; action arms unchanged',
        'training_demonstration_seeds': collection['accepted_seeds']['train'], 'validation_demonstration_seeds': collection['accepted_seeds']['heldout'],
        'memorization_rollout_seeds': [collection['accepted_seeds']['train'][0]], 'development_rollout_seeds': data_protocol['development_rollout_seeds'],
        'final_rollout_seeds': data_protocol['final_rollout_seeds'],
        'updates': 1000, 'effective_batch_size': 32, 'micro_batch_size': 16, 'accumulation_steps': 2,
        'sampler': 'deterministic shuffled epochs over all accepted training frames',
        'optimizer': 'AdamW', 'learning_rate': 3e-5, 'warmup_updates': 100,
        'betas': [.9, .999], 'weight_decay': .01, 'eps': 1e-8, 'gradient_clip': 1.,
        'precision': 'FP32 master parameters/AdamW; CPU BF16 autocast; frozen Qwen BF16',
        'attention': 'PyTorch CPU SDPA default backend', 'state': 'published zero state20',
        'checkpoint_selection': 'minimum heldout normalized action MSE at steps0,250,500,750,1000; no rollout outcomes',
        'torch_version': torch.__version__, 'transformers_version': transformers.__version__,
        'cpu_threads': 16, 'npu_executions': 0, 'cuda_executions': 0,
        'not_a_matched_npu_training_comparison': 'Reactive demonstrations, more accepted episodes, native JPEGs,batch32,LR3e-5,warmup100 differ from prior CPU control and NPU training',
        'paper_differences': ['Curated reactive simulated demonstrations, not50K updates of real robot data',
                              'Public checkpoint horizon24/state20, paper Appendix D.3 horizon32/state14',
                              'Frozen feature cache without image augmentation; CPU mixed precision instead of CUDA DeepSpeed'],
        'source_sha256': hashes}
    (root / 'registration.json').write_text(json.dumps(registration, indent=2) + '\n')
    report = {'completed': False, 'actual_optimizer_updates': 0, 'stage': 'caching corrected images on CPU',
              'cpu_process_npu_access_denied': True, 'npu_executions': 0, 'cuda_executions': 0,
              'cache_records': [], 'validation': [], 'updates': []}
    output.write_text(json.dumps(report, indent=2) + '\n')
    processor = AutoProcessor.from_pretrained(assets / 'qwen_processor', padding_side='left',
                                            use_fast=True, local_files_only=True)
    qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        assets / 'rdt2_vq', local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').eval().requires_grad_(False)
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params = torch.load(assets / 'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',
                            map_location='cpu', weights_only=True)
    normalizer = LinearNormalizer(); normalizer.params_dict = params
    normalizer.requires_grad_(False)
    records = {}
    for split, dataset in datasets.items():
        records[split] = []
        for index in range(len(dataset)):
            sample = dataset[index]
            image = np.asarray(sample['image'])
            assert image.shape == (384, 768, 3)
            assert sample['meta']['image_camera_order'] == [1, 0]
            batch = collate_fn([sample], processor, dataset.instructions, image_corruption=False, state_dim=20)
            raw = dict(batch['vision_language_model_inputs'])
            begin = time.monotonic()
            # Ordinary no-grad tensors can subsequently be saved by expert autograd.
            with torch.no_grad():
                result = qwen(**raw, use_cache=True)
            cache = [tuple(t.detach().clone() for t in result.past_key_values[i])
                     for i in config['selected_layers']]
            record = {'cache': cache, 'mask': raw['attention_mask'].bool(), 'states': batch['states'],
                      'actions': batch['actions'].float(), 'key': sample['key'], 'meta': sample['meta'],
                      'normalized': normalizer['action'].normalize(batch['actions'].float())}
            assert all(not tensor.is_inference() for pair in cache for tensor in pair)
            records[split].append(record)
            report['cache_records'].append({'split': split, 'key': sample['key'],
                                           'seconds': time.monotonic() - begin,
                                           'cache_shape': list(cache[0][0].shape),
                                           'corrected_image_sha256': hashlib.sha256(sample['image'].tobytes()).hexdigest()})
            output.write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({'cache': split, 'index': index + 1, 'total': len(dataset)}), flush=True)
    del qwen, result, raw, batch, cache
    gc.collect()
    torch.save(records, root / 'corrected_cpu_features.pt')
    expert = RDTRunner(config['action_dim'], config['pred_horizon'],
                       {key: config[key] for key in ['rdt', 'act_adaptor', 'state_adaptor', 'noise_scheduler']},
                       config['act_pos_emb_config'], state_dim=config['state_dim'], dtype=torch.float32)
    expert.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True, mmap=True), strict=True)
    assert all(param.device.type == 'cpu' and param.dtype == torch.float32 for param in expert.parameters())
    optimizer = torch.optim.AdamW(expert.parameters(), lr=3e-5, betas=(.9, .999), eps=1e-8, weight_decay=.01)
    accelerator = Accelerator(cpu=True)
    baseline = validation(expert, records['heldout'], normalizer, accelerator)
    report['validation'].append({'step': 0, **baseline})
    best = baseline['normalized_action_mse']
    torch.save(expert.state_dict(), root / 'best_weights.pt')
    report['best_step'] = 0
    print(json.dumps({'validation_step': 0, **baseline}), flush=True)
    report['stage'] = 'direct CPU training'
    output.write_text(json.dumps(report, indent=2) + '\n')
    for step in range(1000):
        begin = time.monotonic()
        selected = datasets['train'].indices(32)
        optimizer.zero_grad(set_to_none=True)
        learning_rate = 3e-5 * min((step + 1) / 100, 1.)
        for group in optimizer.param_groups:
            group['lr'] = learning_rate
        losses = []
        for start in range(0, 32, 16):
            rows = [records['train'][index] for index in selected[start:start + 16]]
            inputs = {'lang_kv_cache': [tuple(torch.cat([row['cache'][layer][part] for row in rows])
                                              for part in range(2)) for layer in range(len(config['selected_layers']))],
                      'lang_attn_mask': torch.cat([row['mask'] for row in rows]),
                      'state_tokens': torch.cat([row['states'] for row in rows]),
                      'action_gt': torch.cat([row['normalized'] for row in rows])}
            with torch.autocast('cpu', dtype=torch.bfloat16):
                loss = expert.compute_loss(**inputs)
            assert torch.isfinite(loss)
            (loss / 2).backward()
            losses.append(float(loss.detach()))
        active = {name: param for name, param in expert.named_parameters() if param.grad is not None}
        if step == 0:
            assert len(active) == 250, len(active)
            assert all(torch.isfinite(param.grad).all() for param in active.values())
            report['first_backward'] = {'active_gradient_tensors': len(active),
                                       'inactive_parameter_names': [name for name, param in expert.named_parameters() if param.grad is None],
                                       'all_active_gradients_finite': True}
            tracked_name = 'model.final_layer.ffn.fc2.weight'
            tracked_before = active[tracked_name].detach().clone()
        gradient_norm = torch.nn.utils.clip_grad_norm_(expert.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        datasets['train'].commit(32)
        if step == 0:
            delta = float((active[tracked_name].detach() - tracked_before).abs().max())
            assert delta > 0
            report['first_backward'].update(tracked_parameter=tracked_name, maximum_actual_parameter_update=delta)
        row = {'step': step + 1, 'flow_loss': sum(losses) / len(losses), 'learning_rate': learning_rate,
               'gradient_norm_before_clip': float(gradient_norm), 'seconds': time.monotonic() - begin,
               'unique_examples': len(set(selected))}
        report['updates'].append(row)
        report['actual_optimizer_updates'] = step + 1
        output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(row), flush=True)
        if (step + 1) % 250 == 0:
            metrics = validation(expert, records['heldout'], normalizer, accelerator)
            report['validation'].append({'step': step + 1, **metrics})
            if metrics['normalized_action_mse'] < best:
                best = metrics['normalized_action_mse']; report['best_step'] = step + 1
                torch.save(expert.state_dict(), root / 'best_weights.pt')
            torch.save(expert.state_dict(), root / f'weights_step_{step + 1:06d}.pt')
            torch.save({'model': expert.state_dict(), 'optimizer': optimizer.state_dict(),
                        'sampler': datasets['train'].state_dict(), 'torch_rng': torch.get_rng_state(),
                        'step': step + 1}, root / 'latest_training_checkpoint.pt')
            output.write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({'validation_step': step + 1, **metrics}), flush=True)
    assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest
               for path, digest in hashes.items())
    target = root / 'best_weights.pt'
    report.update(completed=True, stage='CPU training complete; CPU-trained rollout evaluation pending',
                  all_declared_sources_unchanged=True, finished_utc=datetime.now(timezone.utc).isoformat(),
                  selected_weights={'path': str(target), 'sha256': hashlib.file_digest(target.open('rb'), 'sha256').hexdigest()})
    output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
