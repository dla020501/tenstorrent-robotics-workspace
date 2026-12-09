"""200 real NPU AdamW steps initialized from the CPU250 reactive policy.

This is a CPU-trained warm start, not NPU training from the public initialization.
All learned frozen features and expert forward/backward/optimizer run on PCI5.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'
os.environ.pop('TT_METAL_WATCHER', None)

import torch
import ttnn
import ttml
from ttml.common.utils import no_grad

from experiments.rdt2_sim.frozen_attention import MatrixCoreAttentionVision, MatrixCoreAttentionLanguage
from experiments.rdt2_sim.train_sim_cached import persist, stage_cache, validate
from rdt.dataset import collate_fn
from tenstorrent.checkpoint_layout import to_ttml_layout
from tenstorrent.shard_data import RobotShardStream
from tenstorrent.train_fm import NativeFMTrainer, sample_flow_inputs
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    evidence = Path('/data/s2/minseok/rdt2-assets/evidence')
    root = evidence / 'native_cpu_initialized_20261108'
    plan = json.loads((root / 'registration.json').read_text())
    assert not (root / 'sim_training.json').exists()
    assert plan['native_updates'] == 200 and plan['effective_batch'] == 2 and plan['learning_rate'] == 1e-5
    initial = Path(plan['initial_weights'])
    assert hashlib.file_digest(initial.open('rb'), 'sha256').hexdigest() == plan['initial_weights_sha256']
    dataset = evidence / 'cpu_reactive_teacher_20261108/sim_dataset'
    report = {'completed': False, 'scope': __doc__, 'stage': 'opening PCI5', 'updates': [],
        'training_device': 'NPU PCI5', 'initialization': {'path': str(initial), 'sha256': plan['initial_weights_sha256'], 'cpu_updates': 250},
        'native_updates_planned': 200, 'batch': 2, 'learning_rate': 1e-5, 'checkpoint_selection': 'fixed final step200, no task-based selection',
        'learned_cpu_operations': 0, 'conditioner_frozen_tensors': 729, 'expert_active_gradient_tensors': 250}
    persist(root, report); assert not device_handles()
    context = ttml.autograd.AutoContext.get_instance(); context.open_device([1, 1], [0])
    assert device_handles() == [5]; device = context.get_device()
    trainer = NativeFMTrainer(batch_size=2, learning_rate=1e-5, total_steps=1000000,
        schedule='constant', warmup_steps=0, dtype=ttnn.float32)
    trainer.conditioner.vision.__class__ = MatrixCoreAttentionVision
    trainer.conditioner.language.__class__ = MatrixCoreAttentionLanguage
    weights = torch.load(initial, weights_only=True, map_location='cpu', mmap=True)
    config = trainer.expert.config; head_dim = config['rdt']['hidden_size'] // config['rdt']['num_heads']
    for name, parameter in trainer.expert.parameters.items():
        value = to_ttml_layout(name, weights[name].float(), config['rdt']['num_kv_heads'], head_dim)
        parameter.set_value(ttnn.from_torch(value, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device))
    del weights
    # Recreate FP32 AdamW master values after loading the CPU initialization.
    trainer.optimizer = ttml.optimizers.AdamWFullPrecision(trainer.parameters,
        ttml.optimizers.AdamWFullPrecisionConfig.make(lr=1e-5, beta1=.9, beta2=.999, epsilon=1e-8, weight_decay=.01))
    trainer.data = RobotShardStream(sorted((dataset / 'train/shards').glob('*.tar')), dataset / 'instructions.json', 2026110863)
    heldout = RobotShardStream(sorted((dataset / 'heldout/shards').glob('*.tar')), dataset / 'instructions.json', 2026110863)
    assert len(trainer.data) == 285 and len(heldout) == 70
    heldout_indices = [index * (len(heldout) - 1) // 7 for index in range(8)]
    trainer.run_config.update(seed=2026110863, dataset='reactive simulated demonstrations', frozen_conditioner_cache=True,
        cpu_initialization_updates=250, native_updates=200)
    trainer.versions.update(initial_cpu_weights_sha256=plan['initial_weights_sha256'],
        demonstration_manifest_sha256=hashlib.file_digest((dataset / 'collection.json').open('rb'), 'sha256').hexdigest())
    sources = [Path(__file__), Path('experiments/rdt2_sim/train_sim_cached.py'),
        Path('experiments/rdt2_sim/frozen_matrix_core.py'), Path('experiments/rdt2_sim/frozen_attention.py'), root / 'registration.json']
    trainer.source_sha256.update({str(path): hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() for path in sources})
    report.update(source_sha256=trainer.source_sha256, training_dataset_fingerprint=trainer.data.fingerprint,
        validation_dataset_fingerprint=heldout.fingerprint, validation_indices=heldout_indices,
        unique_training_frames=285, validation_frames=8, run_config=trainer.run_config)
    cache_root = root / 'native_conditioner_cache'; cache_root.mkdir(exist_ok=True)
    caches = {}; validation_caches = {}
    with no_grad():
        for data, indices, split in [(trainer.data, list(range(285)), 'train'), (heldout, heldout_indices, 'heldout')]:
            for index in indices:
                context.reset_graph(); sample = data[index]; key = sample['key']
                report['stage'] = f'NPU frozen Qwen cache {len(caches) + 1}/293'; persist(root, report)
                batch = collate_fn([sample], trainer.processor, data.instructions, image_corruption=False, state_dim=20)
                raw = dict(batch['vision_language_model_inputs']); begin = time.monotonic()
                _, kv, _, length = trainer.conditioner.forward(raw, return_cache=True)
                pairs = [tuple(ttnn.to_torch(ttnn.typecast(value.get_value(ttml.autograd.PreferredPrecision.NATIVE), ttnn.float32))
                    for value in kv[layer]) for layer in config['selected_layers']]
                padded = pairs[0][0].shape[-2]
                mask = torch.nn.functional.pad(raw['attention_mask'].float(), (0, padded - length)).reshape(1, 1, 1, padded).expand(1, 1, 32, padded).contiguous()
                cache = {'kv': pairs, 'mask': mask, 'action': torch.from_numpy(sample['action']), 'key': key,
                    'native_conditioner_seconds': time.monotonic() - begin}
                torch.save(cache, cache_root / f'{key}.pt'); caches[key] = cache
                if split == 'heldout': validation_caches[key] = cache
                trainer.conditioner.vision.trace.clear(); trainer.conditioner.language.trace.clear()
    context.reset_graph(); del trainer.conditioner; ttnn.synchronize_device(device)
    report.update(frozen_conditioner_device_weights_released_after_cache=True,
        cache_generation_completed=True, cache_samples=len(caches)); persist(root, report)
    validate(trainer, validation_caches, report, root, 'heldout_before')
    for update in range(200):
        begin = time.monotonic(); trainer.accumulator.reset(); indices = trainer.data.indices(2); losses = []; keys = []
        report['stage'] = f'NPU actual AdamW update {update + 1}/200'; persist(root, report)
        for micro, index in enumerate(indices):
            context.reset_graph(); trainer.optimizer.zero_grad(); key = trainer.data.samples[index][1]
            state, target, pairs, mask = stage_cache(trainer, caches[key], device)
            noise, timestep = sample_flow_inputs(device, trainer.data.consumed + micro, 2026110863, ttnn.float32)
            loss = trainer.expert.loss(state, target, noise, timestep, pairs, mask)
            value = float(loss.to_numpy(ttnn.float32, precision=ttml.autograd.PreferredPrecision.NATIVE).reshape(-1)[0])
            loss.backward(False); assert all(parameter.is_grad_initialized() for parameter in trainer.parameters.values())
            trainer.accumulator.add(); losses.append(value); keys.append(key); trainer.expert.trace.clear()
        trainer.accumulator.finish(); norm = float(ttnn.to_torch(trainer.clip()).reshape(-1)[0]); trainer.optimizer.step()
        trainer.completed_steps += 1; trainer.data.commit(2); ttnn.synchronize_device(device)
        row = {'step': update + 1, 'keys': keys, 'loss': sum(losses) / 2, 'micro_losses': losses,
            'gradient_norm': norm, 'seconds': time.monotonic() - begin, 'learning_rate': trainer.optimizer.get_lr()}
        assert torch.isfinite(torch.tensor([row['loss'], norm])).all()
        report['updates'].append(row); persist(root, report); print(json.dumps(row), flush=True)
    validate(trainer, validation_caches, report, root, 'heldout_after200')
    checkpoint = root / 'native_step200.checkpoint'; trainer.save(checkpoint)
    exported = trainer.expert.export_checkpoint(); target = root / 'native_step200_weights.pt'; torch.save(exported, target)
    initial_tensors = torch.load(initial, weights_only=True, map_location='cpu', mmap=True)
    assert len(exported) == len(initial_tensors) == 292
    changes = []
    for name, value in exported.items():
        assert torch.isfinite(value).all() and value.dtype == torch.float32
        if not torch.equal(value, initial_tensors[name]):
            changes.append({'name': name, 'max_abs_change': float((value - initial_tensors[name]).abs().max())})
    assert changes and trainer.completed_steps == 200 and trainer.data.consumed == 400
    report.update(completed_steps=200, consumed_samples=400, parameter_changes=changes, changed_tensors=len(changes),
        trained_weights={'path': str(target), 'sha256': hashlib.file_digest(target.open('rb'), 'sha256').hexdigest()},
        checkpoint={'path': str(checkpoint), 'sha256': hashlib.file_digest(checkpoint.open('rb'), 'sha256').hexdigest()})
    assert all(hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest() == digest for path, digest in trainer.source_sha256.items())
    report.update(completed=True, all_declared_sources_unchanged=True, stage='200 actual NPU updates complete; paired simulation pending')
    context.reset_graph(); ttml.close_device_mesh(); persist(root, report)


if __name__ == '__main__':
    main()
