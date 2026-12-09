"""One-shot update-boundary checkpoint hook for the already-running native trainer.

Installation is queued through CPython's pending-call API. No guarded source,
model operation, gradient, or optimizer state is edited by this module.
"""
import hashlib
import json
import os
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path


def tensor_record_count(node):
    if not isinstance(node, dict):
        return 0
    if 'named_parameters' in node:
        return len(node['named_parameters'])
    return sum(tensor_record_count(value) for value in node.values())


def checkpoint_boundary(root, device, step, stage):
    checkpoint_boundary.original(root, device, step, stage)
    if stage != 'after optimizer/checkpoint; plans and sample references released':
        return
    state = sys._getframe(1).f_locals
    try:
        save_checkpoint_and_handoff(root, device, step, state)
    except (OSError, RuntimeError, ValueError, AssertionError, KeyError):
        # 保存失敗で最新の学習状態を失わないよう、元のループを継続します。
        import __main__ as trainer
        import traceback
        trainer.record_memory = checkpoint_boundary.original
        destination = Path('/data/s2/minseok/rdt2-assets/evidence/rdt2_x8_parallel_20261118')
        (destination / 'checkpoint_hook_failure.txt').write_text(traceback.format_exc())
        print('MIGRATION_CHECKPOINT_FAILED_SINGLE_NPU_TRAINING_CONTINUES', flush=True)


def save_checkpoint_and_handoff(root, device, step, state):
    import __main__ as trainer
    import ttml
    import ttml.checkpointing as checkpointing

    destination = Path('/data/s2/minseok/rdt2-assets/evidence/rdt2_x8_parallel_20261118')
    assert state['step'] == step and state['expert'] is not None
    expert, optimizer = state['expert'], state['optimizer']
    assert int(optimizer.get_state_dict()['steps']) == step
    checkpoint = destination / f'migration_step{step:09d}.checkpoint'
    print('MIGRATION_CHECKPOINT_BEGIN', step, flush=True)
    checkpointing.save_checkpoint(str(checkpoint), model_params=expert.parameters, optimizer=optimizer,
        header={'updates': step, 'source_PID': os.getpid(), 'source_PCI': 5,
            'next_input_batch': step+1, 'purpose': 'continue existing training on x8-only data parallel workers'})
    with checkpoint.open('rb') as stream:
        record = pickle.load(stream)
        count = tensor_record_count(record['manifest'])
        assert record['header']['updates'] == step
        assert len(record['manifest']['model']['named_parameters']) == 292
        assert record['manifest']['optimizer']['steps'] == step
        assert count == 1042, count
        for _ in range(count):
            value = pickle.load(stream)
            assert hasattr(value, 'shape') and value.size > 0
        assert stream.read(1) == b''
        os.fsync(stream.fileno())
    sha = hashlib.file_digest(checkpoint.open('rb'), 'sha256').hexdigest()
    progress = dict(state['report'])
    progress.update(actual_optimizer_updates=step, stage='checkpoint verified; handing off to x8 data parallel training',
        last_update=state['row'], migration_checkpoint=str(checkpoint))
    temporary = root / 'native_progress.migration.tmp'
    temporary.write_text(json.dumps(progress, indent=2)+'\n')
    temporary.replace(root / 'native_progress.json')
    metadata = {'checkpoint': str(checkpoint), 'sha256': sha, 'bytes': checkpoint.stat().st_size,
        'updates': step, 'next_input_batch': step+1, 'model_tensors': 292, 'optimizer_tensors': 750,
        'streamed_tensor_records_verified': count, 'optimizer_steps_verified': step,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'source_PID': os.getpid(),
        'source_PCI': 5, 'initialization_reset': False}
    (destination / 'migration_checkpoint_ready.json').write_text(json.dumps(metadata, indent=2)+'\n')
    trainer.record_memory = checkpoint_boundary.original
    print('MIGRATION_CHECKPOINT_VERIFIED', json.dumps(metadata), flush=True)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    ttml.close_device_mesh()
    print('SINGLE_NPU_TRAINER_CLOSED_AFTER_VERIFIED_CHECKPOINT', step, flush=True)
    raise SystemExit(0)


def install():
    import __main__ as trainer
    assert str(trainer.__file__).endswith('experiments/run_official_recipe_rotary_matched_native.py')
    assert trainer.record_memory.__module__ == '__main__'
    checkpoint_boundary.original = trainer.record_memory
    trainer.record_memory = checkpoint_boundary
    path = Path('/data/s2/minseok/rdt2-assets/evidence/rdt2_x8_parallel_20261118/checkpoint_hook_installed.json')
    path.write_text(json.dumps({'installed': True, 'PID': os.getpid(),
        'trigger': 'end of next complete optimizer update', 'guarded_source_files_changed': False,
        'installed_utc': datetime.now(timezone.utc).isoformat()}, indent=2)+'\n')
