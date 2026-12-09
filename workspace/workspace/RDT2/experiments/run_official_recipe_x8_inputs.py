"""Supply the x8 trainer with the pinned recipe's host inputs after step 100.

The old CPU comparison run did not checkpoint its randomized WebDataset
iterator. Step 101 starts a reproducible replacement input stream; the NPU
model and AdamW state continue independently from their saved checkpoint.
"""
import hashlib
import json
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access


def seed_augmentation(worker_id):
    import imgaug
    import torch
    from data.image_corrupt import seq

    seed = torch.initial_seed() % (2**31)
    imgaug.seed(seed)
    seq.seed_(seed)


def collate_with_pixel_spool(examples, collate, spool):
    import torch

    batch = collate(examples)
    raw = batch['vision_language_model_inputs']
    # One pixel tensor is hundreds of MB. Keep it out of the DataLoader's shared memory.
    with tempfile.NamedTemporaryFile(dir=spool, suffix='.pt', delete=False) as stream:
        torch.save(raw['pixel_values'], stream)
    raw['pixel_values'] = stream.name
    return batch


def recipe_batches(root,first_step,seed):
    upstream = root/'upstream_cpu'
    sys.path.insert(0,str(upstream))

    import torch
    import webdataset as wds
    import yaml
    from torch.distributions import LogisticNormal
    from transformers import AutoProcessor
    from models.normalizer import LinearNormalizer
    from rdt.dataset import collate_fn, get_instructions_and_blended_train_dataset

    torch.set_num_threads(4)
    assert Path(collate_fn.__code__.co_filename).is_relative_to(upstream)
    config = yaml.safe_load((root/'dataset_config.yaml').read_text())
    expert = json.loads((root/'expert_config.json').read_text())
    processor = AutoProcessor.from_pretrained('/data/s2/minseok/rdt2-assets/qwen_processor',
        padding_side='left',use_fast=True,local_files_only=True)
    random.seed(seed)
    instructions,dataset = get_instructions_and_blended_train_dataset(config)
    assert isinstance(dataset.pipeline[0],wds.ResampledShards)
    dataset.pipeline[0].deterministic = True
    dataset.pipeline[0].seed = seed
    # Keep upstream's resampling and buffer sizes. Seed both sources of shuffle.
    shuffles = [stage for stage in dataset.pipeline if getattr(stage,'f',None) is wds.filters._shuffle]
    assert shuffles
    for shuffle in shuffles:
        shuffle.kw['seed'] = seed
    normalizer = LinearNormalizer.load(config['kwargs']['normalizer_path'])
    sampler = LogisticNormal(0,1)
    spool = tempfile.TemporaryDirectory(dir=root/'inputs', prefix='pixels_')
    collate = partial(collate_fn,processor=processor,instructions=instructions,
        image_corruption=True,state_dim=expert['state_dim'])
    loader = torch.utils.data.DataLoader(dataset,batch_size=64,num_workers=8,persistent_workers=True,prefetch_factor=1,
        generator=torch.Generator().manual_seed(seed),worker_init_fn=seed_augmentation,
        collate_fn=partial(collate_with_pixel_spool,collate=collate,spool=spool.name))
    print(f'INPUT_STREAM_READY start={first_step} seed={seed}',flush=True)
    for step,batch in enumerate(loader,first_step):
        with torch.no_grad():
            target = normalizer['action'].normalize(batch['actions']).to(torch.bfloat16)
        assert target.shape == (64,24,20) and torch.isfinite(target).all()
        torch.manual_seed(seed+step)
        raw = dict(batch['vision_language_model_inputs'])
        pixels = Path(raw['pixel_values'])
        raw['pixel_values'] = torch.load(pixels,weights_only=True,mmap=True,map_location='cpu')
        pixels.unlink()
        assert int(raw['image_grid_thw'].prod(dim=-1).sum()) == raw['pixel_values'].shape[0]
        yield {'step':step,'raw':raw,'states':batch['states'].to(torch.bfloat16),
            'target':target,'CPU_rng_before_flow':torch.get_rng_state(),
            'noise':torch.randn(target.shape,dtype=target.dtype),'times':sampler.sample((64,))[:,0]}


def main():
    deny_npu_access()
    import torch

    root = Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    first_step = 101
    seed = 20261118
    for data in recipe_batches(root,first_step,seed):
        # Recreate the seeded iterator position on restart; preserve already queued files.
        step = data['step']
        if step > 1000000:
            return
        path = root/'inputs'/f'batch_{step:09d}.pt'
        while True:
            done = json.loads((root/'native_progress.json').read_text())['actual_optimizer_updates']
            if step <= done or path.exists() or step <= done+3:
                break
            time.sleep(2)
        if step <= done or path.exists():
            continue
        temporary = path.with_suffix('.tmp')
        torch.save(data,temporary)
        with temporary.open('rb') as stream:
            digest = hashlib.file_digest(stream,'sha256').hexdigest()
        temporary.replace(path)
        row = {'step':step,'batch':64,'image_augmentation':True,'input_sha256':digest,
            'queue_file':str(path),'source':'x8_input_producer','stream_start_step':first_step,
            'stream_seed':seed,'stream_offset':step-first_step,
            'published_utc':datetime.now(timezone.utc).isoformat()}
        with (root/'input_batches.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        print('INPUT_BATCH '+json.dumps(row),flush=True)
        if step == 1000000:
            return


if __name__ == '__main__':
    main()
