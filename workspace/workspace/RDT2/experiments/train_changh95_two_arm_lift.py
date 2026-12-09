"""Run from RDT2 with .venv-train/bin/python -m experiments.train_changh95_two_arm_lift."""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def allreduce_gradients(parameters, device, world):
    import ttnn

    gradients = [ttnn.to_torch(p.get_grad()).float().reshape(-1) for _, p in parameters.items()]
    flat = torch.cat(gradients)
    assert torch.isfinite(flat).all()
    dist.all_reduce(flat)
    flat.div_(world)
    offset = 0
    for _, p in parameters.items():
        shape = tuple(p.get_grad().shape)
        size = torch.Size(shape).numel()
        grad = flat[offset:offset + size].reshape(shape).bfloat16().float()
        p.set_grad(ttnn.from_torch(grad, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device))
        offset += size
    assert offset == flat.numel()


def train(rank, run):
    assets = run.parents[2]
    repo = run.parent/'port'
    chips = (5, 13, 21, 29)
    chip = chips[rank]
    pci = sorted((p.resolve().parent.parent.name, int(p.name.split('!')[-1]))
                 for p in Path('/sys/class/tenstorrent').glob('tenstorrent!*'))
    os.environ['TT_VISIBLE_DEVICES'] = str(next(i for i, (_, n) in enumerate(pci) if n == chip))
    sdk = '/workspace/state/rdt2/metal-runtime-36dc937'
    os.environ['TT_METAL_RUNTIME_ROOT'] = sdk
    os.environ['GLOO_SOCKET_IFNAME'] = 'lo'
    sys.path[:0] = [str(repo/'code'), sdk+'/tt-train/sources/ttml']
    import ttnn
    import ttml
    import ttml.checkpointing as checkpointing
    from tenstorrent.changh95_training import PortFMTrainer
    from tenstorrent.checkpoint_layout import from_ttml_layout
    from tenstorrent.clip_grad import Fp32ClipGradNorm

    torch.set_num_threads(2)
    recipe = assets/'evidence/official_recipe_20261116'
    dataset = assets/'evidence/cpu_reactive_teacher_20261108/sim_dataset'
    train_keys = json.loads((run/'protocol.json').read_text())['train_keys']
    instruction = json.loads((dataset/'instructions.json').read_text())['sim_two_arm_lift']
    dirs = dict(vlm=str(assets/'rdt2_vq'), normalizer=str(assets/'rvq'), processor=str(assets/'qwen_processor'))
    public = Path(Path('outputs/tenstorrent/checkpoint/weights_path.txt').read_text().strip())
    weights = torch.load(public, weights_only=True, mmap=True, map_location='cpu')
    config = json.loads((recipe/'expert_config.json').read_text())
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        norm = torch.load(assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',
                          weights_only=True,map_location='cpu')['action']
    dist.init_process_group('gloo', init_method='file://'+str(run/'gloo'), rank=rank, world_size=len(chips))
    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.open_device([1,1], [0])
    device = ctx.get_device()
    handles = {int(Path(os.readlink(f)).name) for f in Path('/proc/self/fd').iterdir()
               if f.exists() and os.readlink(f).startswith('/dev/tenstorrent/')}
    assert handles == {chip}, handles
    trainer = PortFMTrainer(device, dirs, config, weights)
    expert = trainer.expert
    params = ttml.NamedParameters()
    for name in sorted(json.loads((recipe/'active_parameter_names.json').read_text())):
        params[name] = expert.parameters[name]
    assert len(params) == 250
    opt = ttml.optimizers.AdamWFullPrecision(params, ttml.optimizers.AdamWFullPrecisionConfig.make(
        lr=3e-5,beta1=.9,beta2=.999,epsilon=1e-8,weight_decay=.01))
    clip = Fp32ClipGradNorm(params, 1.)
    generator = torch.Generator().manual_seed(20261124 + rank)
    for step, keys in enumerate(train_keys, 1):
        key = keys[rank]
        with Image.open(dataset/key/'image.jpg') as f:
            image = np.asarray(f.convert('RGB'))
        assert image.shape == (384,768,3)
        target = torch.from_numpy(np.load(dataset/key/'action.npy')) * norm['scale'] + norm['offset']
        noise = torch.randn((1,24,20),generator=generator)
        t = torch.randn((1,),generator=generator).sigmoid()
        ctx.reset_graph()
        expert.autocast_plans.clear()
        expert.trace.clear()
        opt.zero_grad()
        loss = trainer.loss([image[:,:384],image[:,384:]], instruction, np.zeros(20,np.float32),
                            target.detach(), noise, t)
        scalar = float(ttnn.to_torch(loss.get_value(ttml.autograd.PreferredPrecision.NATIVE)).item())
        loss.backward(False)
        assert all(v.is_grad_initialized() for _, v in params.items())
        allreduce_gradients(params, device, len(chips))
        gradient_norm = float(ttnn.to_torch(clip()).item())
        assert np.isfinite(gradient_norm) and gradient_norm > 0
        opt.set_lr(3e-5*min(step/4,1))
        opt.step()
        ttnn.synchronize_device(device)
        assert int(opt.get_state_dict()['steps']) == step
        batch_loss = torch.tensor(scalar)
        dist.all_reduce(batch_loss)
        assert batch_loss.isfinite()
        if rank == 0:
            row = dict(step=step,loss=float(batch_loss)/len(chips),grad_norm=gradient_norm,lr=opt.get_lr())
            with (run/'updates.jsonl').open('a') as stream:
                stream.write(json.dumps(row)+'\n')
            print(row, flush=True)

    # 모든 replica의 실제 BF16 가중치가 일치하는지 검사하고 서빙 포맷으로 저장한다.
    updated = {}
    sha = hashlib.sha256()
    changed = 0
    for name in sorted(weights):
        value = ttnn.to_torch(expert.parameters[name].get_value(ttml.autograd.PreferredPrecision.NATIVE))
        value = from_ttml_layout(name,value,weights[name].shape,expert.kv_heads,expert.head_dim).bfloat16()
        sha.update(value.view(torch.uint8).numpy().tobytes())
        changed += int(not torch.equal(value,weights[name].bfloat16()))
        if rank == 0:
            updated[name] = value
    digests = [None]*len(chips)
    dist.all_gather_object(digests,sha.hexdigest())
    assert len(set(digests)) == 1 and changed > 0
    if rank == 0:
        output = run/'expert'
        output.mkdir()
        (output/'config.json').write_bytes(public.with_name('config.json').read_bytes())
        torch.save(updated,output/'pytorch_model.bin.tmp')
        (output/'pytorch_model.bin.tmp').replace(output/'pytorch_model.bin')
        checkpointing.save_checkpoint(str(run/'optimizer.checkpoint'),model_params=expert.parameters,
                                      optimizer=opt,header={'updates':step,'protocol':'protocol.json'})
        (run/'training.json').write_text(json.dumps(dict(updates=step,physical_devices=chips,
            trainable_tensors=len(params),changed_tensors=changed,replica_sha256=digests),indent=2))
    dist.barrier()
    trainer.port.release()
    ctx.reset_graph()
    ttml.close_device_mesh()
    dist.destroy_process_group()


def main():
    root = Path('/data/s2/minseok/rdt2-assets/evidence/changh95_p150_20261124')
    dataset = root.parent/'cpu_reactive_teacher_20261108/sim_dataset'
    samples = json.loads((dataset/'collection.json').read_text())['accepted_samples']
    keys = [row['key'] for row in samples if row['split']=='train']
    shuffled = np.random.default_rng(20261124).permutation(keys)[:128].reshape(32,4).tolist()
    run = Path(tempfile.mkdtemp(prefix='lift_training_',dir=root))
    (run/'protocol.json').write_text(json.dumps(dict(initial='published RDT2-FM f803808e',train_keys=shuffled,
        updates=32,batch=4,lr=3e-5,warmup=4,clip=1,seed=20261124,rollout_seeds=[1201,1213,1217]),indent=2))
    print(run,flush=True)
    mp.spawn(train,args=(run,),nprocs=4,join=True)
    from experiments.evaluate_changh95_lift_training import evaluate
    evaluate(run)


if __name__ == '__main__':
    main()
