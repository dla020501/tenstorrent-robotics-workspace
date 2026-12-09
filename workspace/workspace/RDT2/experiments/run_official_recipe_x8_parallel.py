"""Resume the saved official RDT2 run with one process per selected device.

Qwen, FM backward, clipping and AdamW execute on each NPU. FP32 gradient
exchange uses host Gloo. The existing CPU producer supplies the same global batch64.
"""
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from experiments.stop_official_recipe_training import process_record


def write_json(path, data):
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n')
    temporary.replace(path)


def launch(run_file):
    run = json.loads(run_file.read_text())
    destination = run_file.parent
    stop = destination/'STOP_REQUESTED'
    assert not stop.exists(), 'Training has been stopped by user request.'
    recipe = destination.parent/'official_recipe_20261116'
    registration = recipe/'runtime_processes.json'
    previous = json.loads(registration.read_text())
    assert all(record != process_record(record['pid']) for record in
        [previous['NPU'],*previous.get('NPU_workers',{}).values()]), 'Previous trainer is still alive.'
    devices = run['physical_devices']
    assert len(devices) in (4,8,16,32) and len(set(devices)) == len(devices)
    run_dir = destination/f'workers_{os.getpid()}'
    run_dir.mkdir()
    run['rendezvous'] = str(run_dir/'gloo_store')
    run['records'] = str(run_dir)
    write_json(run_dir/'run.json',run)
    records = {'CPU':previous['CPU'],'NPU':process_record(os.getpid()),'NPU_workers':{}}
    write_json(registration,records)
    processes = []
    for rank in range(len(devices)):
        if stop.exists():
            break
        with (run_dir/f'rank{rank}.log').open('w') as stream:
            process = subprocess.Popen([sys.executable,'-u','-m',
                'experiments.run_official_recipe_x8_parallel',str(rank),str(run_dir/'run.json')],
                stdout=stream,stderr=subprocess.STDOUT)
        processes.append(process)
        records['NPU_workers'][str(rank)] = process_record(process.pid)
        write_json(registration,records)
    write_json(destination/'parallel_launcher.json',{
        'pid': os.getpid(), 'rank_pids': [p.pid for p in processes],
        'physical_devices':devices,'global_batch':64,'records':str(run_dir),
        'target_step':run['target_step'],'started_utc':datetime.now(timezone.utc).isoformat()})
    while not stop.exists() and all(p.poll() is None for p in processes):
        time.sleep(1)
    codes = [p.poll() for p in processes]
    if stop.exists() or any(code not in (None,0) for code in codes):
        for process in processes:
            if process.poll() is None:
                process.terminate()
    codes = [p.wait() for p in processes]
    write_json(run_dir/'exit.json',{'returncodes':codes})
    if not stop.exists():
        assert all(code == 0 for code in codes), codes
        subprocess.run([run['evaluation_python'],'-u','-m','experiments.compare_official_recipe_checkpoints'],
            check=True,env={**os.environ,'PYTHONPATH':str(destination/'eval_deps')})


if __name__ == '__main__' and len(sys.argv) == 2:
    launch(Path(sys.argv[1]))
    raise SystemExit(0)

# UMD numbers follow sorted PCI BDFs; the driver device numbers do not.
rank = int(sys.argv[1])
run = json.loads(Path(sys.argv[2]).read_text())
physical = run['physical_devices'][rank]
world_size = len(run['physical_devices'])
local_samples = 64//world_size
pci_devices = sorted((p.resolve().parent.parent.name,int(p.name.split('!')[-1]))
    for p in Path('/sys/class/tenstorrent').glob('tenstorrent!*'))
visible_id = next(i for i,(_,device_id) in enumerate(pci_devices) if device_id == physical)
os.environ['TT_VISIBLE_DEVICES'] = str(visible_id)
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/state/rdt2/metal-runtime-36dc937'
sys.path.insert(0,'/workspace/state/rdt2/metal-runtime-36dc937/tt-train/sources/ttml')
os.environ['GLOO_SOCKET_IFNAME'] = 'lo'
os.environ.pop('TT_METAL_WATCHER',None)

import torch
import torch.distributed as dist
import ttnn
import ttml
import ttml.checkpointing as checkpointing
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig
from ttml.common.utils import no_grad
from tenstorrent.official_recipe_fm import OfficialRecipeFMExpert
from tenstorrent.official_recipe_conditioner import OfficialRecipeQwenConditioner
from tenstorrent.gradient_accum import Fp32GradientAccumulator
from tenstorrent.clip_grad import Fp32ClipGradNorm


class Batch64Loss(ttml.autograd.Function):
    @staticmethod
    def forward(ctx, loss):
        return ttnn.multiply(loss.get_value(ttml.autograd.PreferredPrecision.NATIVE),1/64)

    @staticmethod
    def backward(ctx, gradient):
        return ttnn.multiply(gradient,1/64)


def main():
    torch.set_num_threads(2 if world_size >= 16 else 4)
    root = Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    destination = Path('/data/s2/minseok/rdt2-assets/evidence/rdt2_x8_parallel_20261118')
    migration = json.loads((destination/'migration_checkpoint_ready.json').read_text())
    latest = destination/'parallel_latest.checkpoint'
    if latest.exists():
        saved = checkpointing.read_header(str(latest))
        assert saved['updates'] >= migration['updates']
        migration.update(checkpoint=str(latest),updates=saved['updates'],next_input_batch=saved['next_input_batch'])
    pci = (Path('/sys/class/tenstorrent')/f'tenstorrent!{physical}').resolve().parent.parent
    width = int((pci/'current_link_width').read_text())
    assert width >= 1
    records = Path(run['records'])
    assert not (destination/'STOP_REQUESTED').exists()
    report = {'rank':rank,'physical_device':physical,'UMD_visible_device':os.environ['TT_VISIBLE_DEVICES'],
        'pid':os.getpid(),'world_size':world_size,'local_samples':local_samples,'effective_batch':64,
        'resumed_from_update':migration['updates'],'actual_optimizer_updates':migration['updates'],
        'gradient_exchange':'CPU/Gloo FP32 SUM, then NPU BF16 boundary rounding',
        'stage':f'opening NPU {physical} at x{width}','started_utc':datetime.now(timezone.utc).isoformat()}
    write_json(destination/f'rank{rank}_progress.json',report)
    context = ttml.autograd.AutoContext.get_instance()
    context.open_device([1,1],[0])
    handles = sorted({int(Path(os.readlink(p)).name) for p in Path('/proc/self/fd').iterdir()
        if p.exists() and os.readlink(p).startswith('/dev/tenstorrent/')})
    assert handles == [physical], handles
    device = context.get_device()
    dist.init_process_group('gloo',init_method='file://'+run['rendezvous'],
        rank=rank,world_size=world_size,timeout=timedelta(minutes=45))

    # 실제 NPU에서 읽은 값을 Gloo로 합산하고 다시 NPU에 올려 통신 경로 확인.
    native = ttnn.from_torch(torch.full((1,1,32,32),float(rank+1)),
        dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
    probe = ttnn.to_torch(native).float().contiguous()
    dist.all_reduce(probe,op=dist.ReduceOp.SUM)
    received = ttnn.from_torch(probe,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
    expected_sum = world_size*(world_size+1)//2
    assert torch.equal(ttnn.to_torch(received).float(),torch.full_like(probe,expected_sum))
    write_json(destination/f'rank{rank}_collective_probe.json',{
        'passed':True,'physical_device_handles':handles,'current_link_width':width,'pid':os.getpid(),
        'sum':expected_sum,'native_upload_download_verified':True,'exchange':'host Gloo'})
    del native,probe,received

    initialization_slot = (records/f'load_slot_{rank%8}.lock').open('w')
    fcntl.flock(initialization_slot,fcntl.LOCK_EX)
    config = json.loads((root/'expert_config.json').read_text())
    names = json.loads((root/'active_parameter_names.json').read_text())
    weights = torch.load(root/'initial_weights.pt',weights_only=True,mmap=True,map_location='cpu')
    expert = OfficialRecipeFMExpert(config,weights)
    parameters = ttml.NamedParameters()
    for name in names:
        parameters[name] = expert.parameters[name]
    assert len(parameters) == 250
    optimizer = ttml.optimizers.AdamWFullPrecision(parameters,
        ttml.optimizers.AdamWFullPrecisionConfig.make(lr=1e-4,beta1=.9,beta2=.999,epsilon=1e-8,weight_decay=.01))
    report['stage'] = 'restoring existing model and AdamW state'
    write_json(destination/f'rank{rank}_progress.json',report)
    header = checkpointing.load_checkpoint(migration['checkpoint'],model_params=expert.parameters,optimizer=optimizer)
    assert header['updates'] == migration['updates'] == int(optimizer.get_state_dict()['steps'])
    del weights
    accumulator = Fp32GradientAccumulator(parameters)
    clip = Fp32ClipGradNorm(parameters,1.)
    shapes = {tuple(p.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape) for p in parameters.values()}
    zeros = {shape:ttnn.zeros(shape,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device) for shape in shapes}
    source = Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    qconfig = Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    index = json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    qweights = {}
    for filename in sorted(set(index.values())):
        with safe_open(source/filename,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                qweights[name] = stream.get_tensor(name)
    assert len(qweights) == 729
    conditioner = OfficialRecipeQwenConditioner(qconfig,qweights)
    del qweights
    ttnn.synchronize_device(device)
    initialization_slot.close()
    for parameter in conditioner.parameters.values():
        parameter.set_requires_grad(False)
    restored_hash = hashlib.sha256()
    for parameter in parameters.values():
        restored_hash.update(ttnn.to_torch(parameter.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float().numpy().tobytes())
    digests = [None]*world_size
    dist.all_gather_object(digests,restored_hash.hexdigest())
    assert len(set(digests)) == 1, digests
    report.update(stage='checkpoint restored; identical trainable model on all ranks',
        model_sha256=digests[rank], optimizer_steps=int(optimizer.get_state_dict()['steps']))
    write_json(destination/f'rank{rank}_progress.json',report)
    if rank == 0:
        original = json.loads((root/'native_progress.json').read_text())
        original.update(pid=os.getpid(),world_size=world_size,physical_devices=run['physical_devices'],
            physical_microbatch=1,local_samples_per_rank=local_samples,initialization_reset=False,
            target_updates=run['target_step'],actual_optimizer_updates=migration['updates'],
            resumed_from_update=migration['updates'],gradient_exchange=report['gradient_exchange'],
            stage=f'{world_size} NPU workers restored; waiting for next CPU input batch')
        write_json(root/'native_registration_x8.json',original)
        write_json(root/'native_progress.json',original)
    dist.barrier()
    flat = None
    for step in range(migration['next_input_batch'],run['target_step']+1):
        path = root/'inputs'/f'batch_{step:09d}.pt'
        while not path.exists():
            time.sleep(2)
        batch = torch.load(path,weights_only=True,mmap=True,map_location='cpu')
        assert batch['step'] == step and batch['target'].shape == (64,24,20)
        raw = batch['raw']
        first_sample = rank*local_samples
        final_sample = first_sample+local_samples
        offset = int(raw['image_grid_thw'][:first_sample].prod(dim=-1).sum())
        losses = []
        feature_seconds = []
        begin = time.monotonic()
        accumulator.reset()
        for sample in range(first_sample,final_sample):
            context.reset_graph()
            for parameter in parameters.values():
                parameter.set_grad(zeros[tuple(parameter.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape)])
            valid = raw['attention_mask'][sample].bool()
            ids = raw['input_ids'][sample:sample+1,valid].clone()
            grid = raw['image_grid_thw'][sample:sample+1]
            patches = int(grid.prod())
            single = {'input_ids':ids,'attention_mask':torch.ones_like(ids),'image_grid_thw':grid,
                'pixel_values':raw['pixel_values'][offset:offset+patches],
                'mm_token_type_ids':(ids==qconfig.image_token_id).long()}
            offset += patches
            start = time.monotonic()
            with no_grad():
                _,cache,_,length = conditioner.forward(single,return_cache=True)
            selected = [cache[i] for i in config['selected_layers']]
            feature_seconds.append(time.monotonic()-start)
            padded = selected[0][0].get_value(ttml.autograd.PreferredPrecision.NATIVE).shape[-2]
            mask = torch.zeros(1,1,32,padded)
            mask[...,:length] = 1
            cross_mask = ttml.autograd.Tensor.from_numpy(mask.numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
            state,target,noise = [ttml.autograd.Tensor.from_numpy(batch[key][sample].detach().float().reshape(shape).numpy(),
                ttnn.TILE_LAYOUT,ttnn.bfloat16) for key,shape in
                [('states',(1,1,1,20)),('target',(1,1,24,20)),('noise',(1,1,24,20))]]
            for value in [state,target,noise,cross_mask]:
                value.set_requires_grad(False)
            timestep = ttnn.from_torch(batch['times'][sample].reshape(1,1,1,1),
                dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
            loss = expert.loss(state,target,noise,timestep,selected,cross_mask)
            losses.append(float(loss.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE).reshape(-1)[0]))
            assert torch.isfinite(torch.tensor(losses[-1]))
            Batch64Loss.apply(loss).backward(False)
            assert all(p.is_grad_initialized() and p.get_grad().dtype==ttnn.float32 for p in parameters.values())
            accumulator.add()
            report.update(stage=f'update {step}, local sample {sample-first_sample+1}/{local_samples}',current_step=step,
                last_sample=sample,last_sample_loss=losses[-1],elapsed_seconds=time.monotonic()-begin)
            write_json(destination/f'rank{rank}_progress.json',report)
            if rank == 0:
                original['stage'] = f'{world_size} NPU update {step}: rank0 sample {sample+1}/{local_samples}'
                write_json(root/'native_progress.json',original)
            print(json.dumps(report),flush=True)
            context.reset_graph()
            expert.trace.clear();conditioner.vision.trace.clear();conditioner.language.trace.clear()
            del cache,selected,loss,state,target,noise,cross_mask,timestep,_
        expected_offset = int(raw['image_grid_thw'][:final_sample].prod(dim=-1).sum())
        assert offset == expected_offset and accumulator.count == local_samples
        accumulator.dispatch(list(accumulator.sums.values()),2,1.)
        # 각 샘플 loss는 이미 1/64 배율이므로 rank 합산 후 다시 4로 나누지 않음.
        exchange_start = time.monotonic()
        if flat is None:
            flat = torch.empty(sum(torch.Size(t.shape).numel() for t in accumulator.sums.values()),dtype=torch.float32)
        position = 0
        for value in accumulator.sums.values():
            host = ttnn.to_torch(value).float().reshape(-1)
            flat[position:position+host.numel()].copy_(host)
            position += host.numel()
        assert position == flat.numel() and torch.isfinite(flat).all()
        dist.all_reduce(flat,op=dist.ReduceOp.SUM)
        assert torch.isfinite(flat).all()
        position = 0
        for name,parameter in parameters.items():
            shape = tuple(accumulator.sums[name].shape)
            size = torch.Size(shape).numel()
            native = ttnn.from_torch(flat[position:position+size].reshape(shape),dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,device=device)
            parameter.set_grad(ttnn.typecast(ttnn.typecast(native,ttnn.bfloat16),ttnn.float32))
            position += size
        accumulator.finished = True
        exchange_seconds = time.monotonic()-exchange_start
        norm = float(ttnn.to_torch(clip()).reshape(-1)[0])
        assert torch.isfinite(torch.tensor(norm))
        optimizer.step()
        ttnn.synchronize_device(device)
        assert int(optimizer.get_state_dict()['steps']) == step
        statistics = torch.tensor([sum(losses),sum(feature_seconds),time.monotonic()-begin,norm],dtype=torch.float64)
        gathered = [torch.empty_like(statistics) for _ in range(world_size)]
        dist.all_gather(gathered,statistics)
        assert all(float(item[3]) == norm for item in gathered), gathered
        # 첫 병렬 업데이트의 실제 가중치를 모두 대조하여 replica 일치 검증.
        if step == migration['next_input_batch']:
            digest = hashlib.sha256()
            for parameter in parameters.values():
                digest.update(ttnn.to_torch(parameter.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float().numpy().tobytes())
            dist.all_gather_object(digests,digest.hexdigest())
            assert len(set(digests)) == 1,digests
            write_json(destination/f'rank{rank}_first_update_verified.json',{
                'step':step,'identical_model_sha256':digests[rank],'gradient_norm':norm,'optimizer_steps':step})
        context.reset_graph();expert.autocast_plans.clear();expert.trace.clear()
        for parameter in parameters.values():
            parameter.set_grad(zeros[tuple(parameter.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape)])
        gc.collect();ttnn.synchronize_device(device)
        if rank == 0:
            mean_loss = sum(float(item[0]) for item in gathered)/64
            row = {'step':step,'flow_loss_FP32':mean_loss,'flow_loss_rounded_BF16':float(torch.tensor(mean_loss).bfloat16()),
                'gradient_norm':norm,'learning_rate':optimizer.get_lr(),'seconds':max(float(item[2]) for item in gathered),
                'Qwen_seconds':sum(float(item[1]) for item in gathered),'world_size':world_size,
                'physical_devices':run['physical_devices'],'gradient_exchange_seconds_rank0':exchange_seconds}
            checkpoint = destination/'parallel_latest.checkpoint'
            checkpointing.save_checkpoint(str(checkpoint),model_params=expert.parameters,optimizer=optimizer,
                header={'updates':step,'next_input_batch':step+1,'resumed_from_update':migration['updates'],
                    'world_size':world_size,'physical_devices':run['physical_devices']})
            if step == run['target_step']:
                os.link(checkpoint,destination/f'paper_step{step:09d}.checkpoint')
            row['checkpoint_seconds'] = time.monotonic()-begin-row['seconds']
            with (root/'native_updates.jsonl').open('a') as stream:
                stream.write(json.dumps(row)+'\n')
            with (destination/'parallel_updates.jsonl').open('a') as stream:
                stream.write(json.dumps(row)+'\n')
            original.update(actual_optimizer_updates=step,stage=f'{world_size} NPU update {step} complete',
                last_update=row,latest_checkpoint=str(checkpoint),completed=step==run['target_step'])
            write_json(root/'native_progress.json',original)
            print('PARALLEL_UPDATE_COMPLETE '+json.dumps(row),flush=True)
        dist.barrier()
        report.update(actual_optimizer_updates=step,stage=f'update {step} complete')
        write_json(destination/f'rank{rank}_progress.json',report)
        if rank == 0 and step>2:
            path.unlink()
        del batch,raw
    context.reset_graph()
    ttml.close_device_mesh()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
