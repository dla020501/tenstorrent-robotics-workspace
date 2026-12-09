"""Paired TwoArmLift simulation for initial, NPU-trained, and public RDT2-FM."""
import hashlib
import json
import multiprocessing
import subprocess
import time
from pathlib import Path

from experiments.compare_official_recipe_checkpoints import native_weights
from tenstorrent.offline_devices import deny_npu_access


def run_variant(output, label, weights_path, seeds):
    import torch
    from PIL import Image
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from models.normalizer import LinearNormalizer
    from models.rdt_runner import RDTRunner

    torch.set_num_threads(12)
    torch.set_num_interop_threads(1)
    assets = output.parent.parent.parent
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    model = RDTRunner(config['action_dim'],config['pred_horizon'],
        {key:config[key] for key in ('rdt','act_adaptor','state_adaptor','noise_scheduler')},
        config['act_pos_emb_config'],state_dim=config['state_dim'],dtype=torch.bfloat16)
    model.load_state_dict(torch.load(weights_path,weights_only=True,mmap=True,map_location='cpu'),strict=True)
    model = model.to(torch.bfloat16).eval().requires_grad_(False)
    processor = AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',
        use_fast=True,local_files_only=True)
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(assets/'rdt2_vq',
        local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa')
    backbone = backbone.to(torch.bfloat16).eval().requires_grad_(False)
    normalizer = LinearNormalizer.load(str(assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt'))
    assert model.num_inference_timesteps == 5
    state = torch.zeros((1,1,20),dtype=torch.bfloat16)
    result = output/f'{label}.json'
    progress = {'model':label,'episodes':[],'complete':False}
    with (output/f'{label}_physics.log').open('w') as log, subprocess.Popen(
        ['/workspace/workspace/.venv/bin/python','-u','-m','experiments.rdt2_sim.paper_camera_worker'],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1,
    ) as physics:
        for seed in seeds:
            physics.stdin.write(json.dumps({'command':'reset','seed':seed,'label':f'{output.name}_{label}'})+'\n')
            physics.stdin.flush()
            received = physics.stdout.readline()
            assert received, f'Physics reset failed. See {log.name}'
            observation = json.loads(received)
            frame = Path(observation['image'])
            image_digest = hashlib.file_digest(frame.open('rb'),'sha256').hexdigest()
            query_times = []
            messages = [{'role':'user','content':[
                {'type':'image'},{'type':'text','text':observation['instruction']}]}]
            prompt = processor.apply_chat_template(messages,add_generation_prompt=False)+'<|im_start|>assistant\n<|quad_start|>'
            while not observation['done']:
                with Image.open(observation['image']) as image:
                    inputs = dict(processor(text=[prompt],images=[[image.convert('RGB')]],return_tensors='pt',padding=True))
                query = len(query_times)
                noise = torch.randn((1,24,20),generator=torch.Generator().manual_seed(20261118+seed*1000+query)).bfloat16()
                begin = time.monotonic()
                with torch.inference_mode():
                    kv = backbone(**inputs,use_cache=True).past_key_values
                    cache = [kv[index] for index in config['selected_layers']]
                    with sdpa_kernel(SDPBackend.MATH):
                        normalized = model.predict_action(lang_kv_cache=cache,lang_attn_mask=inputs['attention_mask'].bool(),
                            state_tokens=state,noisy_action=noise)
                    actions = normalizer['action'].unnormalize(normalized.float()).reshape(24,20)
                query_times.append(time.monotonic()-begin)
                assert torch.isfinite(actions).all(), (label,seed,query)
                physics.stdin.write(json.dumps({'command':'chunk','actions':actions.tolist()})+'\n')
                physics.stdin.flush()
                received = physics.stdout.readline()
                assert received, f'Physics step failed. See {log.name}'
                observation = json.loads(received)
                progress.update(current_seed=seed,current_steps=observation['steps'])
                temporary = result.with_suffix('.tmp')
                temporary.write_text(json.dumps(progress,indent=2)+'\n');temporary.replace(result)
            metrics = observation['metrics']
            progress['episodes'].append(dict(metrics,video=str(frame.parent/'rollout.mp4'),
                initial_image_sha256=image_digest,instruction=observation['instruction'],policy_seconds=sum(query_times)))
            print(label,seed,metrics['steps'],metrics['success'],metrics['stable_success'],metrics['max_lift_m'],flush=True)
            temporary = result.with_suffix('.tmp')
            temporary.write_text(json.dumps(progress,indent=2)+'\n');temporary.replace(result)
        physics.stdin.write('{"command":"close"}\n');physics.stdin.close()
        assert physics.wait() == 0, log.name
    progress['complete'] = True
    temporary = result.with_suffix('.tmp')
    temporary.write_text(json.dumps(progress,indent=2)+'\n');temporary.replace(result)


def main():
    deny_npu_access()
    import torch

    base = Path('/data/s2/minseok/rdt2-assets/evidence')
    training = base/'official_recipe_20261116'
    evaluation = base/'rdt2_x8_parallel_20261118'
    checkpoint = evaluation/'parallel_latest.checkpoint'
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    initial_path = training/'initial_weights.pt'
    initial = torch.load(initial_path,weights_only=True,mmap=True,map_location='cpu')
    step,weights,digest = native_weights(checkpoint,initial,config)
    output = evaluation/f'rollout_comparison_step{step:09d}'
    output.mkdir()
    trained_path = output/'evaluated_npu_weights.pt'
    torch.save(weights,trained_path)
    del initial,weights
    published = Path(Path('outputs/tenstorrent/checkpoint/weights_path.txt').read_text().strip())
    variants = {'initial_step0':initial_path,f'npu_trained_step{step}':trained_path,'published_fm':published}
    protocol = json.loads((base/'cpu_reactive_teacher_20261108'/'dataset_registration.json').read_text())
    seeds = protocol['final_rollout_seeds'][:3]
    assert seeds == [1201,1213,1217]
    report = {'complete':False,'npu_checkpoint_step':step,'native_model_tensor_sha256':digest,
        'weights':{label:{'path':str(path),'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest()}
            for label,path in variants.items()},'seeds':seeds,'task':'MuJoCo robosuite TwoArmLift',
        'inference':'CPU BF16 Qwen and FM for every model, Euler 5, frozen RDT2-VQ',
        'action_chunk':24,'horizon':600,'stable_success':'15 consecutive successful frames with both handles grasped',
        'seed_selection':'First three seeds of the prior registered final protocol',
        'noise':'Same seed per trial and policy query across all model variants'}
    (output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    context = multiprocessing.get_context('spawn')
    processes = [context.Process(target=run_variant,args=(output,label,path,seeds)) for label,path in variants.items()]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    assert all(process.exitcode == 0 for process in processes)
    episodes = {label:json.loads((output/f'{label}.json').read_text())['episodes'] for label in variants}
    for index,seed in enumerate(seeds):
        rows = [cases[index] for cases in episodes.values()]
        assert all(row['seed']==seed and Path(row['video']).stat().st_size and
            (row['steps']==600 or row['stable_success']) for row in rows)
        assert all(row['initial_state_qpos']==rows[0]['initial_state_qpos'] and
            row['initial_image_sha256']==rows[0]['initial_image_sha256'] and
            row['instruction']==rows[0]['instruction'] for row in rows)
    report.update(complete=True,paired_initial_conditions_verified=True,episodes=episodes)
    (output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print('COMPARISON_COMPLETE',output,flush=True)


if __name__=='__main__':
    main()
