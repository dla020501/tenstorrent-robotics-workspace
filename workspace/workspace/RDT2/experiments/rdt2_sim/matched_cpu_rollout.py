"""CPU rollout for the matched NPU-weight and CPU-Math control experiments."""
import hashlib
import json
import subprocess
import time
from pathlib import Path
import torch
from PIL import Image
from torch.nn.attention import SDPBackend,sdpa_kernel
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration


def run_rollouts(model,normalizer,seeds,target,report):
    root=target.parent;assets=root.parent.parent
    fp32_fm=report.get('fm_precision')=='fp32'
    config=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    processor=AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',use_fast=True,local_files_only=True)
    qwen=Qwen2_5_VLForConditionalGeneration.from_pretrained(assets/'rdt2_vq',local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    noise=torch.load(root/'evaluation_inputs.pt',weights_only=True)['rollout_noise']
    historical=json.loads((root.parent/'cpu_reactive_teacher_20261108/cpu_trained_rollouts.json').read_text())
    backends=[SDPBackend.MATH] if report['fm_attention_backend']=='math' else [SDPBackend.FLASH_ATTENTION,SDPBackend.MATH]
    with target.with_name(target.stem+'_physics.log').open('w') as log:
        physics=subprocess.Popen(['/workspace/workspace/.venv/bin/python','-m','experiments.rdt2_sim.paper_camera_worker'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
        for seed in seeds:
            physics.stdin.write(json.dumps({'command':'reset','seed':seed,'label':f'{target.stem}_seed{seed}_20261116'})+'\n');physics.stdin.flush()
            obs=json.loads(physics.stdout.readline());query=0
            initial_hash=hashlib.file_digest(Path(obs['image']).open('rb'),'sha256').hexdigest()
            previous=next(row for row in historical['episodes'] if row['seed']==seed)
            assert obs['metrics']['initial_state_qpos']==previous['initial_state_qpos']
            assert initial_hash==hashlib.file_digest((Path(previous['video']).parent/'observation_000.jpg').open('rb'),'sha256').hexdigest()
            while not obs['done']:
                image=Image.open(obs['image']).convert('RGB')
                messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':obs['instruction']}]}]
                text=processor.apply_chat_template(messages,add_generation_prompt=False)+'<|im_start|>assistant\n<|quad_start|>'
                raw=dict(processor(text=[text],images=[[image]],return_tensors='pt',padding=True));begin=time.monotonic()
                with torch.inference_mode():
                    kv=qwen(**raw,use_cache=True).past_key_values
                    cache=[tuple(value.float() if fp32_fm else value for value in kv[layer]) for layer in config['selected_layers']]
                    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=not fp32_fm),sdpa_kernel(backends):
                        normalized=model.predict_action(lang_kv_cache=cache,lang_attn_mask=raw['attention_mask'].bool(),
                            state_tokens=torch.zeros((1,1,20)),noisy_action=noise[str(seed)][query])
                    actions=normalizer['action'].unnormalize(normalized.float()).reshape(24,20)
                assert torch.isfinite(actions).all()
                report['queries'].append({'seed':seed,'query':query,'seconds':time.monotonic()-begin})
                physics.stdin.write(json.dumps({'command':'chunk','actions':actions.tolist()})+'\n');physics.stdin.flush()
                obs=json.loads(physics.stdout.readline());query+=1
                report['stage']=f'{target.stem} seed{seed} frame{obs["steps"]}/600'
                target.write_text(json.dumps(report,indent=2)+'\n')
            report['episodes'].append(dict(obs['metrics'],initial_image_sha256=initial_hash,
                same_initial_qpos_and_JPEG_as_historical_CPU=True,
                video=str(Path(obs['image']).parent/'rollout.mp4'),queries=query))
            target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['episodes'][-1]),flush=True)
        physics.stdin.write(json.dumps({'command':'close'})+'\n');physics.stdin.flush();physics.stdin.close();assert physics.wait()==0
