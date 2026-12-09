"""Independent original PyTorch policy closed-loop baseline, never a native fallback."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import subprocess
import time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
from torch.nn.attention import SDPBackend,sdpa_kernel
from models.rdt_runner import RDTRunner
from models.normalizer.normalizer import LinearNormalizer


class OriginalCPUPolicy:
    def __init__(self,phase='pretrained'):
        assets=Path('/data/s2/minseok/rdt2-assets');source=assets/'rdt2_vq'
        self.processor=AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',use_fast=True,local_files_only=True)
        self.qwen=Qwen2_5_VLForConditionalGeneration.from_pretrained(source,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
        checkpoint=Path('outputs/tenstorrent/checkpoint');self.config=json.loads((checkpoint/'source.json').read_text())['config']
        if phase=='pretrained':weights_path=Path((checkpoint/'weights_path.txt').read_text().strip())
        else:
            root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108')
            training_path={'real_finetuned':'training.json','sim_finetuned':'sim_training.json',
                'sim_finetuned_low_lr':'sim_low_lr_extension/sim_training.json','sim_finetuned_short_yaw':'short_yaw_run/sim_training.json'}[phase]
            training=json.loads((root/training_path).read_text())
            assert training.get('passed',training.get('completed',False))
            weights_path=Path(training['trained_weights']['path'])
            assert hashlib.file_digest(weights_path.open('rb'),'sha256').hexdigest()==training['trained_weights']['sha256']
        weights=torch.load(weights_path,weights_only=True,mmap=True,map_location='cpu');config=self.config
        self.expert=RDTRunner(config['action_dim'],config['pred_horizon'],{k:config[k] for k in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},config['act_pos_emb_config'],state_dim=config['state_dim'],dtype=torch.float32)
        self.expert.load_state_dict({n:v.float() for n,v in weights.items()},strict=True,assign=True);self.expert.eval().requires_grad_(False)
        with torch.serialization.safe_globals([torch.nn.ParameterDict]):p=torch.load(assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',weights_only=True,map_location='cpu')
        self.normalizer=LinearNormalizer();self.normalizer.params_dict=p;self.normalizer.requires_grad_(False)

    def predict(self,image,instruction,noise):
        messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':instruction}]}]
        text=self.processor.apply_chat_template(messages,add_generation_prompt=False)+'<|im_start|>assistant\n<|quad_start|>'
        raw=dict(self.processor(text=[text],images=[[image]],return_tensors='pt',padding=True))
        with torch.inference_mode():result=self.qwen(**raw,use_cache=True,logits_to_keep=1)
        cache=[tuple(v.float() for v in (layer.keys,layer.values)) for layer in result.past_key_values.layers]
        with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
            normalized=self.expert.predict_action(lang_kv_cache=[cache[i] for i in self.config['selected_layers']],lang_attn_mask=raw['attention_mask'].bool(),state_tokens=torch.zeros(1,1,20),noisy_action=noise)
            actions=self.normalizer['action'].unnormalize(normalized)
        assert torch.isfinite(actions).all();return actions.reshape(24,20)


def main(phase='pretrained'):
    assert phase in ['pretrained','real_finetuned','sim_finetuned','sim_finetuned_low_lr','sim_finetuned_short_yaw']
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108');label='cpu_'+phase;result=root/(label+'.json')
    paths=[Path(__file__),*Path('models/rdt').glob('*.py'),Path('models/rdt_runner.py'),Path('experiments/rdt2_sim/bridge.py'),Path('experiments/rdt2_sim/worker.py')]
    report={'completed':False,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},
        'episodes':[],'policy_queries':[],'phase':phase,'stage':'loading original CPU policy','seeds':[11,29,47],
        'model_sources':'original PyTorch architecture with the recorded local compatibility changes; no learned native inputs or outputs used'}
    result.write_text(json.dumps(report,indent=2)+'\n');policy=OriginalCPUPolicy(phase)
    with (root/(label+'_physics.log')).open('w') as log:
        process=subprocess.Popen(['/workspace/workspace/.venv/bin/python','-m','experiments.rdt2_sim.worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
        for seed in report['seeds']:
            process.stdin.write(json.dumps({'command':'reset','seed':seed,'label':label})+'\n');process.stdin.flush()
            obs=json.loads(process.stdout.readline());query=0
            while not obs['done']:
                report['stage']=f'CPU seed{seed} frame{obs["steps"]}/600';result.write_text(json.dumps(report,indent=2)+'\n')
                image=Image.open(obs['image']).convert('RGB');generator=torch.Generator().manual_seed(20261108+seed*1000+query)
                noise=torch.randn((1,24,20),generator=generator);begin=time.monotonic()
                actions=policy.predict(image,obs['instruction'],noise);seconds=time.monotonic()-begin
                report['policy_queries'].append({'seed':seed,'query':query,'seconds':seconds})
                if query==0 and seed==11:
                    reference=json.loads((root/(phase+'_cpu_reference.json')).read_text())
                    assert hashlib.file_digest(open(obs['image'],'rb'),'sha256').hexdigest()==reference['image_sha256']
                    expected=torch.load(root/(phase+'_cpu_reference.pt'),weights_only=True)['actions'].reshape(24,20)
                    assert torch.equal(actions,expected);report['independent_reference_first_action_bitwise_exact']=True
                process.stdin.write(json.dumps({'command':'chunk','actions':actions.tolist()})+'\n');process.stdin.flush()
                obs=json.loads(process.stdout.readline());query+=1
                print(json.dumps({'seed':seed,'query':query,'seconds':seconds,'success':obs['metrics']['success'],'max_lift_m':obs['metrics']['max_lift_m']}),flush=True)
            report['episodes'].append(obs['metrics']);result.write_text(json.dumps(report,indent=2)+'\n')
        process.stdin.write(json.dumps({'command':'close'})+'\n');process.stdin.flush();process.stdin.close();assert process.wait()==0
    report['successes']=sum(e['success'] for e in report['episodes']);report['success_rate']=report['successes']/3
    report['stable_successes']=sum(e['stable_success'] for e in report['episodes']);report['stable_success_rate']=report['stable_successes']/3
    times=sorted(q['seconds'] for q in report['policy_queries']);report['latency_median_seconds']=times[len(times)//2]
    assert all(hashlib.file_digest(open(n,'rb'),'sha256').hexdigest()==h for n,h in report['source_sha256'].items())
    report.update(completed=True,stage='independent CPU closed-loop simulation evaluation complete');result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['source_sha256','policy_queries']},indent=2),flush=True)


if __name__=='__main__':main()
