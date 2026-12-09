"""Independent original CPU policy on the actual simulator's initial image."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import inspect
import json
import time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
from torch.nn.attention import SDPBackend,sdpa_kernel
from models.rdt_runner import RDTRunner
from models.normalizer.normalizer import LinearNormalizer


def main(phase='pretrained'):
    assert phase in ['pretrained','real_finetuned','sim_finetuned','sim_finetuned_low_lr','sim_finetuned_short_yaw'];torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108');assets=root.parent.parent
    source=assets/'rdt2_vq';image_path=root/'simulation/expert_control/seed_11/observation_000.jpg'
    image=Image.open(image_path).convert('RGB');instruction='Lift the pot with both hands.'
    processor=AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',use_fast=True,local_files_only=True)
    messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':instruction}]}]
    text=processor.apply_chat_template(messages,add_generation_prompt=False)+'<|im_start|>assistant\n<|quad_start|>'
    raw=dict(processor(text=[text],images=[[image]],return_tensors='pt',padding=True))
    report={'completed':False,'phase':phase,'scope':__doc__,'cpu_process_npu_access_denied':True,
        'image_path':str(image_path),'image_sha256':hashlib.file_digest(image_path.open('rb'),'sha256').hexdigest(),
        'stage':'original CPU BF16 conditioner','npu_executions':0,'torch_version':torch.__version__}
    result=root/(phase+'_cpu_reference.json');result.write_text(json.dumps(report,indent=2)+'\n');start=time.monotonic()
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(source,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    with torch.inference_mode():output=model(**raw,use_cache=True,logits_to_keep=1)
    cache=[tuple(v.float() for v in (layer.keys,layer.values)) for layer in output.past_key_values.layers]
    del output
    checkpoint=Path('outputs/tenstorrent/checkpoint');config=json.loads((checkpoint/'source.json').read_text())['config']
    if phase=='pretrained':
        path=Path((checkpoint/'weights_path.txt').read_text().strip())
    else:
        training_path={'real_finetuned':'training.json','sim_finetuned':'sim_training.json',
            'sim_finetuned_low_lr':'sim_low_lr_extension/sim_training.json','sim_finetuned_short_yaw':'short_yaw_run/sim_training.json'}[phase]
        training=json.loads((root/training_path).read_text())
        assert training.get('passed',training.get('completed',False))
        path=Path(training['trained_weights']['path'])
        assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==training['trained_weights']['sha256']
    weights=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
    expert=RDTRunner(config['action_dim'],config['pred_horizon'],{k:config[k] for k in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},config['act_pos_emb_config'],state_dim=config['state_dim'],dtype=torch.float32)
    expert.load_state_dict({n:v.float() for n,v in weights.items()},strict=True,assign=True);expert.eval().requires_grad_(False)
    generator=torch.Generator().manual_seed(20261108+11*1000);noise=torch.randn((1,24,20),generator=generator)
    report['stage']='original CPU FP32 FM action generation';result.write_text(json.dumps(report,indent=2)+'\n')
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
        normalized=expert.predict_action(lang_kv_cache=[cache[i] for i in config['selected_layers']],lang_attn_mask=raw['attention_mask'].bool(),state_tokens=torch.zeros(1,1,20),noisy_action=noise)
    normalizer_path=assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt'
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):p=torch.load(normalizer_path,weights_only=True,map_location='cpu')
    normalizer=LinearNormalizer();normalizer.params_dict=p;normalizer.requires_grad_(False)
    actions=normalizer['action'].unnormalize(normalized)
    assert torch.isfinite(actions).all()
    times=[]
    for repeat in range(3):
        begin=time.monotonic()
        with torch.inference_mode():output=model(**raw,use_cache=True,logits_to_keep=1)
        current=[tuple(v.float() for v in (layer.keys,layer.values)) for layer in output.past_key_values.layers]
        with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
            repeated=expert.predict_action(lang_kv_cache=[current[i] for i in config['selected_layers']],lang_attn_mask=raw['attention_mask'].bool(),state_tokens=torch.zeros(1,1,20),noisy_action=noise)
            repeated=normalizer['action'].unnormalize(repeated)
        times.append(time.monotonic()-begin);assert torch.equal(repeated,actions)
    report['warm_policy_seconds']=times
    report['warm_timing_scope']='Original CPU Qwen BF16+FP32 FM five-step policy and unnormalization; same rawinput/noise,3warmcalls; excludes model loading, processor,rendering,I/O.'
    evidence=root/(phase+'_cpu_reference.pt');torch.save({'actions':actions,'normalized':normalized,'noise':noise,'raw_inputs':raw},evidence)
    paths=[Path(__file__),image_path,path,normalizer_path,checkpoint/'source.json',Path(inspect.getfile(Qwen2_5_VLForConditionalGeneration)),Path('models/rdt_runner.py'),*Path('models/rdt').glob('*.py')]
    report.update(completed=True,stage='independent original CPU simulated-image policy complete',cpu_seconds=time.monotonic()-start,
        source_sha256={str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},evidence_sha256=hashlib.file_digest(evidence.open('rb'),'sha256').hexdigest())
    result.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
