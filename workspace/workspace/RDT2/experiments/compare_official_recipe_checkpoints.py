"""Compare original initialization, NPU-trained FM and published FM on CPU.

Use the four Appendix C.3 action metrics and the same five integration steps,
frozen Qwen features, and initial noise for every model. The prior simulated
evaluation frames are independent of the real UR5e training source. The real
UR5e example frames come from the training source and are reported separately.
"""
import hashlib
import json
import pickle
import sys
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access


def native_weights(path, initial, config):
    import numpy as np
    import torch
    from tenstorrent.checkpoint_layout import from_ttml_layout

    heads = config['rdt']['num_kv_heads']
    head_dim = config['rdt']['hidden_size'] // config['rdt']['num_heads']
    weights = {}
    digest = hashlib.sha256()
    # One open descriptor pins the checkpoint even if the trainer replaces it.
    with path.open('rb') as stream:
        header = pickle.load(stream)
        step = header['header']['updates']
        assert header['manifest']['optimizer']['steps'] == step
        manifest = header['manifest']['model']['named_parameters']
        assert set(manifest) == set(initial)
        for name, metadata in manifest.items():
            array = pickle.load(stream)
            assert metadata['dtype'] == 'BFLOAT16'
            digest.update(name.encode());digest.update(np.asarray(array).tobytes())
            value = torch.from_numpy(array.astype(np.float32)).to(torch.bfloat16)
            weights[name] = from_ttml_layout(name,value,initial[name].shape,heads,head_dim)
    return step,weights,digest.hexdigest()


def main():
    deny_npu_access()
    assets = Path('/data/s2/minseok/rdt2-assets')
    evidence = assets/'evidence'
    training = evidence/'official_recipe_20261116'
    sys.path.insert(0,str(training/'upstream_cpu'))

    import math
    import torch
    from accelerate import Accelerator
    from torch.nn.attention import SDPBackend,sdpa_kernel
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    from models.normalizer import LinearNormalizer
    from models.rdt_runner import RDTRunner
    from rdt.dataset import collate_fn
    from rdt.sample import compute_action_errors
    from tenstorrent.shard_data import RobotShardStream

    torch.set_num_threads(16)
    torch.set_num_interop_threads(1)
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    initial_path = training/'initial_weights.pt'
    initial = torch.load(initial_path,weights_only=True,mmap=True,map_location='cpu')
    source = evidence/'rdt2_x8_parallel_20261118'/'parallel_latest.checkpoint'
    step,trained,digest = native_weights(source,initial,config)
    published_path = Path(Path('outputs/tenstorrent/checkpoint/weights_path.txt').read_text().strip())
    published = torch.load(published_path,weights_only=True,mmap=True,map_location='cpu')
    variants = {'initial_step0':initial,f'npu_trained_step{step}':trained,'published_fm':published}
    models = {}
    for label,weights in variants.items():
        model = RDTRunner(config['action_dim'],config['pred_horizon'],
            {key:config[key] for key in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
            config['act_pos_emb_config'],state_dim=config['state_dim'],dtype=torch.bfloat16)
        model.load_state_dict(weights,strict=True)
        models[label] = model.to(torch.bfloat16).eval().requires_grad_(False)
        assert model.num_inference_timesteps == 5

    output = source.parent/f'checkpoint_comparison_step{step:09d}.json'
    assert not output.exists(), output
    paper = evidence/'paper_cpu_20261108'
    registration = json.loads((paper/'rdt2_cpu_registration.json').read_text())
    sim_path = evidence/'cpu_reactive_teacher_20261108'/'corrected_cpu_features.pt'
    sim_records = torch.load(sim_path,weights_only=True,map_location='cpu',mmap=True)['heldout']
    assert len(sim_records) == 70 and len(registration['samples']) == 32
    normalizer = LinearNormalizer.load(str(assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt'))
    accelerator = Accelerator(cpu=True)
    report = {'complete':False,'npu_optimizer_step':step,'npu_model_tensor_sha256':digest,
        'published_checkpoint':str(published_path),'initial_weights_sha256':hashlib.file_digest(initial_path.open('rb'),'sha256').hexdigest(),
        'published_weights_sha256':hashlib.file_digest(published_path.open('rb'),'sha256').hexdigest(),
        'inference':'original PyTorch CPU BF16 action expert and identical frozen CPU Qwen features for all weights',
        'integration_steps':5,'noise_seeds':registration['noise_seeds'],'records':[],'summary':{},
        'datasets':{'independent_sim_frames':'70 prerecorded simulator observations from heldout demonstration seeds, without policy rollout',
            'ur5e_example_frames':'32 fixed frames from the same dataset source as our run; exact training membership is unknown'},
        'closed_loop_trials':0}
    output.write_text(json.dumps(report,indent=2)+'\n')
    print('MODEL_COMPARISON_READY',step,flush=True)
    for split in report['datasets']:
        if split == 'independent_sim_frames':
            cases = sim_records
        else:
            dataset = RobotShardStream(sorted((paper/'data').glob('*.tar')),assets/'bimanual_ur5e/instructions.json')
            assert dataset.manifest == registration['dataset']
            processor = AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',use_fast=True,local_files_only=True)
            qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(assets/'rdt2_vq',local_files_only=True,
                torch_dtype=torch.bfloat16,attn_implementation='sdpa').to(torch.bfloat16).eval().requires_grad_(False)
            cases = registration['samples']
        for index,case in enumerate(cases):
            if split == 'independent_sim_frames':
                cache = case['cache']; mask = case['mask']; states = case['states']; target = case['actions'].float()
            else:
                sample = dataset[case['index']]
                assert sample['key'] == case['key']
                batch = collate_fn([sample],processor,dataset.instructions,image_corruption=False,state_dim=20)
                raw = batch['vision_language_model_inputs']
                with torch.inference_mode():
                    kv = qwen(**raw,use_cache=True).past_key_values
                cache = [kv[layer] for layer in config['selected_layers']]
                mask = raw['attention_mask'].bool(); states = batch['states']; target = batch['actions'].float()
            cache = [tuple(value.bfloat16() for value in pair) for pair in cache]
            for seed in report['noise_seeds']:
                noise = torch.randn(target.shape,generator=torch.Generator().manual_seed(seed+index)).bfloat16()
                for label,model in models.items():
                    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
                        normalized = model.predict_action(lang_kv_cache=cache,lang_attn_mask=mask,
                            state_tokens=states.bfloat16(),noisy_action=noise.clone())
                        prediction = normalizer['action'].unnormalize(normalized.float())
                    metrics = compute_action_errors(accelerator,prediction,target,2)
                    assert all(math.isfinite(value) for value in metrics.values()),(label,index,metrics)
                    report['records'].append(dict(split=split,key=case['key'],index=index,seed=seed,model=label,**metrics))
            if (index+1)%8 == 0 or index+1 == len(cases):
                print(split,index+1,len(cases),flush=True)
        report['summary'][split] = {}
        for label in models:
            rows = [row for row in report['records'] if row['split'] == split and row['model'] == label]
            report['summary'][split][label] = {key:sum(row[key] for row in rows)/len(rows) for key in metrics}
        output.write_text(json.dumps(report,indent=2)+'\n')
    report['complete'] = True
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['summary'],indent=2),flush=True)


if __name__ == '__main__':
    main()
