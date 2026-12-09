"""Same NPU250 weights/noise on actual successful native observations.

Five posthoc cases from one reused development trajectory isolate inference
output differences. This is not another closed-loop policy success trial.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.nn.attention import SDPBackend,sdpa_kernel
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
from models.rdt_runner import RDTRunner
from models.normalizer import LinearNormalizer
from experiments.rdt2_sim.bridge import decode_chunk


def main():
    assert torch.__version__=='2.7.1+cpu'
    torch.set_num_threads(16);torch.set_num_interop_threads(1)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    assets=root.parent.parent;target=root/'native_success_trajectory_cpu_shadow.json';assert not target.exists()
    original=json.loads((root/'first_native_training_rollout.json').read_text())
    directory=Path(original['episode']['video']).parent
    weights=root/'native_step000250_weights.pt'
    assert hashlib.file_digest(weights.open('rb'),'sha256').hexdigest()==original['weights']['sha256']
    cfg=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    model=RDTRunner(cfg['action_dim'],cfg['pred_horizon'],
        {key:cfg[key] for key in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
        cfg['act_pos_emb_config'],state_dim=cfg['state_dim'],dtype=torch.float32).eval()
    model.load_state_dict(torch.load(weights,weights_only=True,mmap=True),strict=True)
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params=torch.load(assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',weights_only=True,map_location='cpu')
    normalizer=LinearNormalizer();normalizer.params_dict=params;normalizer.requires_grad_(False)
    qwen=Qwen2_5_VLForConditionalGeneration.from_pretrained(assets/'rdt2_vq',local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    processor=AutoProcessor.from_pretrained(assets/'qwen_processor',local_files_only=True,use_fast=True,padding_side='left')
    noise=torch.load(root/'evaluation_inputs.pt',weights_only=True)['rollout_noise']['53']
    report={'scope':__doc__,'completed':False,'weights_sha256':original['weights']['sha256'],
        'CPU_process_NPU_access_denied':True,'same_native_observations_and_noise':True,'cases':[]}
    for query in [0,4,6,10,11]:
        image_path=directory/f'observation_{query:03d}.jpg';data=np.load(directory/f'action_{query:03d}.npz')
        native_actions=torch.from_numpy(data['actions']).float()
        native_normalized=normalizer['action'].normalize(native_actions)
        native_targets=np.stack(decode_chunk(data['anchors'],data['actions']))
        image=Image.open(image_path).convert('RGB')
        messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':'Lift the pot with both hands.'}]}]
        text=processor.apply_chat_template(messages,add_generation_prompt=False)+'<|im_start|>assistant\n<|quad_start|>'
        raw=dict(processor(text=[text],images=[[image]],return_tensors='pt',padding=True))
        with torch.inference_mode():
            kv=qwen(**raw,use_cache=True).past_key_values
            for label,amp,backends in [('cpu_bf16_default',True,[SDPBackend.FLASH_ATTENTION,SDPBackend.MATH]),
                                      ('cpu_bf16_math',True,[SDPBackend.MATH]),('cpu_fp32',False,[SDPBackend.FLASH_ATTENTION,SDPBackend.MATH])]:
                cache=[tuple(value if amp else value.float() for value in kv[layer]) for layer in cfg['selected_layers']]
                with torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp),sdpa_kernel(backends):
                    normalized=model.predict_action(lang_kv_cache=cache,lang_attn_mask=raw['attention_mask'].bool(),
                        state_tokens=torch.zeros((1,1,20)),noisy_action=noise[query]).float().reshape(24,20)
                actions=normalizer['action'].unnormalize(normalized)
                expected=native_normalized.double();actual=normalized.double()
                physical=actions-native_actions
                cpu_targets=np.stack(decode_chunk(data['anchors'],actions.numpy()))
                relative=np.matmul(np.swapaxes(cpu_targets[...,:3,:3],-1,-2),native_targets[...,:3,:3])
                angle=np.degrees(np.arccos(np.clip((np.trace(relative,axis1=-2,axis2=-1)-1)/2,-1,1)))
                row={'query':query,'CPU_mode':label,'image_sha256':hashlib.file_digest(image_path.open('rb'),'sha256').hexdigest(),
                    'normalized_nrmse_vs_native':float((actual-expected).norm()/expected.norm()),
                    'normalized_max_abs':float((actual-expected).abs().max()),
                    'relative_action_position_rmse_m':float(physical[:,[0,1,2,10,11,12]].square().mean().sqrt()),
                    'maximum_gripper_width_difference_m':float(physical[:,[9,19]].abs().max()),
                    'decoded_TCP_target_position_rmse_m':float(np.mean((cpu_targets[...,:3,3]-native_targets[...,:3,3])**2)**.5),
                    'decoded_TCP_target_angle_max_deg':float(angle.max()),
                    'allclose_normalized_atol_rtol004':torch.allclose(normalized,native_normalized,atol=.04,rtol=.04)}
                report['cases'].append(row);target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(row),flush=True)
    report['completed']=True;target.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
