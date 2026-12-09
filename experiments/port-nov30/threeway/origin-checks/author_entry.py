"""Unmodified full DiVLA model class initialized with the source recipe's public Qwen backbone."""
import json
import sys
import traceback
from pathlib import Path
import h5py
import torch
from PIL import Image
from transformers import AutoProcessor
root=Path('/data/s2/minseok/vla7')
src=root/'src/DexVLA'
sys.path[:0]=[str(src),str(src/'policy_heads')]
from models.unet_diffusion.modeling_unet_diffusion import UnetDiffusionPolicyConfig
from qwen2_vla.models.configuration_qwen2_vla import Qwen2VLAConfig
from qwen2_vla.models.modeling_qwen2_vla import Qwen2VLForConditionalGenerationForVLA
case=sys.argv[1] if len(sys.argv)>1 else 'divla'
out={'model':case}
try:
    torch.manual_seed(51)
    torch.set_num_threads(3)
    cfg=Qwen2VLAConfig.from_pretrained(str(src/'docs/config.json'))
    cfg.policy_head_type='unet_diffusion_policy'
    cfg.policy_head_config=UnetDiffusionPolicyConfig(action_dim=14,state_dim=14,global_cond_dim=cfg.hidden_size,prediction_horizon=16)
    if case=='dexvla':
        from models.transformer_diffusion.modeling_scaledp import ScaleDPPolicyConfig
        cfg.policy_head_type='scale_dp_policy'
        cfg.policy_head_config=ScaleDPPolicyConfig(action_dim=14,state_dim=14,cond_dim=cfg.hidden_size,prediction_horizon=50,model_size='ScaleDP_L')
    cfg.using_film=True
    cfg.llm_loss_weight=1
    data=root/'downloads/Qwen2-VL-2B-Instruct'
    net,info=Qwen2VLForConditionalGenerationForVLA.from_pretrained(data,config=cfg,torch_dtype=torch.float32,attn_implementation='eager',output_loading_info=True)
    out['state_tensor_keys']=len(net.state_dict())
    out['pretrained_new_keys']=len(info['missing_keys'])
    out['unexpected_ckpt_keys']=len(info['unexpected_keys'])
    out['params']=sum(t.numel() for t in net.parameters())
    if case=='dexvla':
        trained=torch.load(root/'downloads/scale_dp_l/open_scale_dp_l_backbone.ckpt',map_location='cpu',weights_only=True,mmap=True)['nets']['nets']
        stock={k.removeprefix('policy.noise_pred_net.'):v for k,v in trained.items() if k.startswith('policy.noise_pred_net.') and 'cond_obs_emb' not in k}
        status=net.policy_head.load_state_dict(stock,strict=False)
        out['stage1_loaded']=len(stock)-len(status.unexpected_keys)
        out['missing_after_stage1']=status.missing_keys
    processor=AutoProcessor.from_pretrained(data)
    with h5py.File(root/'demos/dex/episode_47.hdf5') as h:
        t=24
        imgs=[Image.fromarray(h['observations/images/'+c][t]).resize((320,240)) for c in ('cam_high','cam_left_wrist','cam_right_wrist')]
        instruction=h['language_raw'][0].decode()
        reason=h['substep_reasonings'][t].decode()
        prompt=processor.apply_chat_template([{'role':'user','content':[{'type':'image'}]*3+[{'type':'text','text':instruction}]}],tokenize=False,add_generation_prompt=True)
        batch=processor(text=[prompt+reason],images=imgs,return_tensors='pt')
        batch['labels']=batch.input_ids.clone()
        batch['labels'][:,:-len(processor.tokenizer(reason,add_special_tokens=False).input_ids)]=-100
        H=16 if case=='divla' else 50
        batch['actions']=torch.tensor(h['action'][t:t+H])[None].float()
        batch['states']=torch.tensor(h['observations/qpos'][t])[None].float()
        batch['is_pad']=torch.zeros(1,H,dtype=torch.bool)
    out['batch_token_shape']=list(batch.input_ids.shape)
    with torch.no_grad():
        result=net(**batch)
    out['result']=str(type(result))
except Exception as exc:
    out['error']=type(exc).__name__+': '+str(exc)
    out['trace']=[{'file':Path(f.filename).name,'line':f.lineno,'code':f.line} for f in traceback.extract_tb(exc.__traceback__)[-6:]]
Path(__file__).with_name('author-entry.json' if case=='divla' else 'author-entry-dexvla.json').write_text(json.dumps(out,indent=2)+'\n')
