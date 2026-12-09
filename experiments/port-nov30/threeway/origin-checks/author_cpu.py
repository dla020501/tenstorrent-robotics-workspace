"""Read-only CPU probes for the four author source trees. See run.sh for environment."""
import ast
import hashlib
import json
import subprocess
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path('/data/s2/minseok/vla7')
OUT = Path(__file__).resolve().parent
torch.manual_seed(51)
torch.set_num_threads(3)

def digest(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

def dex():
    import h5py
    import numpy as np
    from PIL import Image
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    src = ROOT / 'src/DexVLA'
    sys.path[:0] = [str(src), str(src/'policy_heads')]
    from models.unet_diffusion.modeling_unet_diffusion import ConditionalUnet1D, UnetDiffusionPolicyConfig
    from models.transformer_diffusion.modeling_scaledp import ScaleDP, ScaleDPPolicyConfig
    from qwen2_vla.utils.fusion_modules import ActionProjector, FiLM
    from torch import nn

    # Use the actual upstream fusion method without importing its GPU trainer.
    source = src/'qwen2_vla/models/modeling_qwen2_vla.py'
    fn = next(node for node in ast.walk(ast.parse(source.read_text())) if isinstance(node, ast.FunctionDef) and node.name=='film_forward')
    scope = {'torch': torch}
    exec(compile(ast.Module([fn], []), str(source), 'exec'),scope)
    qdir = ROOT/'downloads/Qwen2-VL-2B-Instruct'
    processor = AutoProcessor.from_pretrained(qdir)
    q = Qwen2VLForConditionalGeneration.from_pretrained(qdir, torch_dtype=torch.float32,attn_implementation='eager').eval()
    fusion = nn.Module()
    fusion.input_action_proj=ActionProjector(1536,1536)
    fusion.reasoning_action_proj=ActionProjector(1536,1536)
    fusion.reasoning_film=FiLM(feature_dim=1536,condition_dim=1536)
    with h5py.File(ROOT/'demos/dex/episode_47.hdf5') as h:
        imgs = [Image.fromarray(h['observations/images/'+c][24]).resize((320,240)) for c in ('cam_high','cam_left_wrist','cam_right_wrist')]
        instruction=h['language_raw'][0].decode()
        reason=h['substep_reasonings'][24].decode()
        user=[{'role':'user','content':[{'type':'image'}]*3+[{'type':'text','text':instruction}]}]
        prompt=processor.apply_chat_template(user,tokenize=False,add_generation_prompt=True)
        inputs=processor(text=[prompt+reason], images=imgs, return_tensors='pt')
        tail=len(processor.tokenizer(reason,add_special_tokens=False).input_ids)
        labels=inputs.input_ids.clone()
        labels[:,:-max(1,tail)]=-100
        with torch.no_grad():
            hs=q(**inputs,output_hidden_states=True,use_cache=False).hidden_states[-1]
            feat=scope['film_forward'](fusion,labels,inputs.input_ids,hs).clone()
        def normalized(key):
            x=np.asarray(h[key][:],dtype=np.float32)
            return torch.from_numpy((x-x.mean(0))/np.maximum(x.std(0),np.float32(.01)))
        act=normalized('action')[None,24:74]
        state=normalized('observations/qpos')[None,24]
    del q,fusion
    result={'fixture':{'episode':47,'time':24,'instruction':instruction,'teacher_forced_reason':reason,'features_sha256':digest(feat),'features_shape':list(feat.shape),'actions_sha256':digest(act),'state_sha256':digest(state),'initialization':'Official base Qwen2-VL-2B, real three-camera images and expert reasoning; untuned, seeded fusion weights.'}}
    for name,H in [('divla',16),('dexvla',50)]:
        torch.manual_seed(51)
        item=result[name]={}
        if name=='divla':
            net=ConditionalUnet1D(UnetDiffusionPolicyConfig(action_dim=14,state_dim=14,global_cond_dim=1536,prediction_horizon=16))
        else:
            net=ScaleDP(ScaleDPPolicyConfig(action_dim=14,state_dim=14,cond_dim=1536,prediction_horizon=50,model_size='ScaleDP_L'))
            ck=ROOT/'downloads/scale_dp_l/open_scale_dp_l_backbone.ckpt'
            pre=torch.load(ck,weights_only=True,map_location='cpu',mmap=True)['nets']['nets']
            state_dict={k.removeprefix('policy.noise_pred_net.'):v for k,v in pre.items() if k.startswith('policy.noise_pred_net.') and 'cond_obs_emb' not in k}
            try:
                net.load_state_dict(state_dict,strict=True)
            except RuntimeError as exc:
                item['strict_stage1_to_full_head_error']=str(exc)
            msg=net.load_state_dict(state_dict,strict=False)
            item['stage1_keys']={'raw':len(pre),'filtered':len(state_dict),'loaded':len(state_dict)-len(msg.unexpected_keys),'missing':msg.missing_keys,'unexpected':msg.unexpected_keys}
            del pre,state_dict
        net.eval().requires_grad_(False)
        for precision in ('fp32','cpu_autocast_bf16'):
            torch.manual_seed(210)
            kwargs={'actions':act[:,:H], 'hidden_states':feat,'states':state,'is_pad':torch.zeros(1,H,dtype=torch.bool)}
            try:
                with torch.no_grad(), torch.autocast('cpu',dtype=torch.bfloat16,enabled=precision=='cpu_autocast_bf16'):
                    loss=net(**kwargs)['loss'].detach()
                item[precision]={'loss':loss.item(),'finite':torch.isfinite(loss).item(),'dtype':str(loss.dtype)}
            except Exception as exc:
                item[precision]={'error':type(exc).__name__+': '+str(exc),'location':traceback.extract_tb(exc.__traceback__)[-4].line}
        del net
    return result

def human():
    import numpy as np
    from omegaconf import OmegaConf
    src=ROOT/'src/HumanVLA'
    sys.path.insert(0,str(src))
    from models.dagger.vla_network import VLANetwork
    cfg=OmegaConf.load(src/'cfg/student_rearrangement.yaml').student_network
    cfg.prop_dim,cfg.text_dim=223,768
    model=VLANetwork(cfg).eval()
    sd=torch.load(ROOT/'downloads/HumanVLA/student.pth',map_location='cpu',weights_only=True)['weight']
    keys=model.load_state_dict(sd,strict=True)
    video=src/'demo/laptop_vision_language_merge.mp4'
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-vf','fps=4,crop=400:400:1636:12,scale=256:256','-pix_fmt','rgb24','-f','rawvideo','-threads','1','pipe:1'])
    frames=torch.from_numpy(np.frombuffer(raw,dtype=np.uint8).copy().reshape(-1,256,256,3)).permute(0,3,1,2).float()/255
    task=json.loads((src/'data/HITR_tasks/HITR_test.json').read_text())[28]
    obs=dict(image=model.build_transform()[2](frames),text=torch.tensor(task['text_feat'],dtype=torch.float32).expand(len(frames),-1),prop=model.prop_normalizer.running_mean.detach().expand(len(frames),-1),last_action=torch.zeros(len(frames),28))
    with torch.no_grad():
        actions=model.get_action(obs)
    return {'checkpoint_num_state_tensors':len(sd),'missing':keys.missing_keys,'unexpected':keys.unexpected_keys,'frames':len(frames),'task_instruction':task['text'],'actions_shape':list(actions.shape),'finite_count':int(torch.isfinite(actions).sum()),'actions_absmax':float(actions.abs().max()),'actions_sha256':digest(actions),'input_limits':'Author video inset and matching HITR task text embedding; proprioception fixed to checkpoint running mean, zero previous action. No online environment or labels.'}

def edge():
    from typing import Optional
    import numpy as np
    from PIL import Image
    from transformers import Qwen2TokenizerFast, LlamaTokenizerFast
    file=ROOT/'src/EdgeVLA/prismatic/models/vlas/openvla.py'
    fn=next(x for x in ast.walk(ast.parse(file.read_text())) if isinstance(x,ast.FunctionDef) and x.name=='predict_action')
    scope=dict(torch=torch,Optional=Optional,np=np,Image=Image,LlamaTokenizerFast=LlamaTokenizerFast)
    exec(compile(ast.Module([fn], []),str(file),'exec'),scope)
    tok=Qwen2TokenizerFast.from_pretrained(ROOT/'downloads/Qwen2-0.5B')
    prompt=SimpleNamespace(add_turn=lambda **kwargs: None,get_prompt=lambda:'What action should the robot take to lift the cube?')
    shim=SimpleNamespace(vision_backbone=SimpleNamespace(image_transform=None),llm_backbone=SimpleNamespace(tokenizer=tok),get_prompt_builder=lambda:prompt,device=torch.device('cpu'))
    try:
        scope['predict_action'](shim,None,'lift the cube')
    except Exception as exc:
        return {'stock_unmodified_method_on_cpu':type(exc).__name__+': '+str(exc),'line':traceback.extract_tb(exc.__traceback__)[-1].lineno,'weights_needed_for_this_guard':False,'local_same_name_checkpoint':json.loads((ROOT/'downloads/edgevla-tiny-fmb/edgevla_metadata.json').read_text())}
    raise AssertionError('expected explicit tokenizer check')

if __name__=='__main__':
    name=sys.argv[1]
    try:
        result=globals()[name]()
    except Exception:
        result={'probe_failed':traceback.format_exc()}
    target=OUT/(name+'.json')
    target.write_text(json.dumps(result,indent=2)+'\n')
    if 'probe_failed' in result:
        print(result['probe_failed']);sys.exit(1)
