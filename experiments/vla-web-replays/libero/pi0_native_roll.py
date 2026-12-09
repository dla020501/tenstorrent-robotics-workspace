from pathlib import Path
import json,sys,torch,numpy as np,h5py,traceback
from safetensors.torch import load_file
from transformers import AutoTokenizer
from sim_eval_pi0 import evaluate
from models.experimental.pi0.tests.pcc import test_pcc_ttnn_pi0_model as reference
from models.experimental.pi0.common.weight_loader import PI0WeightLoader
import ttnn
root=Path(__file__).resolve().parent;train,mode=sys.argv[1:3]
out=Path('/data/s2/minseok/vla-web-replays/libero/results')/('pi0_native_'+train+'_'+mode+'.json')
record=dict(train=train,eval=mode,scope='Tenstorrent PI0 full-model implementation, same pretrained checkpoint, two real cameras and 48 prompt tokens padded to tile length 64 with a false mask. BFloat16/BFP8 NPU path, interleaved Gemma QKV. CPU uses the matching Tenstorrent torch reference. At each inference both arms receive the same noise schedule. First 32 actions per replan.')
def save():out.write_text(json.dumps(record,indent=2))
base=root/'downloads/pi0-pytorch'
torch.set_num_threads(4);torch.manual_seed(42)
cfg=reference.create_config();loader=PI0WeightLoader(root/'generated/tt-official-config-defaults');loader.model_path=base
weights={k.removeprefix('model.'):v for k,v in load_file(base/'model.safetensors').items()}
if train!='pre':
    tuned=torch.load(root/'generated'/('pi0_'+train+'.pt'),mmap=True,weights_only=True)
    for name,value in tuned.items():
        key=name.removeprefix('model.');assert key in weights and weights[key].shape==value.shape,key
        weights[key]=value
    record['reloaded_tuned_tensors']=len(tuned)
head='paligemma_with_expert.paligemma.lm_head.weight'
weights['paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight']=weights[head]
loader._state_dict=weights
device=None
dev_stats=load_file(next(base.glob('policy_preprocessor_step*.safetensors')))
tokenizer=AutoTokenizer.from_pretrained(root/'tokens/pi0')
try:
    if mode=='tt':
        device=ttnn.open_device(device_id=0,l1_small_size=24576)
        policy=reference.PI0ModelTTNN(cfg,loader,device)
    else:policy=reference.PI0ModelTorch(cfg,loader)
    count=0
    def action(task,im,wrist,state):
        global count
        seed=42+count;count+=1
        token=tokenizer([task.rstrip()+'\n'],padding='max_length',max_length=48,truncation=True,return_tensors='pt')
        ids=torch.nn.functional.pad(token.input_ids,(0,16));mask=torch.nn.functional.pad(token.attention_mask.bool(),(0,16))
        images=[torch.nn.functional.interpolate(torch.from_numpy(np.ascontiguousarray(z)).permute(2,0,1)[None].float()/255,size=(224,224),mode='bilinear',align_corners=False)*2-1 for z in (im,wrist)]
        state=(torch.tensor(state)[None].float()-dev_stats['observation.state.mean'])/dev_stats['observation.state.std']
        state=torch.nn.functional.pad(state,(0,32-state.shape[-1]));masks=[torch.ones(1,dtype=torch.bool)]*2
        torch.manual_seed(seed)
        if mode=='tt':
            def upload(x):return ttnn.from_torch(x,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device,memory_config=ttnn.DRAM_MEMORY_CONFIG)
            images=list(map(upload,images));state=upload(state);mask=upload(mask.float())
            ids=ttnn.from_torch(ids,dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            ttnn.deallocate(policy.x_t_ttnn)
            policy.x_t_ttnn=upload(torch.randn(1,50,32))
        with torch.no_grad():a=policy.sample_actions(images=images,img_masks=masks,lang_tokens=ids,lang_masks=mask,state=state)
        if mode=='tt':a=ttnn.to_torch(a).float()
        a=(a[0,:,:7].float()*dev_stats['action.std']+dev_stats['action.mean']).clamp(-1,1)
        assert a.isfinite().all()
        return a[:32].numpy()
    demo=next(Path('/data/libero/libero_object').glob('*alphabet*'))
    with h5py.File(demo) as f:
        d=f['data/demo_46/obs'];t=32
        a=action(demo.stem.removesuffix('_demo').replace('_',' '),d['agentview_rgb'][t][::-1,::-1],d['eye_in_hand_rgb'][t][::-1,::-1],np.r_[d['ee_states'][t],d['gripper_states'][t]])
        record['held_out_pred']=a.tolist();save()
    count=0
    record['rollouts']=[]
    for init in ([0,1,2,3,4] if train==mode else [0]):
        count=0
        episode=evaluate(action,'libero_object',init)
        record['rollouts'].append(dict(initial_state=init,**episode))
        if init==0:record.update(episode)
        save();print('result',init,episode['success'],episode['steps'],flush=True)
except Exception as exc:
    record['error']=str(exc).split('backtrace:')[0];save();traceback.print_exc()
finally:
    if device is not None:ttnn.close_device(device)
