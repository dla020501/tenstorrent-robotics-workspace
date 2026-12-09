from pathlib import Path
import json,os,sys,traceback,torch,numpy as np,h5py
from PIL import Image
from unittest.mock import patch
import huggingface_hub
import ttnn
from smol_environment import evaluate
work=Path(__file__).resolve().parent
root=Path('/data/s2/minseok/vla7');up=root/'src/tt-metal'
ttnn.__path__.append(str(up/'ttnn/ttnn'));sys.path.insert(0,str(up))
from models.experimental.smolvla.tt.smol_vla import SmolVLAForActionPrediction
src=Path('/workspace/workspace/outputs/posttrain_libero');base=src/'checkpoints/step_001000/pretrained_model'
mode=sys.argv[1];cache=work/'generated'/('smol-official-local-'+mode);cache.mkdir(exist_ok=True);os.chdir(cache)
out=work/'records'/('smol-official-'+mode+'.json')
os.environ['VLA_CAPTURE_MP4']=str(work/'videos'/('smol-official-local-'+mode+'.mp4'))
cfg=json.load((base/'config.json').open());cfg['vlm_model_name']='HuggingFaceTB/SmolVLM2-500M-Video-Instruct';(cache/'config.json').write_text(json.dumps(cfg))
stats=json.load((src/'stats.json').open())
fetch_original=huggingface_hub.hf_hub_download
def local_model(repo_id,filename,*a,**kwargs):
    if repo_id=='vla7/local-smol':return str((cache if filename=='config.json' else base)/filename)
    return fetch_original(repo_id,filename,*a,**kwargs)
rec=dict(scope='Same task-finetuned step1000 checkpoint, experimental Tenstorrent policy class and its processor; CPU vs accelerated evaluation, 2 cameras, 10 denoising steps. Shared first 10 actions; fresh weight caches.',eval=mode)
dev=None;torch.set_num_threads(4);torch.manual_seed(42)
try:
    if mode=='tt':dev=ttnn.open_device(device_id=0)
    with patch.object(huggingface_hub,'hf_hub_download',side_effect=local_model):
        model=SmolVLAForActionPrediction.from_pretrained('vla7/local-smol',ttnn_device=dev)
    model.processor.image_processor.do_image_splitting=False;model.eval()
    step=0
    def action(task,im,wrist,state):
        global step
        torch.manual_seed(42+step);np.random.seed(42+step);step+=1
        imgs=[Image.fromarray(z[:,::-1]).resize((128,128),Image.Resampling.BILINEAR) for z in (im,wrist)]
        s=(torch.tensor(state,dtype=torch.float32)-torch.tensor(stats['state_mean']))/torch.tensor(stats['state_std'])
        with torch.no_grad():z=model.predict_action(images=imgs,robot_state=s,instruction=task,num_inference_steps=10,action_dim=7)
        a=(torch.tensor(z)*torch.tensor(stats['action_std'])+torch.tensor(stats['action_mean'])).clamp(-1,1)[:10].numpy()
        assert np.isfinite(a).all()
        return a
    f=next(Path('/data/libero/libero_spatial').glob('*between*ramekin*'))
    with h5py.File(f) as h:
        obs=h['data/demo_46/obs'];t=32
        a=action(f.stem.removesuffix('_demo').replace('_',' '),obs['agentview_rgb'][t][::-1,::-1],obs['eye_in_hand_rgb'][t][::-1,::-1],np.r_[obs['ee_states'][t],obs['gripper_states'][t]])
        rec['heldout_pred']=a.tolist();out.write_text(json.dumps(rec,indent=2))
    step=0;rec.update(evaluate(action,'libero_spatial'))
except Exception as exc:
    rec['error']=str(exc).split('backtrace:')[0];traceback.print_exc()
finally:
    out.write_text(json.dumps(rec,indent=2))
    if dev is not None:ttnn.close_device(dev)
