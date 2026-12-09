"""Released student on the author's actual egocentric inset and matching HITR instruction; no robot observation/action trace was released in the video."""
import sys,subprocess
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from common import *
sys.path.insert(0,str(OLD/'src/HumanVLA'))
from models.dagger.vla_network import VLANetwork
cfg=OmegaConf.load(OLD/'src/HumanVLA/cfg/student_rearrangement.yaml').student_network
cfg.prop_dim=223;cfg.text_dim=768
torch.set_num_threads(2);net=VLANetwork(cfg).eval().requires_grad_(False)
ck=OLD/'downloads/HumanVLA/student.pth'
net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['weight'],strict=True)
video=OLD/'src/HumanVLA/demo/laptop_vision_language_merge.mp4'
raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-vf','fps=4,crop=400:400:1636:12,scale=256:256','-pix_fmt','rgb24','-f','rawvideo','-threads','1','pipe:1'])
frames=torch.from_numpy(np.frombuffer(raw,dtype=np.uint8).copy().reshape(-1,256,256,3)).permute(0,3,1,2).float()/255.
task=json.loads((OLD/'src/HumanVLA/data/HITR_tasks/HITR_test.json').read_text())[28]
assert task['text']=='Move the laptop from the bed to the desk.'
obs=dict(image=net.build_transform()[2](frames),text=torch.tensor(task['text_feat'],dtype=torch.float32).expand(len(frames),-1),
         prop=net.prop_normalizer.running_mean.detach().expand(len(frames),-1),last_action=torch.zeros(len(frames),28))
be=TTBackend();head=TTLinear(net.actor_mlp[-1],be);net.actor_mlp[-1]=head
out={}
for train in ('original','cpu','tt'):
    if train!='original':head.load_state_dict(torch.load(ROOT/'weights'/('human-'+train+'.pt'),weights_only=True))
    be.enabled=False
    with torch.no_grad():a=fp(net.get_action(obs));be.enabled=True;b=fp(net.get_action(obs))
    out[train]=metric(a,b)
be.close()
save('human-public-frames',dict(scope='Open-loop forward only: actual 400x400 central crop of the author-distributed egocentric inset, 4 fps, resized to 256 and official image transform. Matching released HITR test item 28 text_feat. Fixed public running mean used for missing proprioception and zero previous actions; no ground-truth action labels or simulator.',video=str(video),source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),frames=len(frames),text=task['text'],results=out))
