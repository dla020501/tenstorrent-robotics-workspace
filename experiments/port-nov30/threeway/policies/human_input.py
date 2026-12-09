"""Save matched camera and motion input cases for the unmodified HumanVLA policy."""
from pathlib import Path
import torch,json,numpy as np,subprocess,sys
D=Path(__file__).resolve().parent
p=Path('/data/s2/minseok/port-nov30/regression/human_motion.py')
sys.path.insert(0,str(p.parent))
g={'__file__':str(p)};s=p.read_text().split('be=TTBackend()')[0];exec(compile(s,str(p),'exec'),g)
n=g['net'];src=g['src'];v=src/'demo/laptop_vision_language_merge.mp4'
raw=subprocess.check_output(['ffmpeg','-v','error','-ss','2','-i',str(v),'-vf','crop=400:400:1636:12,scale=256:256','-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','-threads','1','pipe:1'])
im=torch.from_numpy(np.frombuffer(raw,dtype=np.uint8).copy().reshape(256,256,3)).permute(2,0,1).float()/255
text=json.loads((src/'data/HITR_tasks/HITR_test.json').read_text())[28];assert text['text']=='Move the laptop from the bed to the desk.'
f=24
obs={'prop':torch.stack([n.prop_normalizer.running_mean,g['pa'][f]]),'image':torch.stack([n.build_transform()[2](im),torch.full_like(im,-1)]),'text':torch.stack([torch.tensor(text['text_feat'],dtype=torch.float32),torch.zeros(768)]),'last_action':torch.stack([torch.zeros(28),g['aa'][f]])}
torch.save({'obs':obs,'target':g['aa'][f+1]},D/'fixtures/human-original-input.pt')
