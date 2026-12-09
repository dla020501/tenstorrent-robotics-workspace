"""Check identity and preserve the actual JAX closed-loop results and time-aligned movies."""
import json,hashlib,subprocess,shutil
from pathlib import Path
import numpy as np
d=Path(__file__).parent;o=d/'openpi';dist=Path('/workspace/workspace/outputs/blackhole-vla-training-public/dist')
names=['cpu','native','port','cpu-after-native','cpu-after-port']
def read(f):return json.loads(f.read_text())
allruns={n:read(o/('episode-'+n+'.json')) for n in names}
assert all(r['stage']=='complete' and 'error' not in r for r in allruns.values())
assert len({r['initial_observation_sha256'] for r in allruns.values()})==1
assert len({allruns[n]['sha256_updated_head'] for n in names[:3]})==1
for n,r in allruns.items():
 path=Path(r['video']);assert path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
 a=np.load(r['action_trace']);assert a.shape==(r['steps'],7) and np.isfinite(a).all()
 assert hashlib.sha256(a.astype('<f4').tobytes()).hexdigest()==r['actions_sha256']
 if n in ('native','port'):assert r['device']['calls']==10*r['calls']
 target='clips/native/pi0-'+n+'.mp4';shutil.copyfile(path,dist/target);r['public_video']=target
trace={}
for n in names[1:]:
 ref=np.load(allruns['cpu']['action_trace']);other=np.load(allruns[n]['action_trace']);k=min(len(ref),len(other));delta=np.abs(ref[:k]-other[:k]);first=np.where(np.any(delta!=0,axis=1))[0]
 trace[n]=dict(common_steps=k,first_different_step=int(first[0])+1 if len(first) else None,max_abs=float(delta.max()),initial_chunk_max_abs=float(delta[:5].max()))
def film(arms,labels,dst):
 filters=[];inputs=[];total=max(allruns[a]['frames'] for a in arms)
 for i,(a,label) in enumerate(zip(arms,labels)):
  r=allruns[a];inputs+=['-i',r['video']];delay=(total-r['frames'])/10
  filters.append(f"[{i}:v]tpad=stop_mode=clone:stop_duration={delay:.2f},pad=256:286:0:30:color=0x183c30,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='{label}':fontsize=16:fontcolor=white:x=(w-tw)/2:y=4[v{i}]")
 filters.append('[v0][v1][v2]hstack=inputs=3:shortest=1[v]')
 subprocess.run(['ffmpeg','-v','error','-y',*inputs,'-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-pix_fmt','yuv420p','-threads','1','-crf','22','-movflags','+faststart',str(dist/'clips/native'/dst)],check=True)
film(names[:3],['JAX CPU','Native NPU readout','Ported NPU readout'],'pi0-inference.mp4')
film([names[0],*names[3:]],['CPU-trained','Native NPU-trained','Ported NPU-trained'],'pi0-training.mp4')
record={'checkpoint':'gs://openpi-assets/checkpoints/pi0_libero','environment':'LIBERO Object task 0, environment seed 7, fixed initialization 0, 280-step limit. Same action target, SGD lr=1e-5, five actions between policy queries and ten denoising steps.','arms':allruns,'against_original_cpu_trace':trace,'after_one_sgd':read(o/'sgd-diff.json')}
(o/'episodes.json').write_text(json.dumps(record,indent=2));(dist/'data/native/pi0-episodes.json').write_text(json.dumps(record,indent=2))
print([(n,r['success'],r['steps'],r['calls']) for n,r in allruns.items()])
