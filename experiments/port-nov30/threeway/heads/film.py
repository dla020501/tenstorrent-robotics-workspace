from pathlib import Path
import json,hashlib,subprocess
import numpy as np
base=Path(__file__).parent;names=['author-cpu','native-tt','skill-tt','cpu-tree']
rows=[json.loads((base/(n+'.json')).read_text()) for n in names]
assert len({r['initial_observation_sha256'] for r in rows})==len({r['weight_sha256'] for r in rows})==1
for r in rows:assert hashlib.sha256(Path(r['video']).read_bytes()).hexdigest()==r['sha256']
lens=[r['frames'] for r in rows]
args=['ffmpeg','-v','error','-y']
for r in rows[:3]:args.extend(['-i',r['video']])
filters=[]
for i,title in enumerate(['Original CPU','Original layer on NPU','Ported layer on NPU']):
 extra=(max(lens[:3])-lens[i])/10
 filters.append(f"[{i}:v]tpad=stop_mode=clone:stop_duration={extra:.2f},pad=256:286:0:30:color=0x183c30,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='{title}':fontsize=18:fontcolor=white:x=(w-tw)/2:y=4[v{i}]")
filters.append('[v0][v1][v2]hstack=inputs=3:shortest=1[v]')
args+=['-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-pix_fmt','yuv420p','-threads','1','-crf','22','-movflags','+faststart',str(base/'adapter-threeway.mp4')]
subprocess.run(args,check=True)
actions=[np.load(r['action_trace']) for r in rows];pairs={}
for i,j in [(0,1),(0,2),(2,3)]:
 n=min(len(actions[i]),len(actions[j]));delta=np.abs(actions[i][:n]-actions[j][:n]);diff=np.where(np.any(delta!=0,axis=1))[0];grip=np.where(delta[:,-1]!=0)[0]
 pairs[names[i]+' vs '+names[j]]=dict(common_steps=n,first_action_difference=int(diff[0])+1 if len(diff) else None,first_gripper_difference=int(grip[0])+1 if len(grip) else None,all_actions_identical=bool(np.array_equal(actions[i],actions[j])),film_identical=rows[i]['sha256']==rows[j]['sha256'])
out={'rows':rows,'pairs':pairs,'video':'adapter-threeway.mp4','sha256':hashlib.sha256((base/'adapter-threeway.mp4').read_bytes()).hexdigest(),'shorter_episode':'Final frame held; simulator rendered every other step.'}
(base/'adapter-episode-comparison.json').write_text(json.dumps(out,indent=2))
print([(r['arm'],r['success'],r['steps']) for r in rows],pairs)
