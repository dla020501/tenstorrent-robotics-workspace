"""Verify every finished LIBERO clip and expose scope and evidence for the site."""
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parent
model_names={'pi0_torch':'π0','oft_torch':'OpenVLA-OFT','adapter_torch':'VLA-Adapter','merge_tall':'MergeVLA'}
r=[]
for stem,model in model_names.items():
    path=root/'results'/(stem+'.json')
    if not path.exists():continue
    j=json.loads(path.read_text())
    for x in j.get('rollouts',[]):
        v=Path(x['video'])
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,codec_name,width,height,pix_fmt','-of','json',str(v)]))['streams'][0]
        assert probe['codec_name']=='h264' and probe['width']==probe['height']==256 and int(probe['nb_read_frames'])==x['frames']
        assert hashlib.sha256(v.read_bytes()).hexdigest()==x['sha256']
        assert x['success']==json.loads(v.with_suffix('.json').read_text())['success']
        r.append(dict(model=model,entry=stem+'.py',protocol='FP32 frozen CPU policy, final action projection trained/evaluated on selected backend, two SGD updates, LIBERO Object task 0, initial state 0, environment seed 7, policy rollout',seed=7,
                      matches_earlier_initial_observation=x['initial_observation_sha256']=='30dbb463c6a196bc2d6906cef7ed45e12ba5fc46404992713acd33f99c6ac982',reference=str(path),worker=str(root/(stem+'-run')/'worker.json'),**x))
(root/'manifest.json').write_text(json.dumps(r,indent=2))
subprocess.run([__import__('sys').executable,str(root/'compare_rollouts.py')],check=True)
subprocess.run([__import__('sys').executable,str(root/'aggregate.py')],check=True)
print('rows',len(r))
