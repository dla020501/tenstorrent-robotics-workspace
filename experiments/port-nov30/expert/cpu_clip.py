"""Prepare the prespecified initial state 0 before/after examples from the same CPU evaluation."""
from pathlib import Path
import subprocess,json,hashlib
D=Path(__file__).resolve().parent
rows=json.loads((D/'results/octo-gain-extendedcpu.json').read_text())['rollouts'][:2]
assert [r['state'] for r in rows]==['base','extended'] and rows[0]['initial_sha256']==rows[1]['initial_sha256'] and all(r['init']==0 and r['eval']=='cpu' for r in rows)
meta={'init_index':0,'eval':'cpu','clip_policy':'Each second of output plays 20 simulator steps. Original recording captured every 2 steps at 10 fps; preserves its frame count and playback duration after 128px rescale. Includes the first and final observations.','rows':[]}
for i,(row,label) in enumerate(zip(rows,['before','after'])):
 src=D/'clips'/f'octo-extendedcpu-{i}.mp4';out=D/'public'/f'octo-cpu-{label}.mp4'
 subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-i',str(src),'-map','0:v:0','-vf','scale=128:128','-c:v','libx264','-preset','slow','-crf','28','-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)
 probe=lambda f:json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,r_frame_rate,duration','-of','json',str(f)]))['streams'][0]
 assert probe(src)==probe(out)
 meta['rows'].append({**row,'file':out.name,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'probe':probe(out)})
(D/'public/octo-cpu-clips.json').write_text(json.dumps(meta,indent=2))
