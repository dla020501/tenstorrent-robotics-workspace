from pathlib import Path
from fractions import Fraction
import json,csv,subprocess,hashlib,sys,zipfile
p=Path(__file__).resolve().parent
original=Path('/data/s2/minseok/fp32-nov29/tasks')
def sha(f):
 with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def video(path):
 cmd=['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,avg_frame_rate,nb_frames,width,height,duration','-of','json',str(path)]
 stream=json.loads(subprocess.check_output(cmd))['streams'][0]
 rgb_cmd=['ffmpeg','-threads','1','-v','error','-i',str(path),'-an','-f','hash','-hash','sha256','-']
 decoded=subprocess.check_output(rgb_cmd).decode().strip().split('=',1)[1]
 return dict(path=str(path.relative_to(p) if path.is_relative_to(p) else path.name),sha256=sha(path),decoded_frame_sequence_sha256=decoded,bytes=path.stat().st_size,**stream)
j=json.loads((p/'act-full/rollout.json').read_text())
old=json.loads((p/'original/rollout.json').read_text())
events=[json.loads(v) for v in (p/'pcie-rollout.jsonl').read_text().splitlines()]
assert len(events)==10 and all(x['valid'] for x in events) and events[-1]['stage']=='after_process'
assert all(x['endpoint']['bdf']=='0000:86:00.0' and x['upstream']['bdf']=='0000:80:01.6' for x in events)
assert all(x[k]['current_link_width']=='8' and x[k]['current_link_speed']=='32.0 GT/s PCIe' for x in events for k in ('endpoint','upstream'))
gpu=[e for e in events if e['require_open']]
assert len(gpu)==4 and all(set(e['device_fds'].values())=={'/dev/tenstorrent/29'} for e in gpu)
assert len(j['rollouts'])==len(old['rollouts'])==4 and j['checkpoint_sha256']==old['checkpoint_sha256']
rows=[]
for a,b in zip(j['rollouts'],old['rollouts']):
 assert a['train']==b['train'] and a['eval']==b['eval']
 v=video(p/'videos'/a['clip']); v0=video(original/'videos'/b['clip'])
 rows.append(dict(train=a['train'],eval=a['eval'],seed=a['seed'],success=a['success'],steps=a['steps'],calls=a['calls'],max_reward=a['max_reward'],seconds_x8_host=a['seconds'],previous_seconds=b['seconds'],delta_seconds=a['seconds']-b['seconds'],initial_observation_matches_prior=(a['initial_observation_sha256']==b['initial_observation_sha256']),actions_match_prior=(a['applied_actions_sha256']==b['applied_actions_sha256']),initial_observation_sha256=a['initial_observation_sha256'],applied_actions_sha256=a['applied_actions_sha256'],prior_applied_actions_sha256=b['applied_actions_sha256'],old_vs_new_video_bytes_match=(v['sha256']==v0['sha256']),old_vs_new_decoded_video_match=(v['decoded_frame_sequence_sha256']==v0['decoded_frame_sequence_sha256']),video=v,previous_video=v0))
 assert float(v['duration'])==6.04 and Fraction(v['avg_frame_rate'])==25 and int(v['nb_frames'])==151
def mkpair(tr):
 out=p/'videos'/('paired-'+tr+'-weights.mp4')
 ff=['ffmpeg','-y','-v','error','-threads','1','-i',str(p/'videos'/('act-full-'+tr+'-cpu.mp4')),'-threads','1','-i',str(p/'videos'/('act-full-'+tr+'-tt.mp4')),'-filter_complex_threads','1','-filter_complex',"[0:v][1:v]hstack=inputs=2,pad=iw:ih+26:0:26:color=black,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='CPU evaluation':fontcolor=white:fontsize=16:x=8:y=4,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='Blackhole evaluation':fontcolor=white:fontsize=16:x=w/2+8:y=4[v]",'-map','[v]','-c:v','libx264','-crf','23','-preset','fast','-pix_fmt','yuv420p','-threads','1','-movflags','+faststart',str(out)]
 subprocess.run(ff,check=True)
 pair=video(out)
 assert int(pair['nb_frames'])==151 and Fraction(pair['avg_frame_rate'])==25 and float(pair['duration'])==6.04
 return dict(training_weights=tr,**pair)
pairs=[mkpair(tr) for tr in ('cpu','tt')]
keyset=['train','eval','seed','success','steps','calls','max_reward','seconds_x8_host','previous_seconds','delta_seconds','initial_observation_matches_prior','actions_match_prior','old_vs_new_video_bytes_match','old_vs_new_decoded_video_match','initial_observation_sha256','applied_actions_sha256','prior_applied_actions_sha256']
with (p/'act-rollout-x8.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=keyset+['video'],extrasaction='ignore');w.writeheader()
 for r in rows:w.writerow(r|{'video':r['video']['path']})
proof={'selector':21,'fd':'/dev/tenstorrent/29','endpoint':events[0]['endpoint'],'parent':events[0]['upstream'],'events':len(events),'device_checks_with_fds':len(gpu),'pid':sorted({e['pid'] for e in gpu})}
report=dict(task='gym_aloha/AlohaTransferCube-v0',weights='Two saved CPU/Blackhole full-policy training checkpoints from the prior two-update ACT experiment, no retraining or substitutions.',inference_precision=j['scope'],hardware=proof,checkpoint_sha256=j['checkpoint_sha256'],fixed=j['fixed'],previous_fixed=old['fixed'],rows=rows,paired_videos=pairs,
 timer='Original eval_all wall clock starts after simulator socket connection and the three fixed demonstration predictions, before first observation is received, and stops after done, including reset, simulation, policy calls, recording/encoding and sim close. Excludes weight loading, prior fixed-batch predictions, worker startup before connect. One rollout per cell, fixed seed 42; no latency percentiles.',
 capture='Each source clip keeps every second simulation state plus terminal frame at 25 fps as the prior recorder did. Paired clips horizontally join the original camera streams at native 480×360 per panel, preserving 151 frames, 25 fps, 6.04 s, with a label strip. No video is acceleration-only wall-clock playback.',
 metadata={'policy_threads':4,'affinity':[48,49,50,51],'source_root':str(original),'source_list':{n:sha(original/n) for n in ('act_full_roll.py','act_full_resume.py','act_full_train.py','act_full_env.py','act_full_sim.sh','act_norm.py','act_conv.py','capture_video.py')},'notes':'The monitored rollout function adds topology and status logging only outside the timed source loop.'})
(p/'summary.json').write_text(json.dumps(report,indent=2))
(p/'hardware-proof.json').write_text(json.dumps(proof,indent=2))
files=['summary.json','hardware-proof.json','pcie-rollout.jsonl','act-rollout-x8.csv','act-full/rollout.json','act-full/evaluation.log','original/rollout.json','original/act_full_roll.py','pcie_proof.py','act_full_resume.py','act_full_train.py','act_full_roll.py','act_full_env.py','act_full_sim.sh','act_norm.py','act_conv.py','capture_video.py','run.sh','package.py']+[r['video']['path'] for r in rows]+[v['path'] for v in pairs]
with zipfile.ZipFile(p/'act-rollout-x8-evidence.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in files:z.write(p/name,name)
with zipfile.ZipFile(p/'act-rollout-x8-evidence.zip') as z:assert z.testzip() is None
for r in rows:print(r['train'],r['eval'],r['seconds_x8_host'],r['initial_observation_matches_prior'],r['actions_match_prior'],r['old_vs_new_decoded_video_match'])
print('zip', (p/'act-rollout-x8-evidence.zip').stat().st_size)
