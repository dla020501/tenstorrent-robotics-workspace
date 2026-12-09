"""Validate same-state, same-seed JAX rollout labels, videos and full-score dispatch, plus first matched-observation action differences."""
from pathlib import Path
import json,hashlib,subprocess,numpy as np
D=Path(__file__).resolve().parent;r=D/'results'
a,b=[json.loads((r/f'octo-rollout-{k}.json').read_text()) for k in ('cpu','port')];dev=json.loads((r/'octo-rollout-score-device.json').read_text());assert a['initial_observation_sha256']==b['initial_observation_sha256'] and a['checkpoint_sha256']==b['checkpoint_sha256'] and a['policy_rng_seed']==b['policy_rng_seed']
assert a['status']==b['status']=='completed' and dev['score_calls']==b['policy_calls']*b['diffusion_steps'] and not dev['fallback']
for o in [a,b]:
 vid=D/o['video'];j=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,nb_frames,duration','-of','json',vid]));stream=j['streams'][0];assert stream['codec_name']=='h264' and int(stream['nb_frames'])==o['video_frames']
 o['video_duration_s']=float(stream['duration']);o['status']='completed'
 if o['arm']=='port':o['score_device']=dev
 (r/f"octo-rollout-{o['arm']}.json").write_text(json.dumps(o,indent=2,allow_nan=False))
xx,yy=[np.load(r/f'octo-rollout-{k}-actions.npz')['actions'] for k in ('cpu','port')];steps=min(len(xx),len(yy));err=np.abs(xx[:steps]-yy[:steps]);m={'first_four_actions_same_image_conditioning':{'max_abs_6d':float(err[:4,:6].max()),'mae_6d':float(err[:4,:6].mean()),'gripper_signs_equal':bool((xx[:4,6]==yy[:4,6]).all())},'same_initial_observation':a['initial_observation_sha256'],'same_checkpoint':a['checkpoint_sha256'],'same_rng_inputs':a['policy_rng_seed'],'episodes_per_arm':1,'cpu_success':a['success'],'port_success':b['success'],'subsequent_closed_loop_actions_change_with_state':{'common_steps':steps,'max_abs_6d':float(err[:,:6].max()),'gripper_disagreement_steps':int((xx[:steps,6]!=yy[:steps,6]).sum())}}
(r/'octo-rollout-pair.json').write_text(json.dumps(m,indent=2));print(m)
