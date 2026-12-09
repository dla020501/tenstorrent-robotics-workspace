"""Combine completed controls. Distinct held-out trajectories are the sampling units."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib, json, shutil, statistics
import numpy as np
D=Path(__file__).resolve().parent
S=Path('/data/s2/minseok/fp32-nov29/vla-libero')
models={'pi0_torch':'pi0','oft_torch':'openvla-oft','adapter_torch':'vla-adapter','merge_tall':'mergevla'}
def digest(p):return sha256(p.read_bytes()).hexdigest()
def gather():
 meta=json.loads((S/'provenance.json').read_text())
 study={'date':'2026-11-30 UTC','task':'LIBERO Object, pick up the alphabet soup and place it in the basket, task 0. One recording per held-out trajectory.',
 'precision':'FP32 frozen original checkpoint on CPU. Selected output projection and weight-gradient run on the specified evaluation/training backend. Bias gradient, optimizer, and all other weights are on CPU.',
 'protocol':'The two SGD steps see only demonstration 8 frame 24 and 9 frame 48. Nine different trajectories are excluded from these two updates. Validation trajectories belong to the same task and may have been present during original pretraining. For each frame, before and after use the same target, preprocessing and random seed. Training loss gain and closed-loop gain are separate measurements. Rollout evaluation uses simulator seed 7 and the indicated numbered starting state. Fresh base is the original published action weights. Both CPU and TT-trained weights begin from these same bytes.',
 'sources':{},'results':{}}
 for model,slug in models.items():
  f=D/'results'/(model+'-control.json')
  if not f.exists():continue
  r=json.loads(f.read_text());prior=json.loads((S/'results'/(model+'.json')).read_text()); prior_training=prior.get('training',prior.get('train'))
  assert len(set(d[0] for d in r['validation_frames']))==9
  assert not ({d[0] for d in r['validation_frames']} & {d[0] for d in r['training_frames']})
  assert r['port']['fallback']==[] and r['projection_calls_training'].get('backward_weight',0)>0,r['port']
  matches={device:all(row['per_sample_'+part][:3]==prior_training[device][part] for part in ['before','after']) for device,row in r['before_after'].items()}
  assert r['update']['cpu']['initial_sha']==r['update']['tt']['initial_sha']
  assert all(row['changed']>0 for row in r['update'].values())
  for values in r['before_after'].values():
   deltas=np.array(values['per_sample_after'][2:])-np.array(values['per_sample_before'][2:])
   rng=np.random.default_rng(20261130)
   means=deltas[rng.integers(0,len(deltas),(20000,len(deltas)))].mean(1)
   values['held_out_delta_mean_after_minus_before']=float(deltas.mean())
   values['held_out_relative_delta_percent']=float(100*deltas.mean()/values['held_out_before'])
   values['held_out_mean_delta_95pct_trajectory_bootstrap']=[float(x) for x in np.quantile(means,[.025,.975])]
  r['original_three_losses_identical_to_nov29']=matches
  matched=[]
  for row in r['rollouts']:
   video=Path(row.pop('video')); assert digest(video)==row['sha256'];row['file']=video.name
   if row['init_id']==0 and row['train'] in ('tt','cpu'):
    old=next(old for old in prior['rollouts'] if old['train']==row['train'] and old['eval']==row['eval'])
    row['previous_trained_same_init']=row['initial_observation_sha256']==old['initial_observation_sha256']
    row['previous_trained_same_actions']=row['actions_sha256']==old['actions_sha256']
  for base in r['rollouts']:
   if base['train']!='base':continue
   trained=next((x for x in r['rollouts'] if x['init_id']==base['init_id'] and x['eval']==base['eval'] and x['train']=='tt'),None)
   source='fresh'
   if trained is None and base['init_id']==0 and all(matches.values()):
    old=next(row for row in prior['rollouts'] if row['train']=='tt' and row['eval']==base['eval'])
    trained=dict(old);source='Nov29, same original first three losses and initial observation; published source did not save entire weights'
   if trained is None:continue
   assert base['initial_observation_sha256']==trained['initial_observation_sha256']
   matched.append(dict(init_id=base['init_id'],eval=base['eval'],trained_observation=source,pre_success=base['success'],pre_steps=base['steps'],post_success=trained['success'],post_steps=trained['steps'],all_actions_equal=base['actions_sha256']==trained['actions_sha256'],initial_observation_sha256=base['initial_observation_sha256']))
  if slug=='pi0':
   proof=json.loads((D/'results/pi0-active-dimensions.json').read_text())
   r['loss_mask']={'action_dimensions':proof['config_original']['action']['shape'][0],'padded_output_dimensions':proof['max_action_dim'],'parameter_count_in_supervised_rows':proof['active_ceiling'],'parameter_count_changed':r['update']['tt']['changed'],'lerobot_loss_source_sha256':proof['sha256'],'source_line':1142}
  r['matched_rollouts']=matched
  study['sources'][slug]=dict(checkpoint=meta[model]['public_checkpoint'],author=meta[model]['upstream'],modified_fp32_entrypoint_sha256=digest(S/(model+'.py')),fresh_entrypoint_sha256=digest(D/(model+'.py')))
  study['results'][slug]=r
 extended=D/'results/adapter-extended.json'
 if 'vla-adapter' in study['results'] and extended.exists():
  r=json.loads(extended.read_text())
  if 'tt' in r['arms']:
   baseline=study['results']['vla-adapter']
   assert baseline['update']['tt']['initial_sha']==r['update']['tt']['initial_sha']
   matched=[]
   for row in r['rollouts']:
    video=Path(row.pop('video')); assert digest(video)==row['sha256'];row['file']=video.name
    row.pop('action_trace',None)
    base=next((b for b in baseline['rollouts'] if b['train']=='base' and b['eval']==row['eval'] and b['init_id']==row['init_id']),None)
    if base is None:continue
    assert base['initial_observation_sha256']==row['initial_observation_sha256']
    matched.append(dict(init_id=base['init_id'],eval=base['eval'],trained_observation='fresh',pre_success=base['success'],pre_steps=base['steps'],post_success=row['success'],post_steps=row['steps'],all_actions_equal=base['actions_sha256']==row['actions_sha256'],initial_observation_sha256=base['initial_observation_sha256']))
   r['matched_rollouts']=matched
   study['extended_adapter']=r
 out=D/'vla-learning-controls.json';tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(study,indent=2,ensure_ascii=False));tmp.replace(out)
 return study
if __name__=='__main__':
 study=gather()
 with ZipFile(D/'vla-learning-code.zip','w',ZIP_DEFLATED,compresslevel=9) as z:
  for f in sorted([*D.glob('*.py'),D/'run.sh',S/'author-fp32.patch',S/'provenance.json']):z.write(f,f.name)
  for f in (D/'README.md',):
   if f.exists():z.write(f,f.name)
 print([(m,[(r['eval'],r['init_id'],r['pre_success'],r['post_success']) for r in v['matched_rollouts']]) for m,v in study['results'].items()])
