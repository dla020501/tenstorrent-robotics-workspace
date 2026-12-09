"""Compute paired summaries from raw measurement rows; keep simulations and supervised targets separate."""
from pathlib import Path
import hashlib,json,numpy as np,shutil,zipfile
R=Path(__file__).resolve().parent;A=Path('/data/s2/minseok/fp32-nov29/policies-b')
def read(p):return json.loads(p.read_text())
def pair_stats(records):
 vals=np.array([[a['base'],a['cpu'],a['tt']] for a in records],dtype='float64')
 return dict(n=len(vals),base=float(vals[:,0].mean()),cpu_trained=float(vals[:,1].mean()),npu_trained=float(vals[:,2].mean()),tt_improved_windows=int((vals[:,2]<vals[:,0]).sum()))
def fixed(mode,rows):
 key='mse' if 'mse' in rows[0] else 'loss'
 result={}
 for split in ('train','prior_validation','new_holdout'):
  rec=[r for r in rows if r['split']==split];stats=pair_stats([r[key] for r in rec]);demos=sorted(set(r['demo'] for r in rec))
  paired=[pair_stats([r[key] for r in rec if r['demo']==d]) for d in demos]
  stats['n_trajectories']=len(demos);stats['tt_improved_trajectories']=sum(p['npu_trained']<p['base'] for p in paired);result[split]=stats
 return result
def rows(src):
 return [{k:r[k] for k in ('init','state','eval','success','steps','initial_sha256')} for r in src['rollouts']]
def run():
 out=R/'public';out.mkdir(exist_ok=True)
 summary={'question':'Does training improve held-out demonstration fit or same-initial-state closed-loop success?', 'two_updates':{},'extended_octo':{},'skills':read(A/'provenance.json')['tenstorrent_skills'],'note':'Holdout means excluded from this fine-tuning experiment, not verified absent from authors’ original pretraining. The published tests are single-task within-model comparisons. No duration ranking.'}
 raw={}
 for arch in ('octo','groot','dream','smol'):
  f=R/'results'/(f'{arch}-gain-fixed.json' if arch in ('groot','octo') else f'{arch}-gain.json')
  if not f.exists():continue
  d=read(f);data=d['fixed'] if 'fixed' in d else {'cpu':d['records']};s={}
  for k,rr in data.items():
   if rr and 'tt' in rr[-1].get('mse',rr[-1].get('loss',{})):s[k]=fixed(k,rr)
  raw[f.name]=d
  if not s:continue
  scope={'octo':'Frozen GGUF plus zero-init 6168 parameter residual head.', 'groot':'Frozen GGUF plus zero-init 98400 parameter residual head.', 'dream':'Frozen published model except last DiT projection, 5383 parameters.', 'smol':'Full action expert, 99,880,992 parameters. Frozen VLM. 117 projections and their gradients ported.'}[arch]
  item=dict(scope=scope,fixed_evaluators=s,train_trajectories=[8,9],new_holdout_trajectories=[12,20,31,37,44],new_holdout_frames_per_trajectory=2)
  if arch in ('groot','octo'):
   r=R/'results'/('octo-gain-roll.json' if arch=='octo' else 'groot-gain-rollcpu.json')
   if r.exists():item['matched_rollouts']=rows(read(r));raw[r.name]=read(r)
  else:
   baseline,new=(R/'results'/('dream_retrained_base_cpu.json' if arch=='dream' else 'smol_full_expert_roll_base_cpu.json'),A/'results'/('dream_retrained_tt_cpu.json' if arch=='dream' else 'smol_full_expert_roll_tt_cpu.json'))
   if not baseline.exists() and arch=='dream':baseline=Path('/workspace/workspace/outputs/vla7/dream_official_cpu.json')
   if baseline.exists():
    b,n=read(baseline),read(new);assert b['initial_observation_sha256']==n['initial_observation_sha256']
    item['matched_rollouts']=[dict(init=0,state=state,eval='cpu',success=obs['success'],steps=obs['steps'],initial_sha256=obs['initial_observation_sha256'],source=which) for state,obs,which in [('base',b,'archived unchanged checkpoint' if baseline.name=='dream_official_cpu.json' else 'new unchanged checkpoint'),('tt',n,'earlier two-update checkpoint rollout')]]
    raw[baseline.name]=b;raw[new.name]=n
  if arch=='dream' and not (R/'results/dream_retrained_base_cpu.json').exists():item['new_rollout_attempt']='New CPU-only filming reached at least 120 control steps and hit its 1200-second bound. Pre-update result is the completed archived control with the same checkpoint, evaluator, seed and initial observation.'
  summary['two_updates'][arch]=item
 models={}
 for ev in ['cpu','tt']:
  ep=R/'results'/f'octo-extended-{ev}.json'
  if ep.exists():
   e=read(ep);raw[ep.name]=e
   if '128' in e['curve']:
    end=e['curve']['128'];start=e['curve']['0'];a=np.array(start['holdout']['per_demo_mse']);z=np.array(end['holdout']['per_demo_mse']);delta=z-a
    rng=np.random.default_rng(20261130);ci=np.quantile(delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(1),[.025,.975]).tolist()
    models[ev]=dict(curve={k:[v['train']['mse'],v['holdout']['mse']] for k,v in e['curve'].items()},improved_holdout_trajectories=int(np.count_nonzero(z<a)),delta_ci95_by_trajectory_bootstrap=ci,checkpoint_sha256=e.get('weights_sha256'),changed_parameters=e.get('changed_weights'),fallback=e.get('fallback'),device_fds=e.get('device_fds'),links=e.get('links'))
 ext=dict(model='Frozen Octo-Small + 6,168-parameter residual action head', train='10 demos (0–9), 6 fixed fractional times each',holdout='10 separate demos (12,14,20,25,31,34,37,40,44,46), 6 times each',metric='Six-axis, four-action horizon supervised MSE; each demo has equal weight',init='zero correction to the pretrained policy',optimizer='6-window minibatch SGD, lr 0.01, 128 updates. Matched input order; derivatives and SGD on the selected device. Frozen backbone feature extraction and checkpoint scoring on CPU.',by_backend=models)
 f=R/'results/octo-gain-extended.json';old=R/'results/octo-gain-roll.json'
 if f.exists() and old.exists():
  current=rows(read(f));trained=[r for r in current if r['state']=='extended'];base=[r for r in rows(read(old))+current if r['state']=='base'];paired=[]
  for r in trained:
   b=next(r0 for r0 in base if r0['init']==r['init']);assert b['initial_sha256']==r['initial_sha256'];paired.append(dict(init=r['init'],eval=r['eval'],base_success=b['success'],trained_success=r['success'],base_steps=b['steps'],trained_steps=r['steps'],initial_sha256=r['initial_sha256']))
  ext['paired_rollouts']=paired;raw[f.name]=read(f)
  physical=[]
  for r in read(f)['rollouts']:
   if r['state']!='extended' or 'clip' not in r:continue
   evidence=R/'results'/('physics-'+Path(r['clip']).stem+'.json')
   if evidence.exists():
    frames=read(evidence);z=[p['object_m'][2] for p in frames];assert r['steps']+1==len(frames) and bool(frames[-1]['contact'] and frames[-1]['contained'])==r['success']
    physical.append(dict(init=r['init'],peak_lift_m=max(z)-z[0],final_object_basket_xy_m=frames[-1]['object_basket_xy_m'],contained_steps=sum(x['contained'] for x in frames),terminal_containment=frames[-1]['contained']))
  ext['npu_trained_evaluated_object_physics']=physical
 auto=R/'results/octo-autograd.json'
 if auto.exists():ext['native_pytorch_autograd_control']=read(auto);raw[auto.name]=read(auto)
 cpu_roll=R/'results/octo-gain-extendedcpu.json'
 if cpu_roll.exists():
  trace=rows(read(cpu_roll));raw[cpu_roll.name]=read(cpu_roll);paired=[]
  for r in (r for r in trace if r['state']=='extended'):
   before=next(q for q in trace if q['init']==r['init'] and q['state']=='base');assert before['initial_sha256']==r['initial_sha256'];paired.append(dict(init=r['init'],eval='cpu',base_success=before['success'],trained_success=r['success'],base_steps=before['steps'],trained_steps=r['steps'],initial_sha256=r['initial_sha256']))
  ext['paired_rollouts_cpu']=paired
 physics=R/'results/octo-physics-summary.json'
 if physics.exists():ext['initial0_task_physics']=read(physics);raw[physics.name]=read(physics)
 alter=R/'results/octo-action-change.json'
 if alter.exists():ext['action_clipping_and_first_chunk']=read(alter);raw[alter.name]=read(alter)
 summary['extended_octo']=ext
 for name,val in [('expert-summary',summary),('expert-raw',raw)]:
  (out/(name+'.json')).write_text(json.dumps(val,ensure_ascii=False,indent=2))
 files=['prepare.py','verify.py','baseline_stage.py','instrument.py','physics_summary.py','preview.py','cpu_clip.py','positive_clip.py','residual_gain.py','smol_gain.py','dream_gain.py','features.py','extended_train.py','extended_jobs.sh','reserved_training.sh','npu_jobs.sh','package_gain.py','action_change.py','autograd_check.py','owners.py','run.sh','sim.py','sim_eval.py','record.py','libero_client.py','worker.py','vector_backend.py','fast_worker.py','residual_policy.py','dream_save.py','dream_retrained.py','smol_matched.py','smol_full_expert.py','sim_physics.py','smol_full_roll.py','sim_dream.py','sim_eval_dream.py','previous-provenance.json','generated/octo-extended-inputs.npz','generated/octo-extended-update.mlir','results/octo-extended-inputs.json','octo/links.json','groot/links.json','README.md']
 with zipfile.ZipFile(out/'expert-replay.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for name in files:
   if (R/name).exists():z.write(R/name,name)
  for trace in sorted((R/'results').glob('physics-octo-physics-*.json')):z.write(trace,'physics/'+trace.name)
  for name,val in raw.items():z.writestr('measured/'+name,json.dumps(val))
  for target in ['expert-summary.json','expert-raw.json']:z.write(out/target,target)
 paths=sorted(p for p in out.iterdir() if p.is_file() and p.name!='manifest.json')
 (out/'manifest.json').write_text(json.dumps({'files':[{'name':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in paths]},indent=2))
run()
