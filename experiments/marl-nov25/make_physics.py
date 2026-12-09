from pathlib import Path
import json,statistics,hashlib,zipfile
import numpy as np
base=Path('/data/s2/minseok/marl-nov25/physics')
work=Path('/workspace/workspace')
out=work/'outputs/vla-web/dist/data/decplm-physics.zip'
root=work/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'
def load(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
trials=[]
cpu=load(base/'fastcpu/cpu.json')
cstates=np.load(base/'fastcpu/cpu-parallel16-0.npz')['state']
for f in sorted((base/'simulator-runs').iterdir()):
 d=load(f/'status.json') if (f/'status.json').is_file() else {}
 if not d.get('passed'):continue
 a=load(f/'audit.json')
 assert a['passed'] and a['independent_original_c_verified'] and d['physics_cpu_fallback'] is False and d['completed_steps']==64
 assert d['audit_sha256']==digest(f/'audit.json')
 z=np.load(f/'trajectory.npz')
 assert cstates.shape==z['state'].shape==(64,16,112)
 diff=np.abs(cstates-z['state'])
 pr=dict(id=f.name,seconds=d['simulation_seconds'],rate=d['environment_steps_per_second'],
     audit_sha256=d['audit_sha256'],trajectory_sha256=digest(f/'trajectory.npz'),
     maximum_qpos_error=diff[:,:,:57].max(),maximum_qvel_error=diff[:,:,57:111].max())
 assert abs(pr['maximum_qpos_error']-a['accuracy']['maximum_qpos_error'])<1e-15
 assert abs(pr['maximum_qvel_error']-a['accuracy']['maximum_qvel_error'])<1e-15
 trials.append(pr)
assert trials
cpu_rate={k:1024/statistics.median(x['seconds'] for x in cpu['records'] if x['mode']==k) for k in ['serial','parallel4','parallel16']}
n=1024/statistics.median(t['seconds'] for t in trials)
result=dict(task='decPLM two-robot MuJoCo fixed controls and selective resets',date='2026-11-25',hardware='single Blackhole physical chip 5',
 native_trials=trials,native_median_envsteps_per_s=n,cpu_median_envsteps_per_s=cpu_rate,
 cpu16_over_npu_rate=cpu_rate['parallel16']/n,environment_steps_per_trial=1024,qpos_bound=1e-4,qvel_bound=1e-3,
 notes='Policy-free simulator regression. CPU MuJoCo 3.3.2, three trials per CPU mode after warmup. Control upload, reset and device synchronization timed. Diagnostic export excluded. Other research jobs ran concurrently. The online PPO/PhysX experiments are separate.')
(base/'summary.json').write_text(json.dumps(result,indent=2))
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
 for f in ['summary.json','rerun.sh','run_cpu.py','trial3.sh','trial4.sh','fastcpu/cpu.json','fastcpu/cpu-parallel16-0.npz']:
  if (base/f).exists():z.write(base/f,f)
 for t in trials:
  fd=base/'simulator-runs'/t['id']
  for p in fd.iterdir():z.write(p,str(p.relative_to(base)))
 for p in (work/'tt_isaac').rglob('*'):
  if p.is_file() and p.suffix in {'.py','.cpp','.c','.h','.hpp'}:z.write(p,str(p.relative_to(work)))
 for name in ['batch16-control-v1/schedule.npz','batch-dynamics-v1/parameters.npz','batch16-control-timing-v8/audit.json']:
  z.write(root/name,'prior-inputs/'+name)
print(len(trials),n,cpu_rate,round(out.stat().st_size/1e6,2))
