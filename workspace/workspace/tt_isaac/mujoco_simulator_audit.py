"""Independent original MuJoCo C audit of an API-launched batch trajectory."""
import sys
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_simulator_jobs import job_dir

def main():
 import mujoco
 assert mujoco.__version__=='3.3.2';folder=job_dir(sys.argv[1],sys.argv[2]);request=read_json(folder/'request.json');n=read_json(folder/'status.json');steps=request['steps']
 assert n['state']=='auditing' and n['trace_allocation_tracking'] and n['physics_cpu_fallback'] is False and closed(n['sources_sha256'])
 with np.load(folder/'trajectory.npz') as z:actual=z['state'].copy()
 assert actual.shape==(steps,16,112) and np.isfinite(actual).all()
 with np.load(DATA/'decplm/mujoco-adaptive/batch16-control-v1/schedule.npz') as z:s={k:z[k].copy() for k in z.files}
 model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));states=[mujoco.MjData(model) for _ in range(16)]
 for d,v in zip(states,s['initial']):d.qpos[:]=v[:57];d.qvel[:]=v[57:111];d.time=v[111]
 records=[];maxpos=maxvel=0.
 for step in range(steps):
  errors=[]
  for lane,d in enumerate(states):
   if s['reset_masks'][step,lane]:
    mujoco.mj_resetData(model,d);v=s['reset_states'][step,lane];d.qpos[:]=v[:57];d.qvel[:]=v[57:111];d.time=v[111]
   d.ctrl[:]=s['controls'][step,lane];d.qfrc_applied[:]=s['qfrc_applied'][lane];d.xfrc_applied[:]=s['xfrc_applied'][lane];mujoco.mj_step(model,d)
   qpos=float(abs(actual[step,lane,:57]-d.qpos).max());qvel=float(abs(actual[step,lane,57:111]-d.qvel).max());maxpos=max(maxpos,qpos);maxvel=max(maxvel,qvel);assert abs(actual[step,lane,111]-d.time)<1e-15
   errors.append(dict(lane=lane,qpos=qpos,qvel=qvel,passed=qpos<1e-4 and qvel<1e-3))
  records.append(dict(step=step,errors=errors))
 passed=all(e['passed'] for r in records for e in r['errors']);sources={**n['sources_sha256'],str(Path(__file__)):digest(__file__),str(folder/'request.json'):digest(folder/'request.json')}
 write_json(folder/'audit.json',dict(passed=passed,records=records,sources_sha256=sources,independent_original_c_verified=passed,accuracy=dict(environments=steps*16,maximum_qpos_error=maxpos,maximum_qvel_error=maxvel,qpos_bound=1e-4,qvel_bound=1e-3),checked_at=now()))
 assert passed,'Original qpos/qvel bounds exceeded'
if __name__=='__main__':main()
