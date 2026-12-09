from pathlib import Path
import sys,json,traceback
from isaacgym import gymapi
r={'scope':'Official Isaac Gym Preview 4, CPU PhysX; independent low-level smoke test. Torch policy running on a separate compatible Python.'}
dst=Path('/workspace/workspace/outputs/vla7/human_isaac_probe.json')
def save(): dst.write_text(json.dumps(r,indent=2))
try:
    gym=gymapi.acquire_gym()
    p=gymapi.SimParams();p.use_gpu_pipeline=False;p.physx.use_gpu=False
    sim=gym.create_sim(0,-1,gymapi.SIM_PHYSX,p);r['cpu_physics_handle']=sim is not None;save()
    if sim:
        env=gym.create_env(sim,gymapi.Vec3(-2,0,-2),gymapi.Vec3(2,2,2),1)
        box=gym.create_box(sim,0.2,0.2,0.2,gymapi.AssetOptions())
        pose=gymapi.Transform();pose.p=gymapi.Vec3(0,1,0)
        actor=gym.create_actor(env,box,pose,'box',0,0)
        gym.prepare_sim(sim);gym.simulate(sim);gym.fetch_results(sim,True);r['physics_stepped']=True;save()
        prop=gymapi.CameraProperties();prop.width=64;prop.height=64
        r['camera_handle_graphics_disabled']=gym.create_camera_sensor(env,prop);save()
        gym.destroy_sim(sim)
except Exception:
    r['error']=traceback.format_exc();save()
