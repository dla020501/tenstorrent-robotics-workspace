"""Isolate whether raw CPU-array rendering can fix the original HITR camera dependency."""
import sys
from isaacgym import gymapi
g=gymapi.acquire_gym();p=gymapi.SimParams();p.use_gpu_pipeline=False;p.physx.use_gpu=False
s=g.create_sim(0,int(sys.argv[1]),gymapi.SIM_PHYSX,p);print('sim',s is not None,flush=True)
e=g.create_env(s,gymapi.Vec3(-1,-1,0),gymapi.Vec3(1,1,2),1);c=gymapi.CameraProperties();c.width=c.height=64;c.enable_tensors=False
cam=g.create_camera_sensor(e,c);print('raw array camera handle',cam,flush=True)
if cam<0:sys.exit(2)
g.set_camera_location(cam,e,gymapi.Vec3(2,2,1),gymapi.Vec3(0,0,.3))
g.prepare_sim(s);g.simulate(s);g.fetch_results(s,True);g.step_graphics(s);g.render_all_camera_sensors(s)
im=g.get_camera_image(s,e,cam,gymapi.IMAGE_COLOR);print('raw camera',im.shape,im.max(),flush=True)
g.destroy_sim(s)
