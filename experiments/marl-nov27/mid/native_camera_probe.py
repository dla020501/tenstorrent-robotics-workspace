from isaacgym import gymapi
import numpy as np,sys
g=gymapi.acquire_gym()
p=gymapi.SimParams();p.use_gpu_pipeline=False;p.physx.use_gpu=False;p.up_axis=gymapi.UP_AXIS_Z;p.gravity=gymapi.Vec3(0,0,-9.81)
s=g.create_sim(0,0,gymapi.SIM_PHYSX,p)
print('sim',s,flush=True)
e=g.create_env(s,gymapi.Vec3(-2,-2,0),gymapi.Vec3(2,2,3),1)
gr=gymapi.PlaneParams();gr.normal=gymapi.Vec3(0,0,1);g.add_ground(s,gr)
asset=g.create_box(s,1,1,1,gymapi.AssetOptions())
p=gymapi.Transform();p.p=gymapi.Vec3(0,0,.6)
g.create_actor(e,asset,p,'box',0,0)
cp=gymapi.CameraProperties();cp.width=128;cp.height=96;cp.enable_tensors=False
h=g.create_camera_sensor(e,cp);print('camera',h,flush=True)
assert h>=0
g.set_camera_location(h,e,gymapi.Vec3(2,-3,2),gymapi.Vec3(0,0,.4))
g.prepare_sim(s);g.simulate(s);g.fetch_results(s,True);g.step_graphics(s);g.render_all_camera_sensors(s)
a=g.get_camera_image(s,e,h,gymapi.IMAGE_COLOR);print('pixels',a.shape,a.std(),flush=True)
assert a.std()>1
