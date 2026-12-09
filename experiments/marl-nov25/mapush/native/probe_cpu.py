from isaacgym import gymapi
import numpy as np
g=gymapi.acquire_gym()
p=gymapi.SimParams();p.use_gpu_pipeline=False;p.physx.use_gpu=False;p.up_axis=gymapi.UP_AXIS_Z
p.gravity=gymapi.Vec3(0,0,-9.81)
print("acquired",g,flush=True)
s=g.create_sim(0,-1,gymapi.SIM_PHYSX,p)
print("sim",s,flush=True)
assert s is not None
e=g.create_env(s,gymapi.Vec3(-1,-1,0),gymapi.Vec3(1,1,1),1)
ground=gymapi.PlaneParams();ground.normal=gymapi.Vec3(0,0,1);g.add_ground(s,ground)
asset=g.create_box(s,.2,.2,.2,gymapi.AssetOptions())
pose=gymapi.Transform();pose.p=gymapi.Vec3(0,0,1.)
actor=g.create_actor(e,asset,pose,'box',0,0)
g.prepare_sim(s)
print("box before",g.get_actor_rigid_body_states(e,actor,gymapi.STATE_POS)['pose']['p'],flush=True)
for i in range(90):g.simulate(s);g.fetch_results(s,True)
print("box after",g.get_actor_rigid_body_states(e,actor,gymapi.STATE_POS)['pose']['p'],flush=True)
g.destroy_sim(s)
