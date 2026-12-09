"""CPU PhysX on the author's real AMP humanoid. A reduced object-free tracking task."""
from isaacgym import gymapi,gymtorch
import ast,sys,numpy as np,torch,json,hashlib
from pathlib import Path
from types import SimpleNamespace
from multiprocessing.connection import Client
root=Path(__file__).resolve().parent
src=Path('/data/s2/minseok/vla7/src/HumanVLA')
sys.path.insert(0,str(src))
from utils import torch_utils
ts={}
def source_method(name,path):
    file=src/'envs'/path
    node=next(n for n in ast.walk(ast.parse(file.read_text())) if isinstance(n,ast.FunctionDef) and n.name==name)
    env=dict(torch=torch,np=np,torch_utils=torch_utils);exec(compile(ast.Module([node],[]),str(file),'exec'),env);return env[name]
scales=source_method('build_pd_offset_scale','humanoid.py')
prop=source_method('compute_prop_obs','HITRenv.py')
gym=gymapi.acquire_gym()
def create():
    params=gymapi.SimParams();params.up_axis=gymapi.UP_AXIS_Z;params.gravity=gymapi.Vec3(0,0,-9.81)
    params.dt=.0166666;params.substeps=2;params.use_gpu_pipeline=False
    params.physx.use_gpu=False;params.physx.num_threads=1;params.physx.num_position_iterations=4;params.physx.num_velocity_iterations=0
    sim=gym.create_sim(0,-1,gymapi.SIM_PHYSX,params);assert sim is not None
    ground=gymapi.PlaneParams();ground.normal=gymapi.Vec3(0,0,1);ground.static_friction=1.;ground.dynamic_friction=1.;gym.add_ground(sim,ground)
    opt=gymapi.AssetOptions();opt.angular_damping=.01;opt.max_angular_velocity=100.;opt.default_dof_drive_mode=gymapi.DOF_MODE_NONE
    asset=gym.load_asset(sim,str(src/'data/humanoid_assets'),'amp_humanoid.xml',opt)
    names=list(gym.get_asset_dof_names(asset));bodies=list(gym.get_asset_rigid_body_names(asset))
    env=gym.create_env(sim,gymapi.Vec3(-5,-5,0),gymapi.Vec3(5,5,5),1);pose=gymapi.Transform();pose.p=gymapi.Vec3(0,0,.9)
    actor=gym.create_actor(env,asset,pose,'humanoid',0,0);dp=gym.get_asset_dof_properties(asset);dp['driveMode'][:]=gymapi.DOF_MODE_POS
    gym.set_actor_dof_properties(env,actor,dp);gym.prepare_sim(sim)
    dummy=SimpleNamespace(device='cpu',num_body=len(bodies),names_dof=names,dof2index={n:i for i,n in enumerate(names)},dof_limit_lower=torch.from_numpy(dp['lower'].copy()),dof_limit_upper=torch.from_numpy(dp['upper'].copy()))
    scales(dummy)
    rt=gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim));jt=gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim));bt=gymtorch.wrap_tensor(gym.acquire_rigid_body_state_tensor(sim))
    return sim,dummy,rt,jt,bt,bodies
def refresh(s):
    gym.refresh_actor_root_state_tensor(s);gym.refresh_dof_state_tensor(s);gym.refresh_rigid_body_state_tensor(s)
def tick(s,cmd):
    gym.set_dof_position_target_tensor(s,gymtorch.unwrap_tensor(cmd.contiguous()))
    for i in range(2):gym.simulate(s);gym.fetch_results(s,True)
    refresh(s)
if len(sys.argv)==1:
    sim,d,rt,jt,bt,bodies=create()
    np.savez(root/'human-motion/native-pd.npz',names=np.array(d.names_dof),bodies=np.array(bodies),scale=d.pd_scale.numpy(),offset=d.pd_offset.numpy())
    gym.destroy_sim(sim);sys.exit(0)
con=Client(sys.argv[1])
while True:
    msg=con.recv()
    if msg is None:break
    sim,d,rt,jt,bt,bodies=create();root_state,js=msg
    refresh(sim);rt.copy_(torch.from_numpy(root_state));jt.copy_(torch.from_numpy(js))
    gym.set_actor_root_state_tensor(sim,gymtorch.unwrap_tensor(rt));gym.set_dof_state_tensor(sim,gymtorch.unwrap_tensor(jt))
    tick(sim,torch.from_numpy(js[:,0].copy()))
    for step in range(61):
        p=prop(d,bt[None,:,:3],bt[None,:,3:7],bt[None,:,7:10],bt[None,:,10:13])
        con.send((p.numpy().copy(),bt.numpy().copy(),jt.numpy().copy()))
        if step==60:break
        a=torch.tensor(con.recv());assert a.dtype==torch.float32
        tick(sim,(d.pd_offset+d.pd_scale*a).contiguous())
    gym.destroy_sim(sim)
