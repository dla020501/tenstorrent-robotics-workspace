from pathlib import Path
import ast,hashlib,json,os
import requests,numpy as np
root=Path(__file__).resolve().parent
old=Path('/data/s2/minseok/vla7')
targets={'edge_official_weights':'https://kscale-public.s3.amazonaws.com/evla_18092024/evla_18092024.tar.gz',
'human_first_hssd_object':'https://huggingface.co/datasets/hssd/hssd-models/resolve/main/objects/0/012206d2b382d07af6b113f4968003c7d8d70b85.glb'}
r={}
for key,url in targets.items():
 try:
  resp=requests.get(url,stream=True,timeout=12)
  r[key]=dict(url=url,status=resp.status_code,detail=next(resp.iter_content(800)).decode(errors='replace')[:500] if resp.status_code>=400 else '',auth='anonymous public request')
  resp.close()
 except requests.RequestException as exc:r[key]=dict(url=url,error=str(exc))
h=old/'src/HumanVLA'
r['human_local']={p:(h/p).exists() for p in ('data/HITR_tasks/HITR_test.json','data/motions/motion.yaml','data/assets')}
dex=old/'src/DexVLA/evaluate/smart_eval_agilex.py'
node=next(n for n in ast.parse(dex.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='FakeRobotEnv')
space=dict(np=np);exec(compile(ast.Module([node],[]),str(dex),'exec'),space)
np.random.seed(0);sim=space['FakeRobotEnv']()
obs0,st0=sim.get_obs();res=sim.step(np.ones(14,np.float32));obs1,st1=sim.get_obs()
r['dex_divla_stock_default']=dict(file=str(dex),class_name='FakeRobotEnv',step_return=res,first_state=st0.tolist(),second_state=st1.tolist(),identical_14d_state=bool(np.array_equal(st0,st1)),observations_come_from_numpy_random='np.random.rand' in ast.unparse(node),success_signal_available=False,actual_agilex_interface_commented=True)

exitfile=root/'logs/human-raw-camera-exits.log'
if exitfile.exists():
    statuses={int(row.split()[0]):int(row.split()[1]) for row in exitfile.read_text().splitlines()}
    r['human_raw_camera']=dict(enable_tensors=False,graphics_negative1={'native_sim_created':'sim True' in (root/'logs/human-raw-camera--1.log').read_text(),'camera_handle':-1 if 'raw array camera handle -1' in (root/'logs/human-raw-camera--1.log').read_text() else None,'exit_code':statuses[-1]},graphics_0={'primary_cuda_context_failed':'Failed to create primary CUDA context' in (root/'logs/human-raw-camera-0.log').read_text(),'exit_code':statuses[0]},source='human_camera_probe.py')
r['human_author_drive']=dict(two_public_motion_files_retrieved=len(list((root/'human-motion').glob('*.pkl')))==2,assets_dir_listing_sample=['URDF','pcd200.xyz','pcd1000.xyz'],HSSD_visual_collision_glb_distributed_separately=True,source='https://drive.google.com/drive/folders/1tfrhZlZPcbEIxQA19drf-seHK_XdM-Eu',download_script='fetch_human_motion.py')
(root/'records/blockers.json').write_text(json.dumps(r,indent=2))
