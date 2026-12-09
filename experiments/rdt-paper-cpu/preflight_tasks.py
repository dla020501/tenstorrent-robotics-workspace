import os,runpy
from pathlib import Path
root=Path('/data/s2/minseok/rdt-paper-cpu')
os.environ['VK_DRIVER_FILES']=str(root/'mesa/usr/share/vulkan/icd.d/lvp_icd.json');os.environ['VK_ICD_FILENAMES']=os.environ['VK_DRIVER_FILES']
os.environ['MS_ASSET_DIR']=str(root/'maniskill-assets');os.environ['XDG_RUNTIME_DIR']=str(root/'runtime');os.environ['LP_NUM_THREADS']='2'
runpy.run_path('/workspace/workspace/RDT2/tenstorrent/offline_devices.py')['deny_npu_access']()
import json,torch,gymnasium as gym,mani_skill.envs
from PIL import Image
torch.set_num_threads(2);out=root/'preflight';out.mkdir(exist_ok=True);records=[]
for task in ['PushCube-v1','PickCube-v1','StackCube-v1','PegInsertionSide-v1','PlugCharger-v1']:
 env=gym.make(task,obs_mode='rgb',control_mode='pd_joint_pos',render_mode='rgb_array',reward_mode='sparse' if task=='PlugCharger-v1' else 'dense',sensor_configs={'shader_pack':'default'},human_render_camera_configs={'shader_pack':'default'},viewer_camera_configs={'shader_pack':'default'},sim_backend='cpu',render_backend='cpu')
 obs,info=env.reset(seed=20241201);frame=env.render().squeeze(0);assert env.unwrapped.device.type=='cpu'
 Image.fromarray(frame.numpy()).save(out/(task+'.png'))
 record={'task':task,'frame_shape':list(frame.shape),'qpos':obs['agent']['qpos'].tolist(),'control_mode':env.unwrapped.control_mode,'device':str(env.unwrapped.device),'task_success_evaluation':False,'reward_mode':env.unwrapped.reward_mode}
 records.append(record);print(json.dumps(record),flush=True);env.close()
(out/'results.json').write_text(json.dumps({'completed':True,'cpu_only':True,'tasks':records},indent=2)+'\n')
