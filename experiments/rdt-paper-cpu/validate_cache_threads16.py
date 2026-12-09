import os,runpy
from pathlib import Path
root=Path('/data/s2/minseok/rdt-paper-cpu')
os.environ['VK_DRIVER_FILES']=str(root/'mesa/usr/share/vulkan/icd.d/lvp_icd.json')
os.environ['VK_ICD_FILENAMES']=os.environ['VK_DRIVER_FILES'];os.environ['MS_ASSET_DIR']=str(root/'maniskill-assets')
os.environ['XDG_RUNTIME_DIR']=str(root/'runtime');os.environ['LP_NUM_THREADS']='4'
runpy.run_path('/workspace/workspace/RDT2/tenstorrent/offline_devices.py')['deny_npu_access']()
import sys,importlib.util,json,hashlib,time,statistics
sys.path.insert(0,str(root/'RoboticsDiffusionTransformer'))
import torch,numpy as np,gymnasium as gym,mani_skill.envs,yaml
from PIL import Image
from scripts.maniskill_model import create_model
spec=importlib.util.spec_from_file_location('uncached',root/'uncached_timing_attempt/maniskill_model.py')
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
torch.set_num_threads(16)
registration={'image_seeds':[20241201,20241202],'noise_seeds':[0,1],'normalized_action_atol':.02,'normalized_action_rtol':.02,'normalized_action_relative_l2_limit':.01,'no_training':True,'cpu_only':True}
(root/'validation_threads16/registration.json').write_text(json.dumps(registration,indent=2)+'\n')
config=yaml.safe_load((root/'RoboticsDiffusionTransformer/configs/base.yaml').read_text())
policy=create_model(args=config,dtype=torch.bfloat16,device='cpu',pretrained=str(root/'assets/robotics-diffusion-transformer/maniskill-model/rdt/mp_rank_00_model_states.pt'),pretrained_text_encoder_name_or_path=None,pretrained_vision_encoder_name_or_path=str(root/'assets/google/siglip-so400m-patch14-384'))
text=torch.load(root/'assets/robotics-diffusion-transformer/maniskill-model/lang_embeds/text_embed_PushCube-v1.pt',map_location='cpu',weights_only=True)
env=gym.make('PushCube-v1',obs_mode='rgb',control_mode='pd_joint_pos',render_mode='rgb_array',sim_backend='cpu',render_backend='cpu')
report={'passed':False,'cases':[],'cpu_process_npu_access_denied':True,'cache_source_sha256':hashlib.file_digest((root/'RoboticsDiffusionTransformer/scripts/maniskill_model.py').open('rb'),'sha256').hexdigest()}
evidence=[]
for seed in registration['image_seeds']:
 obs,_=env.reset(seed=seed);image=Image.fromarray(env.render().squeeze(0).numpy());image.save(root/f'validation_threads16/input_{seed}.png')
 images=[None,None,None,image,None,None];qpos=obs['agent']['qpos'][:,:-1]
 for noise_seed in registration['noise_seeds']:
  policy.reset();torch.manual_seed(noise_seed);begin=time.monotonic()
  reference=original.RoboticDiffusionTransformerModel.step(policy,qpos,images,text);original_seconds=time.monotonic()-begin
  torch.manual_seed(noise_seed);begin=time.monotonic();actual=policy.step(qpos,images,text);cached_seconds=time.monotonic()-begin
  a,b=[2*(value-policy.action_min)/(policy.action_max-policy.action_min)-1 for value in [actual,reference]]
  torch.testing.assert_close(a,b,atol=.02,rtol=.02)
  relative=float((a-b).norm()/b.norm().clamp_min(1e-30));assert relative<=.01
  row={'image_seed':seed,'noise_seed':noise_seed,'relative_l2':relative,'maximum_normalized_absolute_error':float((a-b).abs().max()),'maximum_joint_action_absolute_error':float((actual-reference).abs().max()),'original_seconds':original_seconds,'cached_seconds':cached_seconds}
  report['cases'].append(row);evidence.append({'image_seed':seed,'noise_seed':noise_seed,'original':reference,'cached':actual});print(json.dumps(row),flush=True)
  (root/'validation_threads16/results.json').write_text(json.dumps(report,indent=2)+'\n')
env.close();torch.save(evidence,root/'validation_threads16/predictions.pt')
report.update(passed=True,original_median_seconds=statistics.median(row['original_seconds'] for row in report['cases']),cached_median_seconds=statistics.median(row['cached_seconds'] for row in report['cases']))
(root/'validation_threads16/results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
