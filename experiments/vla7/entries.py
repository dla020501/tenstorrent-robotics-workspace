from pathlib import Path
import os,sys,subprocess,concurrent.futures,json,time
root=Path(__file__).parent.resolve()
tasks={
'HumanVLA_train':('HumanVLA',['main.py','--headless','--cfg','cfg/student_rearrangement.yaml','--name','tt_port_probe']),
'HumanVLA_eval':('HumanVLA',['main.py','--test','--eval','--cfg','cfg/student_rearrangement.yaml','--ckpt','weights/humanvla.pth']),
'Diffusion-VLA':('DexVLA',['train_vla.py','--policy_head_type','unet_diffusion_policy','--output_dir',str(root/'tmp/divla')]),
'DexVLA':('DexVLA',['train_vla.py','--policy_head_type','scale_dp_policy','--output_dir',str(root/'tmp/dex')]),
'EdgeVLA':('EdgeVLA',['vla-scripts/test.py','--vla.type','debug','--data_root_dir',str(root/'demos'),'--run_root_dir',str(root/'tmp/edge')]),
'DreamVLA_train':('DreamVLA',['train.py','--phase','finetune']),
'DreamVLA_eval':('DreamVLA',['eval_libero.py','--resume_from_checkpoint',str(root/'downloads/DreamVLA/libero_obj_94.pth')]),
'RL4VLA':('RL4VLA/SimplerEnv',['simpler_env/train_ms3_ppo.py','--name=tt_port_probe','--env_id=PutOnPlateInScene25Main-v3','--seed=0']),
'VLA-RFT':('VLA-RFT/train/verl',['-m','verl.trainer.main_ppo','trainer.n_gpus_per_node=1']),
'RLinf-VLA':('RLinf',['examples/embodiment/train_embodied_agent.py','--config-name','libero_object_grpo_openvlaoft']),
'FlowPolicy_train':('FlowPolicy/FlowPolicy',['train.py','--config-name=flowpolicy.yaml','task=metaworld_door-close','training.device=cpu']),
'FlowPolicy_demo':('FlowPolicy',['third_party/Metaworld/gen_demonstration_expert.py','--env_name=door-close','--num_episodes','1','--root_dir',str(root/'demos/flow')]),
'MergeVLA':('MergeVLA',['model_merging/mergy.py'])}
def run(item):
 name,(cwd,args)=item
 log=root/'logs'/('entry-'+name+'.log')
 env=dict(os.environ,PYTHONPATH=':'.join([str(root/'src'/cwd),str(root/'src/FlowPolicy/FlowPolicy') if name.startswith('FlowPolicy') else '',str(root/'src/DexVLA/policy_heads') if 'Dex' in name or 'Diffusion' in name else '',os.environ['PYTHONPATH']]),WANDB_MODE='disabled',OMP_NUM_THREADS='1',LOCAL_RANK='0',MASTER_ADDR='localhost',MASTER_PORT='12355')
 with log.open('w') as f:
  p=subprocess.run([sys.executable,*args],cwd=root/'src'/cwd,env=env,stdout=f,stderr=f,timeout=120)
 lines=log.read_text().splitlines();return dict(name=name,command=args,cwd=cwd,returncode=p.returncode,last=lines[-1] if lines else '',log=str(log))
with concurrent.futures.ThreadPoolExecutor(3) as e:
 data=list(e.map(run,tasks.items()))
Path('/workspace/workspace/outputs/vla7/entries.json').write_text(json.dumps(data,indent=2))
