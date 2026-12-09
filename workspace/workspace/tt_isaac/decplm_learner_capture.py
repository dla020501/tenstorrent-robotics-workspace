"""Record real original-runner PPO batches/gradients/Adam states for NPU ports.

The original generator, backward, clipping and optimizer execute unchanged.
Capturing these values is diagnostic evidence, not an NPU learner implementation.
"""
import hashlib
from pathlib import Path

import numpy as np

from .storage import now, write_json


class LearnerCapture:
    batch_names=('observations','critic_observations','actions','target_values',
                 'advantages','returns','old_log_prob','old_mean','old_std')

    def __init__(self,algorithm,directory):
        if (algorithm.policy.is_recurrent or algorithm.rnd or algorithm.symmetry
            or algorithm.has_auxiliary or algorithm.has_teacher):
            raise ValueError('Capture currently covers the released feed-forward PPO without auxiliary objectives')
        if algorithm.policy.noise_std_type!='scalar' or algorithm.policy.bound_scale:
            raise ValueError('Audit changed original action distribution before recording')
        if len(algorithm.optimizer.param_groups)!=1:
            raise ValueError('Expected the original single Adam parameter group')
        self.algorithm=algorithm
        self.directory=Path(directory);self.directory.mkdir(exist_ok=False)
        self.parameters=list(algorithm.policy.named_parameters())
        group=algorithm.optimizer.param_groups[0]
        if ([id(p) for p in group['params']]!=[id(p) for _,p in self.parameters]
            or group.get('amsgrad') or group.get('weight_decay',0)!=0):
            raise ValueError('Audit changed optimizer order or Adam variant')
        self.report={'state':'recording','task_success':False,'backend':'original-torch-cpu',
                     'scope':'Actual original PPO mini-batches and updates, captured without substituting the training algorithm',
                     'parameters':[{'name':n,'shape':list(p.shape)} for n,p in self.parameters],
                     'batch_fields':list(self.batch_names),'cases':[],
                     'normalize_advantage_per_mini_batch':algorithm.normalize_advantage_per_mini_batch,
                     'clip_param':algorithm.clip_param,'entropy_coef':algorithm.entropy_coef,
                     'value_loss_coef':algorithm.value_loss_coef,'max_grad_norm':algorithm.max_grad_norm,
                     'use_clipped_value_loss':algorithm.use_clipped_value_loss,
                     'betas':list(group['betas']),'epsilon':group['eps'],
                     'desired_kl':algorithm.desired_kl,'schedule':algorithm.schedule,
                     'source_run':self.directory.parent.name,'started_at':now()}
        self.batch=None
        generator=algorithm.storage.mini_batch_generator
        def observed_generator(*args,**kwargs):
            for batch in generator(*args,**kwargs):
                self.batch={name:self.array(value) for name,value in zip(self.batch_names,batch)}
                yield batch
        algorithm.storage.mini_batch_generator=observed_generator
        self.save_report()

    @staticmethod
    def array(value):
        return value.detach().cpu().numpy().copy()

    def before_step(self):
        if self.batch is None:raise RuntimeError('No actual PPO batch observed')
        values=dict(self.batch)
        for name,parameter in self.parameters:
            values['parameter.'+name]=self.array(parameter)
            if parameter.grad is None:raise ValueError('Missing original gradient: '+name)
            values['clipped_gradient.'+name]=self.array(parameter.grad)
            state=self.algorithm.optimizer.state[parameter]
            for key in ('exp_avg','exp_avg_sq'):
                values[key+'.'+name]=(self.array(state[key]) if key in state
                                            else np.zeros(tuple(parameter.shape),dtype='float32'))
            value=state.get('step',0.)
            values['step.'+name]=np.asarray(float(value),dtype='float32')
        values['learning_rate']=np.asarray(self.algorithm.optimizer.param_groups[0]['lr'],dtype='float32')
        return values

    def after_step(self,values):
        for name,parameter in self.parameters:
            values['updated_parameter.'+name]=self.array(parameter)
            state=self.algorithm.optimizer.state[parameter]
            for key in ('exp_avg','exp_avg_sq'):
                values['updated_'+key+'.'+name]=self.array(state[key])
        number=len(self.report['cases'])+1
        path=self.directory/f'update-{number:04d}.npz'
        np.savez_compressed(path,**values)
        self.report['cases'].append({'update':number,'file':path.name,
                                    'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                                    'samples':int(values['observations'].shape[0]),
                                    'learning_rate':float(values['learning_rate'])})
        self.save_report()

    def save_report(self):
        write_json(self.directory/'capture.json',{**self.report,'updated_at':now()})

    def finish(self,verified):
        self.report.update(state='recorded' if verified else 'interrupted',
                           original_training_execution_verified=bool(verified))
        self.save_report()


def observation_fixture(identifier,source_run,first_control):
    """Numerical preflight only: original PPO on saved native observations.

    Sampled actions do not drive these recorded states, so this is deliberately
    excluded from on-policy training evidence and from native export approval.
    """
    import json
    import sys
    import re
    import torch
    import mujoco
    from .storage import DATA,ROOT,read_json
    from .decplm_checkpoint import ENV_FIELDS
    from .decplm_rsl import MuJoCoVectorEnv,OriginalRslVecEnv
    from .decplm_train import original_runner_config,cpu_checkpoint
    if any(not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',s) for s in (identifier,source_run)):
        raise ValueError('Invalid fixture or source run')
    root=DATA/'decplm';source=root/'rollouts'/source_run/'boundaries'
    files=[source/f'control-{i}.npz' for i in range(first_control,first_control+25)]
    if not all(p.is_file() for p in files):raise ValueError('Require 25 actual consecutive saved native states')
    directory=root/'learner-fixtures'/identifier;directory.mkdir(parents=True,exist_ok=False)
    report={'id':identifier,'source_run':source_run,'physics_backend':'saved-native-observation-fixture',
            'task_success':False,'training_execution_verified':False,'state':'running',
            'scope':'Off-policy numerical fixture from saved NPU observations; sampled actions do not cause the recorded states. No actual learner/NPU training success credit.',
            'sources':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    path=directory/'status.json';write_json(path,report)
    project=ROOT/'Decentralized-Pinch-Lift-Move'
    sys.path[:0]=[str(project/'drail_learning/rsl_rl_drail'),str(project/'drail_learning/rsl_rl_demarl')]
    from rsl_rl_demarl.runners import OnPolicyRunner
    from decplm_mujoco.paths import HIGH_CHECKPOINT
    torch.set_num_threads(1);torch.manual_seed(42)
    reference=MuJoCoVectorEnv(num_envs=1,seed=42,training=False,low_noise=False,command=(0,0,0,.2))
    try:
        reference.model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
        reference.data=[mujoco.MjData(reference.model)]
        def restore(file):
            with np.load(file,allow_pickle=False) as archive:
                metadata=json.loads(archive['metadata'].tobytes())
                if metadata['source_run']!=source_run:raise ValueError('Native source run changed')
                for key in ENV_FIELDS:getattr(reference,key)[:]=archive['env.'+key]
                for key in ('qpos','qvel','ctrl'):getattr(reference.data[0],key)[:]=archive['physics.'+key]
                for history,key in ((reference.contact_history[0],'history.contact'),
                                    (reference.self_collision_history[0],'history.self_collision')):
                    history.clear();history.extend(row.copy() for row in archive[key])
            # Geometry query for offline observations only; no physical integration.
            mujoco.mj_kinematics(reference.model,reference.data[0])
            mujoco.mj_comPos(reference.model,reference.data[0])
            mujoco.mj_comVel(reference.model,reference.data[0])
            return metadata
        restore(files[0]);adapter=OriginalRslVecEnv(env=reference)
        runner=OnPolicyRunner(adapter,original_runner_config(),log_dir=None,device='cpu')
        runner.load(str(cpu_checkpoint(HIGH_CHECKPOINT,directory/'checkpoint-input-cpu.pt')),load_optimizer=True,strict=True)
        algorithm=runner.alg
        with torch.no_grad():
            for file in files[:-1]:
                metadata=restore(file);observation,extras=adapter.get_observations()
                algorithm.act(observation,extras['observations']['critic'])
                reward=torch.tensor(metadata['last']['reward'],dtype=torch.float32).reshape(2)
                algorithm.process_env_step(reward,torch.zeros(2,dtype=torch.bool),{})
            restore(files[-1]);_,extras=adapter.get_observations()
            algorithm.compute_returns(extras['observations']['critic'])
        capture=LearnerCapture(algorithm,directory/'learner-capture')
        original_step=algorithm.optimizer.step
        def observed_step(*args,**kwargs):
            values=capture.before_step();result=original_step(*args,**kwargs);capture.after_step(values);return result
        algorithm.optimizer.step=observed_step
        losses=algorithm.update()
        if len(capture.report['cases'])!=20:raise AssertionError('Original 5 epochs x4 mini-batches did not execute')
        capture.finish(True)
        report.update(state='recorded',original_ppo_updates=20,mean_losses=losses,updated_at=now())
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        write_json(path,report);reference.close()
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--id',required=True)
    parser.add_argument('--source-run',required=True);parser.add_argument('--first-control',type=int,default=297)
    args=parser.parse_args();observation_fixture(args.id,args.source_run,args.first_control)
