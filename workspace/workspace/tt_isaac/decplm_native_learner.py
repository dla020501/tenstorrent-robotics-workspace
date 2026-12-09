"""Original PPO storage/order/schedule with a validated native gradient/Adam backend.

The original runner, rollout storage, GAE and sampling remain on CPU. This adapter
replaces only tensor loss/backpropagation/clipping/Adam; it needs actual native
kernel and connected training verification before earning execution credit.
"""
from contextlib import ExitStack
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .jax_ppo import BATCH_FIELDS,POLICY,flatten
from .storage import read_json,write_json,now


def validate_algorithm(algorithm):
    import torch
    if (algorithm.policy.is_recurrent or algorithm.rnd or algorithm.symmetry or algorithm.has_teacher
        or algorithm.has_auxiliary or algorithm.is_multi_gpu or len(algorithm.optimizer.param_groups)!=1):
        raise ValueError('Native learner currently covers original single-device feed-forward PPO without auxiliary objectives')
    group=algorithm.optimizer.param_groups[0]
    parameters=list(algorithm.policy.parameters())
    if (type(algorithm.optimizer) is not torch.optim.Adam or group.get('amsgrad')
        or group.get('weight_decay',0)!=0 or not all(p.requires_grad for p in parameters)
        or [id(p) for p in parameters]!=[id(p) for p in group['params']]):
        raise ValueError('Native learner requires the released Adam variant and complete parameter order')


def consume_original_action_noise(actions):
    """Keep the discarded policy.act sample's exact CPU RNG consumption."""
    import torch
    with torch.no_grad():torch.normal(torch.zeros_like(actions),torch.ones_like(actions))


class PPOUpdateLoop:
    def __init__(self,algorithm,engine,on_step=None):
        validate_algorithm(algorithm)
        self.algorithm=algorithm;self.engine=engine;self.on_step=on_step;self.updates=0

    def update(self):
        algorithm=self.algorithm;engine=self.engine
        total=np.zeros(3,dtype='float64');count=0
        with engine.autograd_guard():
            engine.begin_update()
            try:
                for batch in algorithm.storage.mini_batch_generator(algorithm.num_mini_batches,algorithm.num_learning_epochs):
                    consume_original_action_noise(batch[2])
                    values={name:value.detach().cpu().numpy().copy() for name,value in zip(BATCH_FIELDS,batch)}
                    metrics=np.asarray(engine.gradient(values)).reshape(-1)
                    if metrics.shape!=(6,) or not np.isfinite(metrics).all():
                        raise FloatingPointError('Native learner loss/gradient metrics are invalid')
                    if algorithm.desired_kl is not None and algorithm.schedule=='adaptive':
                        kl=float(metrics[4])
                        if kl>2*algorithm.desired_kl:algorithm.learning_rate=max(1e-5,algorithm.learning_rate/1.5)
                        elif kl>0 and kl<algorithm.desired_kl/2:algorithm.learning_rate=min(1e-2,algorithm.learning_rate*1.5)
                    algorithm.optimizer.param_groups[0]['lr']=algorithm.learning_rate
                    engine.adam(algorithm.learning_rate)
                    algorithm._update_count+=1;self.updates+=1;count+=1;total+=metrics[1:4]
                    if self.on_step is not None:self.on_step()
                if count!=algorithm.num_mini_batches*algorithm.num_learning_epochs:
                    raise AssertionError('Original PPO generator update count changed')
                engine.finish_update()
            except BaseException:
                engine.abort_update();raise
        algorithm.storage.clear()
        return dict(zip(('value_function','surrogate','entropy'),(total/count).tolist()))


class NativePPOEngine:
    def __init__(self,algorithm,world,directory,record_directory):
        import torch
        from .decplm_ppo import checked_source
        from .decplm_world import Program
        validate_algorithm(algorithm)
        self.algorithm=algorithm;self.world=world;self.directory=Path(directory)
        self.capture,reference=checked_source(self.directory)
        self.contract=read_json(self.directory/'contract.json',{})
        gate=read_json(self.directory/'native.json',{})
        if not (gate.get('passed') and gate.get('split_update_passed') and gate.get('policy')==POLICY
                and gate.get('source_is_native_training') and gate.get('learner_cpu_fallback') is False
                and gate.get('graphs_sha256')==self.contract.get('graphs_sha256')):
            raise ValueError('Native learner requires actual original-training combined and split gradient/Adam gates')
        self.layout=reference['layout'];self.parameters=list(algorithm.policy.named_parameters())
        if [(n,list(p.shape)) for n,p in self.parameters]!=[(r['name'],r['shape']) for r in self.layout]:
            raise ValueError('Original parameter layout changed')
        group=algorithm.optimizer.param_groups[0]
        current={name:getattr(algorithm,name) for name in ('clip_param','entropy_coef','value_loss_coef',
            'max_grad_norm','use_clipped_value_loss','normalize_advantage_per_mini_batch')}
        if any(current[k]!=self.capture[k] for k in current) or list(group['betas'])!=self.capture['betas'] or group['eps']!=self.capture['epsilon']:
            raise ValueError('Native PPO loss/Adam configuration changed')
        if algorithm.policy.noise_std_type!='scalar' or algorithm.policy.bound_scale:
            raise ValueError('Original policy distribution changed')
        self.tt=world.ttnn;self.steps=0;self.kernel_host_reads=0;self.physics_trace_recaptures=0
        self.physics_state_audits=0
        self.programs={};self.state=[];self.pending_gradient=None
        self.record_directory=Path(record_directory);self.record_directory.mkdir(exist_ok=False)
        self.records={'state':'recording','source_run':self.record_directory.parent.name,
                      'policy':POLICY,'learner_backend':'native-ttnn','learner_cpu_fallback':False,
                      'config':self.capture,'layout':self.layout,'cases':[],
                      'graphs_sha256':gate['graphs_sha256'],'started_at':now(),
                      'scope':'Actual connected native PPO inputs/outputs; independent post-run CPU audit still required'}
        self.save_records()
        # Persistent learner tensors must exist before physics trace scratch is
        # captured. Never disable the allocation tracker to admit these buffers.
        world.release_traces()
        try:
            for name in ('gradient','adam'):
                graph=self.directory/name/'codegen/graph_0'
                if hashlib.sha256((graph/'main.py').read_bytes()).hexdigest()!=gate['graphs_sha256'][name]:
                    raise ValueError('Native learner graph changed: '+name)
                self.programs[name]=Program(graph,world.utils)
            values={};counts=[]
            for name,parameter in self.parameters:
                parameter.grad=None
                values['parameter.'+name]=parameter.detach().cpu().numpy().copy()
                state=algorithm.optimizer.state[parameter]
                counts.append(float(state.get('step',0.)))
                for key in ('exp_avg','exp_avg_sq'):
                    values[key+'.'+name]=(state[key].detach().cpu().numpy().copy() if key in state
                                          else np.zeros(tuple(parameter.shape),dtype='float32'))
            if len(set(counts))!=1:raise ValueError('Original Adam step counters differ')
            self.state=[world.upload(flatten(values,self.layout,p)) for p in ('parameter.','exp_avg.','exp_avg_sq.')]
            self.state.append(world.upload(np.asarray(counts[0],dtype='float32')))
        finally:
            if world.tracing:world.capture_programs();self.physics_trace_recaptures+=1

    def autograd_guard(self):
        import torch
        stack=ExitStack()
        def forbidden(*args,**kwargs):raise RuntimeError('Torch CPU backpropagation attempted in native learner update')
        stack.enter_context(patch.object(torch.Tensor,'backward',forbidden))
        stack.enter_context(patch.object(torch.autograd,'grad',forbidden))
        return stack

    def begin_update(self):
        self.physics_before=self.world.read(('time','qpos','qvel'))
        self.physics_steps_before=self.world.steps
        self.world.release_traces()

    def gradient(self,batch):
        from .generated_runtime import device_only
        values=[np.asarray(batch[name],dtype='float32') for name in BATCH_FIELDS]
        expected=self.contract['program_inputs']['gradient'][1:]
        if [list(x.shape) for x in values]!=[r['shape'] for r in expected]:
            raise ValueError('Original PPO mini-batch shape needs native re-export')
        self.record_inputs=[self.tt.to_torch(x).numpy().copy().reshape(-1) for x in self.state[:3]]
        self.record_inputs.append(np.asarray(float(self.tt.to_torch(self.state[3]).reshape(-1)[0]),dtype='float32'))
        self.record_batch=values
        uploaded=[self.world.upload(x) for x in values]
        with device_only(self.world.utils) as reads:
            self.pending_gradient,metrics=self.programs['gradient']([self.state[0],*uploaded])
        self.kernel_host_reads+=len(reads)
        self.pending_metrics=self.tt.to_torch(metrics).numpy().copy().reshape(-1)
        return self.pending_metrics.copy()

    def adam(self,learning_rate):
        from .generated_runtime import device_only
        rate=self.world.upload(np.asarray(learning_rate,dtype='float32'))
        with device_only(self.world.utils) as reads:
            self.state=self.programs['adam']([*self.state,rate,self.pending_gradient])
        self.kernel_host_reads+=len(reads);self.steps+=1
        inputs=[*self.record_inputs,np.asarray(learning_rate,dtype='float32'),*self.record_batch]
        outputs=[self.tt.to_torch(x).numpy().copy() for x in [*self.state,self.pending_gradient]]
        outputs=[x.reshape(-1) if i!=3 else np.asarray(float(x.reshape(-1)[0]),dtype='float32')
                 for i,x in enumerate(outputs)]
        outputs.append(self.pending_metrics)
        path=self.record_directory/f'update-{self.steps:04d}.npz'
        np.savez_compressed(path,**{f'input.{i}':v for i,v in enumerate(inputs)},
                           **{f'output.{i}':v for i,v in enumerate(outputs)})
        self.records['cases'].append({'update':self.steps,'file':path.name,
                                      'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        self.save_records();self.pending_gradient=None;self.record_inputs=None;self.record_batch=None

    def finish_update(self):
        import torch
        vector,first,second,count=[self.tt.to_torch(x).numpy().copy() for x in self.state]
        vector=vector.reshape(-1);first=first.reshape(-1);second=second.reshape(-1)
        if not all(np.isfinite(x).all() for x in (vector,first,second,count)):
            raise FloatingPointError('Nonfinite native learner weights or Adam state')
        with torch.no_grad():
            for (name,parameter),record in zip(self.parameters,self.layout):
                start,stop=record['start'],record['stop'];shape=record['shape']
                parameter.copy_(torch.from_numpy(vector[start:stop].copy().reshape(shape)))
                state=self.algorithm.optimizer.state[parameter]
                for key,values in [('exp_avg',first),('exp_avg_sq',second)]:
                    state[key]=torch.from_numpy(values[start:stop].copy().reshape(shape))
                state['step']=torch.tensor(float(count.reshape(-1)[0]),dtype=torch.float32)
        # The next rollout can use native physics traces around all live learner
        # buffers. Only scalar metrics and explicit CPU model/checkpoint mirrors
        # leave the device; no CPU gradient or optimizer math occurs here.
        self.tt.synchronize_device(self.world.device)
        if self.world.tracing:self.world.capture_programs();self.physics_trace_recaptures+=1
        after=self.world.read(('time','qpos','qvel'))
        if self.world.steps!=self.physics_steps_before or any(not np.array_equal(after[k],v) for k,v in self.physics_before.items()):
            raise RuntimeError('Learner update or trace recapture changed the physical state')
        self.physics_state_audits+=1

    def abort_update(self):
        self.pending_gradient=None

    def save_records(self):
        write_json(self.record_directory/'capture.json',{**self.records,'updated_at':now()})

    def metadata(self):
        return {'policy':POLICY,'updates':self.steps,'learner_backend':'native-ttnn',
                'learner_cpu_fallback':False,'kernel_host_tensor_reads':self.kernel_host_reads,
                'torch_autograd_blocked_during_update':True,
                'physics_trace_recaptures':self.physics_trace_recaptures,
                'unchanged_physics_state_audits':self.physics_state_audits,
                'graphs_sha256':self.contract['graphs_sha256'],
                'cpu_components':['rollout sampling','storage/GAE','adaptive learning rate','model/checkpoint mirrors'],
                'connected_native_execution_verified':False}

    def close(self):
        self.records['state']='recorded';self.save_records()
        self.world.release_traces();self.pending_gradient=None;self.state=[];self.programs={}
