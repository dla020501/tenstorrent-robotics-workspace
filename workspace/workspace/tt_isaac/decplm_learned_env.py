"""Original full native physical task evaluated with a selected learned actor."""
import os
import numpy as np

from .decplm_env import DecplmNpuEnv
from .decplm_dynamic_policy import resolve_policy
from .decplm_world import Program
from .generated_runtime import device_only
from .storage import DATA


class LearnedPolicyNpuEnv(DecplmNpuEnv):
    def __init__(self,policy_training_run,**kwargs):
        if os.environ.get('TT_ISAAC_GRAPH_TRACE')!='1':
            raise ValueError('Learned actor evaluation requires the validated trace configuration')
        self.learned_program=None;self.learned_calls=0;self.loaded_inference=None
        descriptor,model,parameters,training=resolve_policy(DATA/'decplm',policy_training_run)
        self.policy_override=descriptor;self.policy_training=training
        super().__init__(**kwargs)
        world=self.world;before=world.read(('time','qpos','qvel'));steps=world.steps
        world.release_traces()
        try:
            self.learned_program=Program(DATA/'decplm/dynamic-policy/codegen/graph_0',world.utils)
            observations=self.observations()[0].reshape(2,52).astype('float32')
            inputs=[world.upload(observations),world.upload(parameters)]
            self.learned_program.prepare_trace(inputs,world.device)
            world.trace_programs.append(self.learned_program)
            world.policy_override=dict(descriptor)
            if world.tracing:world.capture_programs()
            actual=world.ttnn.to_torch(self.learned_action(observations)).numpy().copy()
            import torch
            with torch.no_grad():expected=model.actor(torch.from_numpy(observations)).numpy().copy()
            passed=bool(np.allclose(actual,expected,atol=1e-4,rtol=1e-4))
            self.loaded_inference={'passed':passed,'max_error':float(np.max(abs(actual-expected))),
                                   'scope':'Selected learned checkpoint checked once before physical stepping; all runtime upper inference stays on NPU'}
            if not passed:raise ValueError('Selected learned checkpoint does not match native inference')
            after=world.read(('time','qpos','qvel'))
            if world.steps!=steps or any(not np.array_equal(after[k],v) for k,v in before.items()):
                raise RuntimeError('Learned policy attachment changed physical state')
        except BaseException:
            self.close();raise

    def learned_action(self,observations):
        program=self.learned_program
        value=program.host_input(0,np.asarray(observations,dtype='float32'),self.world.torch)
        with device_only(self.world.utils):output=program([value,program.input_slots[1]])[0]
        self.learned_calls+=1
        return output

    def policy_step(self):
        actor,_=self.observations()
        return self.step(self.learned_action(actor.reshape(2,52)))

    def policy_metadata(self):
        program=self.learned_program
        return {'policy_override':dict(self.policy_override),'policy_backend':'native-ttnn',
                'upper_forward_calls':self.learned_calls,'trace_replays':program.replays,
                'loaded_checkpoint_inference':self.loaded_inference,
                'training_learner_backend':self.policy_training.get('learner_backend'),
                'training_physics_configuration':self.policy_training.get('physics_configuration'),
                'physics_state_unchanged_during_attachment':True}

    def close(self):
        if getattr(self,'world',None) is not None and self.learned_program is not None:
            self.world.release_traces();self.learned_program=None
        super().close()
