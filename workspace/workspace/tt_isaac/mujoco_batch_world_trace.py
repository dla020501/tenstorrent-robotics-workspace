"""Persistent original batch graph slots with allocation-tracked trace replay."""
from .mujoco_batch_world_v2 import BatchWorld as EagerWorld


class BatchWorld(EagerWorld):
    def __init__(self,device,utils,initial,parameters):
        super().__init__(device,utils,initial,parameters)
        self.device=device;self.initial=initial.copy()
        self.traced_programs=[p for name,p in self.dynamics.programs.items() if name!='fwd_actuation']+self.solver.programs

    def prepare(self,inputs):
        self.compute(inputs)
        for info in self.dynamics.contract['stages']:
            name=info['name']
            if name in ('kinematics','fwd_actuation'):continue
            args=[self.dynamics.parameters[i['parameter']] if 'parameter' in i else self.dynamics.state[i['data_leaf']] for i in info['inputs']]
            self.dynamics.programs[name].prepare_trace(args,self.device)
        del args
        self.compute(inputs)
        # Prime every provider shape and every assembly signature before captures.
        for provider in self.collision.providers.values():provider(self.fields['geom_xpos'],self.fields['geom_xmat'])
        active=[i for i,g in enumerate(self.collision.groups) if g['id'] in self.collision.providers]
        self.collision.assemble(active)
        self.solver.prepare(self.values,self.core)
        acceleration=self.implicit(self.fields['qM'],self.fields['actuator_moment'],self.fields['qfrc_smooth'],self.solver.outputs[2])
        self.integrator(acceleration);del acceleration
        self.integrator.reset(self.initial)
        # Temporary slices/converted inputs must not survive into capture scratch.
        self.dynamics.state={};self.fields={};self.values=[];self.core=[];self.contacts=[]
        for p in self.traced_programs:p.capture()
