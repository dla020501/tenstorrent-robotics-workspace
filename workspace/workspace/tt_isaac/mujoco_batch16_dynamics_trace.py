"""Tracked six-stage batch16 dynamics with stable velocity/actuation outputs."""
import numpy as np
from .mujoco_batch16_dynamics_runtime_v2 import BatchDynamics as PreviousDynamics
from .mujoco_batch_world_trace_v2 import StagedOutputs

class BatchDynamics(PreviousDynamics):
    def __init__(self,device,utils,private_state,parameters):
        super().__init__(device,utils,private_state,parameters)
        self.prepared=False
        self.read_velocity=StagedOutputs(self.read_velocity,[self.upload(np.zeros((16,54),dtype='float32'))],self.tt,True)
        self.actuation=StagedOutputs(self.actuation,[self.upload(np.zeros((16,n),dtype='float32')) for n in (36,54)],self.tt)
    def prepare(self,inputs):
        if self.prepared:raise ValueError('Already prepared')
        self(*inputs)
        for info in self.contract['stages']:
            if info.get('device_kernel'):continue
            args=[self.parameters[i['parameter']] if 'parameter' in i else self.state[i['data_leaf']] for i in info['inputs']]
            self.programs[info['name']].prepare_trace(args,self.device)
        del args
        self(*inputs);self.state={}
        for p in self.programs.values():p.capture()
        self.prepared=True
