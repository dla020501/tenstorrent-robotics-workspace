"""Trace preparation plus persistent staging for all live cross-graph fields."""
import numpy as np
from .mujoco_batch_world_trace import BatchWorld as PreviousWorld


class StagedOutputs:
    def __init__(self,function,slots,tt,single=False):self.function,self.slots,self.tt,self.single=function,slots,tt,single
    def __call__(self,*args):
        temporary=self.function(*args);values=[temporary] if self.single else temporary
        for source,target in zip(values,self.slots,strict=True):self.tt.copy(source,target)
        return self.slots[0] if self.single else self.slots


class BatchWorld(PreviousWorld):
    def __init__(self,device,utils,initial,parameters):
        super().__init__(device,utils,initial,parameters)
        d=self.dynamics;tt=d.tt
        velocity=d.upload(np.zeros((4,54),dtype='float32'))
        d.read_velocity=StagedOutputs(d.read_velocity,[velocity],tt,True)
        slots=[d.upload(np.zeros((4,n),dtype='float32')) for n in (36,54)]
        d.actuation=StagedOutputs(d.actuation,slots,tt)
        self.implicit=StagedOutputs(self.implicit,[d.upload(np.zeros((4,54),dtype='float32'))],tt,True)
