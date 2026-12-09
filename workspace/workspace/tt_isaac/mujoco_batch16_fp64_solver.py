"""FP64 compact Newton with the existing original-row full fallback."""
import numpy as np
from .mujoco_batch16_contact_solver import BaseSolver
from .mujoco_batch16_fallback_runtime import MixedBatchSolver as PreviousMixed
from .mujoco_newton_fp64_adapter import FP64Iteration

class BatchContactSolver(BaseSolver):
 def __init__(self,device,utils,metadata):
  super().__init__(device,utils,metadata);self.iteration=FP64Iteration(device,utils);self.search=self.iteration;self.programs=[self.constraints,self.iteration]
 def prepare(self,values,core):
  args=self.arguments(values);friction=self.material.gather();self.constraints.prepare_trace(args,self.device)
  self.iteration.prepare([*core,friction,*self.constraints.output_slots]);self.material.expand(self.iteration.output_slots[1]);self.flag(self.contacts.status);self.flag(self.material.status)
 def solve(self,values,core,observer=None):
  args=self.arguments(values);self.check(self.contacts.status);friction=self.material.gather();self.check(self.material.status);constraints=self.constraints(args)
  self.iteration.setup([*core,friction,*constraints]);counts=np.zeros(16,np.int32);old_done=np.zeros(16,np.uint32)
  for iteration in range(50):
   out=self.iteration();done=np.asarray(self.utils.get_control_flags(out[3]),dtype=np.uint32);counts+=old_done==0;assert np.all(done>=old_done);old_done=done
   if observer is not None:observer(out,done)
   if done.all():break
  else:raise RuntimeError('Original 50 Newton iterations exceeded')
  force=self.material.expand(out[1]);self.check(self.material.status);return out,force,constraints,counts

class MixedBatchSolver(PreviousMixed):
 def __init__(self,device,utils,metadata):
  super().__init__(device,utils,metadata);self.compact=BatchContactSolver(device,utils,metadata);self.programs=[*self.compact.programs,self.full_constraints,self.full_newton]
