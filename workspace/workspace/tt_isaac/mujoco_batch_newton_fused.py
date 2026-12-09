"""One tracked device trace per original Newton iteration, including state carry."""
import numpy as np
from .mujoco_batch_contact_solver_v2 import BatchContactSolver as PreviousSolver
from .mujoco_batch_fallback_runtime_v3 import MixedBatchSolver as PreviousMixed


class FusedIteration:
    def __init__(self,linear,direction,search,device):
        self.linear,self.direction,self.search,self.device=linear,direction,search,device
        self.tt=linear.ttnn;self.trace=None;self.replays=0;self.captures=0

    def setup(self,inputs,zero):
        for source,target in zip([inputs[i] for i in (0,1,2,4,5,6,7)],self.linear.input_slots,strict=True):self.linear.copy_into(source,target)
        for source,target in zip([*inputs,*zero],self.search.input_slots[1:],strict=True):self.search.copy_into(source,target)

    def run(self):
        self.linear._run_into_slots()
        direction=self.direction(*self.linear.output_slots)
        self.search.copy_into(direction,self.search.input_slots[0]);self.search._run_into_slots()
        out=self.search.output_slots
        self.linear.copy_into(out[0],self.linear.input_slots[0])
        self.search.copy_into(out[0],self.search.input_slots[1])
        for source,target in zip(out[1:],self.search.input_slots[9:],strict=True):self.search.copy_into(source,target)

    def capture(self):
        self.tt.synchronize_device(self.device);trace=self.tt.begin_trace_capture(self.device,cq_id=0)
        try:self.run()
        finally:self.tt.end_trace_capture(self.device,trace,cq_id=0)
        self.trace=trace;self.captures+=1

    def __call__(self):
        if self.trace is None:self.run()
        else:
            self.tt.synchronize_device(self.device);self.tt.execute_trace(self.device,self.trace,cq_id=0,blocking=True);self.replays+=1
        return self.search.output_slots


class BatchContactSolver(PreviousSolver):
    def __init__(self,device,utils,metadata):
        super().__init__(device,utils,metadata)
        self.iteration=FusedIteration(self.linear,self.direction,self.search,device)
        self.programs=[self.constraints,self.iteration]

    def prepare(self,values,core):
        super().prepare(values,core)
        self.iteration.run()

    def solve(self,values,core,observer=None):
        args=self.arguments(values);self.check(self.contacts.status)
        friction=self.material.gather();self.check(self.material.status)
        constraints=self.constraints(args);inputs=[*core,friction,*constraints];self.iteration.setup(inputs,self.zero)
        counts=np.zeros(4,np.int32);old_done=np.zeros(4,np.uint32)
        for iteration in range(50):
            out=self.iteration();done=np.asarray(self.utils.get_control_flags(out[3]),dtype=np.uint32);counts+=old_done==0;old_done=done
            if observer is not None:observer(out,done)
            if done.all():break
        else:raise RuntimeError('Original 50 Newton iterations exceeded')
        force=self.material.expand(out[1]);self.check(self.material.status)
        return out,force,constraints,counts


class MixedBatchSolver(PreviousMixed):
    def __init__(self,device,utils,metadata):
        super().__init__(device,utils,metadata)
        self.compact=BatchContactSolver(device,utils,metadata)
        self.programs=[*self.compact.programs,self.full_constraints,self.full_newton]
