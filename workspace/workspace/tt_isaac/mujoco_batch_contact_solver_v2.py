"""Live device batch selection, constraints, Newton and full force restoration.

Unsupported contact sets raise before the compact solver; complete fallback
and whole-world integration are not claimed by this component.
"""
import numpy as np
from .storage import DATA,read_json
from .decplm_world import Program
from .mujoco_batch_contacts_runtime import DeviceBatchContacts
from .mujoco_batch_material_runtime_v2 import DeviceBatchMaterial
from .mujoco_batch_newton_direction_runtime import DeviceBatchNewtonDirection


class BatchContactSolver:
    def __init__(self,device,utils,metadata):
        import torch,ttnn
        self.device,self.utils,self.tt=device,utils,ttnn
        self.contacts=DeviceBatchContacts(device,utils,metadata,4)
        self.material=DeviceBatchMaterial(device,utils,self.contacts,metadata['friction'])
        root=DATA/'decplm/mujoco-adaptive'
        self.constraints=Program(root/'batch-constraints-v2/constraints/codegen/graph_0',utils)
        self.linear=Program(root/'batch-newton-v1/linear/codegen/graph_0',utils)
        self.search=Program(root/'batch-newton-v1/search/codegen/graph_0',utils)
        self.direction=DeviceBatchNewtonDirection(device,utils,4)
        def zeros(shape,dtype=ttnn.float32):return ttnn.from_torch(torch.zeros(shape,dtype=torch.uint32 if dtype==ttnn.uint32 else torch.float32),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.zero=[zeros(shape,ttnn.uint32 if i==2 else ttnn.float32) for i,shape in enumerate(((4,228),(4,54),(4,),(4,),(4,)))]
        self.flags=zeros((4,),ttnn.uint32);self.programs=[self.constraints,self.linear,self.search]
    def flag(self,status):
        tt=self.tt;tt.copy(tt.reshape(tt.slice(status,[0,0],[4,1],[1,1]),(4,)),self.flags)
        return self.flags
    def check(self,status):
        flags=self.utils.get_control_flags(self.flag(status))
        if any(flags):raise ValueError('Original full fallback required for environments '+str([i for i,v in enumerate(flags) if v]))
    def arguments(self,values):return [*values[:4],*self.contacts(*values[4:]),self.contacts.count]
    def prepare(self,values,core):
        args=self.arguments(values);friction=self.material.gather()
        self.constraints.prepare_trace(args,self.device)
        inputs=[*core,friction,*self.constraints.output_slots]
        self.linear.prepare_trace([inputs[i] for i in (0,1,2,4,5,6,7)],self.device)
        direction=self.direction(*self.linear.output_slots)
        self.search.prepare_trace([direction,*inputs,*self.zero],self.device)
        self.material.expand(self.search.output_slots[1])
        self.flag(self.contacts.status);self.flag(self.material.status)
    def capture(self):
        for program in self.programs:program.capture()
    def solve(self,values,core,observer=None):
        args=self.arguments(values);self.check(self.contacts.status)
        friction=self.material.gather();self.check(self.material.status)
        constraints=self.constraints(args);inputs=[*core,friction,*constraints];previous=self.zero
        counts=np.zeros(4,np.int32);old_done=np.zeros(4,np.uint32)
        for iteration in range(50):
            matrix,gradient=self.linear([inputs[i] for i in (0,1,2,4,5,6,7)])
            direction=self.direction(matrix,gradient);out=self.search([direction,*inputs,*previous])
            inputs[0]=out[0];previous=list(out[1:])
            done=np.asarray(self.utils.get_control_flags(out[3]),dtype=np.uint32)
            counts+=old_done==0;old_done=done
            if observer is not None:observer(out,done)
            if done.all():break
        else:raise RuntimeError('Original 50 Newton iterations exceeded')
        force=self.material.expand(out[1]);self.check(self.material.status)
        return out,force,constraints,counts
