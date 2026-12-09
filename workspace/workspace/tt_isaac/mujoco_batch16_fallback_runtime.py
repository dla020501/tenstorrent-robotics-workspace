"""Per-environment device full fallback alongside the compact batch solver."""
import numpy as np
from .storage import DATA,read_json
from .decplm_world import Program
from .mujoco_batch16_contact_solver import BatchContactSolver


class MixedBatchSolver:
    def __init__(self,device,utils,metadata):
        import torch,ttnn
        self.tt=ttnn;self.device=device;self.utils=utils
        self.compact=BatchContactSolver(device,utils,metadata)
        root=DATA/'decplm/mujoco-adaptive/allrows-solver-device-v1'
        self.full_constraints=Program(root/'constraints/codegen/graph_0',utils)
        self.full_newton=Program(root/'newton/codegen/graph_0',utils)
        self.friction=ttnn.from_torch(torch.from_numpy(metadata['friction'].copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.outputs=[ttnn.from_torch(torch.zeros(shape,dtype=torch.uint32 if i==3 else torch.float32),dtype=ttnn.uint32 if i==3 else ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for i,shape in enumerate(((16,54),(16,37521),(16,54),(16,),(16,),(16,)))]
        self.control=ttnn.from_torch(torch.zeros(16,dtype=torch.uint32),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.programs=[*self.compact.programs,self.full_constraints,self.full_newton]
    def row(self,value,env,keep=False):
        shape=tuple(value.shape);result=self.tt.slice(value,[env,*([0]*(len(shape)-1))],[env+1,*shape[1:]],[1]*len(shape))
        return result if keep else self.tt.reshape(result,shape[1:])
    def duplicate_safe(self,values,mask,targets=None):
        if not any(mask):return values
        safe=next(i for i,v in enumerate(mask) if not v)
        if targets is None:return [self.tt.concat([self.row(v,safe if mask[i] else i,True) for i in range(16)],dim=0) for v in values]
        for value,target in zip(values,targets,strict=True):
            temporary=self.tt.concat([self.row(value,safe if mask[i] else i,True) for i in range(16)],dim=0)
            self.tt.copy(temporary,target);del temporary
        return targets
    def stage_lane(self,values,env,targets):
        for value,target in zip(values,targets,strict=True):
            temporary=self.row(value,env);Program.copy_into(self.full_constraints,temporary,target);del temporary
        return targets
    def flag_column(self,status,column,capacity=False):
        tt=self.tt;value=tt.slice(status,[0,column],[16,column+1],[1,1])
        if capacity:value=tt.typecast(tt.gt(tt.typecast(value,tt.float32),64.),tt.uint32)
        tt.copy(tt.reshape(value,(16,)),self.control)
        return self.control
    def routing(self,values,force_full=None):
        self.compact.contacts(*values[4:]);status=self.compact.contacts.selection_status
        invalid=self.utils.get_control_flags(self.flag_column(status,2))
        if any(invalid):raise FloatingPointError('Nonfinite full contact distances')
        mask=self.utils.get_control_flags(self.flag_column(status,1,True))
        geometry=self.utils.get_control_flags(self.flag_column(self.compact.contacts.status,0))
        if any(bad and not overflow for bad,overflow in zip(geometry,mask,strict=True)):raise FloatingPointError('Invalid selected contact geometry')
        if force_full is not None:
            if len(force_full)!=16 or any(v not in (0,1,False,True) for v in force_full):raise ValueError('Sixteen binary explicit full-path flags required')
            mask=[bool(a or b) for a,b in zip(mask,force_full,strict=True)]
        return mask
    def prepare(self,values,core):
        self.compact.prepare(values,core)
        self.route_values=[self.tt.clone(v) for v in values];self.route_core=[self.tt.clone(v) for v in core]
        self.full_core=[self.tt.clone(self.row(v,0)) for v in core]
        self.full_constraints.prepare_trace([self.row(v,0) for v in values],self.device)
        self.full_newton.prepare_trace([*[self.row(v,0) for v in core],self.friction,*self.full_constraints.output_slots],self.device)
        for column,capacity in ((2,False),(1,True),(0,False)):self.flag_column(self.compact.contacts.selection_status,column,capacity)
        # Prime each source lane and destination slice; concat shapes are mask independent.
        for mask in ([i!=safe for i in range(16)] for safe in range(16)):
            self.duplicate_safe(values,mask,self.route_values);self.duplicate_safe(core,mask,self.route_core)
        for env in range(16):
            self.stage_lane(values,env,self.full_constraints.input_slots);self.stage_lane(core,env,self.full_core)
            for value in [*values,*core]:self.row(value,env)
            for index,target in enumerate(self.outputs):
                value=self.full_newton.output_slots[index]
                merged=self.tt.concat([self.tt.reshape(value,(1,*tuple(value.shape))) if i==env else self.row(target,i,True) for i in range(16)],dim=0)
                self.tt.copy(merged,target);del merged
        self.tt.synchronize_device(self.device)
    def capture(self):
        for p in self.programs:p.capture()
    def solve(self,values,core,force_full=None):
        mask=self.routing(values,force_full);counts=np.zeros(16,np.int32)
        if not all(mask):
            packed_values=self.duplicate_safe(values,mask,self.route_values);packed_core=self.duplicate_safe(core,mask,self.route_core)
            out,force,_,counts=self.compact.solve(packed_values,packed_core)
            for source,target in zip([out[0],force,*out[2:]],self.outputs,strict=True):self.tt.copy(source,target)
        for env,full in enumerate(mask):
            if not full:continue
            constraints=self.full_constraints(self.stage_lane(values,env,self.full_constraints.input_slots))
            args=[*self.stage_lane(core,env,self.full_core),self.friction,*constraints]
            for iteration in range(50):
                out=self.full_newton(args);args[0]=out[0]
                if self.utils.get_scalar_from_tensor(out[3]):break
            else:raise RuntimeError('Original full Newton exceeded 50 iterations')
            counts[env]=iteration+1
            for source,target in zip(out,self.outputs,strict=True):
                merged=self.tt.concat([self.tt.reshape(source,(1,*tuple(source.shape))) if i==env else self.row(target,i,True) for i in range(16)],dim=0)
                self.tt.copy(merged,target);del merged
        return self.outputs,mask,counts
