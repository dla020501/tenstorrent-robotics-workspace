"""Full fused-broadphase world using device-gathered selected constraints."""
import numpy as np
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .decplm_world import Program
from .generated_runtime import device_only
from .mujoco_broadphase_fused_world import MujocoBroadphaseWorld,require as previous_require
from .mujoco_preconstraint_selector_v2 import DeviceContactSelector
from .mujoco_preconstraint_material import SelectedContactMaterial
from .mujoco_preconstraint_gather_runtime_v2 import DeviceSelectedContactInputs
from .mujoco_newton_split_runtime import SplitNewtonProgram


def require():
    previous_require()
    folder=DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1'
    audit=read_json(folder/'pipeline-audit.json',{})
    if not audit.get('passed') or len(audit.get('cases',[]))!=33 or audit.get('trace_replays')!=33 or not closed(audit.get('sources_sha256')):
        raise ValueError('Complete current physical selected-input pipeline audit required')


class SelectedSystem:
    def __init__(self,world,original):self.world,self.original=world,original
    def __getattr__(self,key):return getattr(self.original,key)
    def constraints(self,world,active):
        if set(active)-set(self.contract['groups']):raise ValueError('Unsupported active constraint group')
        if world.force_original_newton:return self.original.constraints(world,active)
        _,_,flag=world.selector.select(world.get('contact.dist'));world.program_calls+=1
        if world.utils.get_scalar_from_tensor(flag):
            world.pre_fallbacks+=1;return self.original.constraints(world,active)
        args=world.selected_arguments()
        if world.utils.get_scalar_from_tensor(world.gather_flag):raise FloatingPointError('Invalid selected contact geometry')
        world.pre_selected=True
        return world.pre_constraints(args)


class MujocoGatherWorld(MujocoBroadphaseWorld):
    def __init__(self):
        require();super().__init__()

    def selected_arguments(self):
        contacts=self.contact_gather(*[self.get('contact.'+k) for k in ('dist','pos','frame')],self.selector.indices,self.selector.status)
        tt=self.ttnn
        tt.copy(tt.reshape(tt.slice(self.contact_gather.status,[0,0],[1,1],[1,1]),()),self.gather_flag)
        return [*[self.get(k) for k in ('qpos','qvel','subtree_com','cdof')],*contacts,self.selector.count]

    def capture_programs(self):
        if not self.pre_prepared:
            folder=DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1'
            with np.load(folder/'metadata.npz') as a:metadata={k:a[k].copy() for k in a.files}
            self.selector=DeviceContactSelector(self.device,self.utils,metadata['includemargin'])
            self.contact_gather=DeviceSelectedContactInputs(self.device,self.utils,metadata)
            self.gather_flag=self.ttnn.from_torch(self.torch.zeros((),dtype=self.torch.uint32),dtype=self.ttnn.uint32,layout=self.ttnn.ROW_MAJOR_LAYOUT,device=self.device)
            self.material=SelectedContactMaterial(self.device,self.utils,self.selector,self.full_compact.friction)
            self.pre_constraints=Program(folder/'constraints/codegen/graph_0',self.utils)
            self.pre_solver=SplitNewtonProgram(self.device,self.utils)
            with device_only(self.utils):
                self.selector.select(self.get('contact.dist'));self.material.gather()
                self.pre_constraints.prepare_trace(self.selected_arguments(),self.device)
                self.pre_solver.prepare_trace([self.get('qacc_smooth'),self.get('qM'),self.get('qfrc_smooth'),self.get('qacc_smooth'),self.material.friction,*self.pre_constraints.output_slots],self.device)
                self.material.expand(self.pre_solver.output_slots[1])
            self.trace_programs.extend([self.pre_constraints,*self.pre_solver.programs])
            self.full_compact=SelectedSystem(self,self.full_compact);self.pre_prepared=True
        return super().capture_programs()

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['selected_contact_gather']=dict(capacity=64,original_contacts=12495,physics_cpu_fallback=False,trace_replays=self.pre_constraints.replays,invalid_geometry_rejected=True)
        return result
