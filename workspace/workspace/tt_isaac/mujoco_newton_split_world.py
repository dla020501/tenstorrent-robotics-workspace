"""Full CAD world with device contact selection before constraint assembly."""
import numpy as np
from .storage import DATA
from .decplm_world import Program
from .generated_runtime import device_only
from .mujoco_cad_world_v6 import MujocoCADWorld as BaseWorld,require as base_require
from .mujoco_preconstraint_selector_v2 import DeviceContactSelector
from .mujoco_preconstraint_material import SelectedContactMaterial
from .mujoco_newton_split_runtime import SplitNewtonProgram


def require():
    base_require()
    from .mujoco_newton_split_status import status
    if not status(DATA/'decplm/mujoco-adaptive/newton-split-v1')['native_verified']:raise ValueError('Split Newton component audit required')
    from .mujoco_preconstraint_status import pipeline_status
    if not pipeline_status(DATA/'decplm/mujoco-adaptive/preconstraint-pipeline-v1','tt_isaac.mujoco_preconstraint_pipeline_native')['verified']:
        raise ValueError('Complete tracked selector/constraint/Newton/force proof required')


class SelectedSystem:
    def __init__(self,world,original):self.world,self.original=world,original
    def __getattr__(self,key):return getattr(self.original,key)
    def constraints(self,world,active):
        if set(active)-set(self.contract['groups']):raise ValueError('Unsupported active constraint group')
        if world.force_original_newton:return self.original.constraints(world,active)
        mapping,count,flag=world.selector.select(world.get('contact.dist'))
        world.program_calls+=1
        if world.utils.get_scalar_from_tensor(flag):
            world.pre_fallbacks+=1
            return self.original.constraints(world,active)
        world.pre_selected=True
        return world.pre_constraints([*[world.state[i] for i in self.contract['input_leaves']],mapping,count])


class MujocoPreconstraintWorld(BaseWorld):
    def __init__(self):
        require();self.pre_prepared=False;self.force_original_newton=False
        self.pre_selected=False;self.pre_solves=0;self.pre_fallbacks=0;self.last_pre=None
        super().__init__()

    def capture_programs(self):
        if not self.pre_prepared:
            self.selector=DeviceContactSelector(self.device,self.utils,np.zeros(12495,np.float32))
            self.material=SelectedContactMaterial(self.device,self.utils,self.selector,self.full_compact.friction)
            self.pre_constraints=Program(DATA/'decplm/mujoco-adaptive/preconstraint-v1/constraints/codegen/graph_0',self.utils)
            self.pre_solver=SplitNewtonProgram(self.device,self.utils)
            with device_only(self.utils):
                mapping,count,flag=self.selector.select(self.get('contact.dist'))
                self.material.gather()
                self.pre_constraints.prepare_trace([*[self.state[i] for i in self.full_compact.contract['input_leaves']],mapping,count],self.device)
                self.pre_solver.prepare_trace([self.get('qacc_smooth'),self.get('qM'),self.get('qfrc_smooth'),self.get('qacc_smooth'),self.material.friction,*self.pre_constraints.output_slots],self.device)
                self.material.expand(self.pre_solver.output_slots[1])
            self.trace_programs.extend([self.pre_constraints,*self.pre_solver.programs])
            self.full_compact=SelectedSystem(self,self.full_compact);self.pre_prepared=True
        return super().capture_programs()

    def solve_standard(self,friction,jac,weight,target):
        if not self.pre_selected:return super().solve_standard(friction,jac,weight,target)
        if tuple(jac.shape)!=(228,54):raise ValueError('Selected constraints must contain228rows')
        friction=self.material.gather();self.program_calls+=1
        acceleration=self.acceleration_buffer
        Program.copy_into(self.pre_solver,self.get('qacc_smooth'),acceleration)
        for count in range(50):
            outputs=self.pre_solver([acceleration,self.get('qM'),self.get('qfrc_smooth'),self.get('qacc_smooth'),friction,jac,weight,target])
            self.program_calls+=1;Program.copy_into(self.pre_solver,outputs[0],acceleration)
            if self.utils.get_scalar_from_tensor(outputs[3]):break
        else:raise RuntimeError('Selected Newton exceeded original50iterations')
        self.assign(self.names['qacc'],acceleration);self.assign(self.names['qacc_warmstart'],acceleration)
        force=self.material.expand(outputs[1]);self.program_calls+=1
        self.assign(self.names['efc_force'],force);self.assign(self.names['qfrc_constraint'],outputs[2])
        self.last_pre=(friction,jac,weight,target,outputs[1]);self.pre_solves+=1
        self.stage('implicit');return count+1

    def step(self):
        self.pre_selected=False;self.last_pre=None
        result=super().step()
        result.update(newton_storage='packed64' if self.last_pre is not None else 'original',newton_constraint_rows=228 if self.last_pre is not None else result['constraint_rows'])
        return result

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['preconstraint']=dict(selected_solves=self.pre_solves,full_fallbacks=self.pre_fallbacks,capacity=64,
            zero_margin_required=True,physics_cpu_fallback=False,original_contact_slots=12495,full_force_rows=37521)
        return result
