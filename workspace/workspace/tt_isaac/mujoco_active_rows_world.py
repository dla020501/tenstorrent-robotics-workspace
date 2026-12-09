"""Full original CAD scene; compact exact-zero contacts before Newton only."""
from .storage import ROOT,DATA,read_json
from .decplm_parameter_world import digest
from .decplm_world import Program
from .generated_runtime import device_only
from .mujoco_cad_world_v6 import MujocoCADWorld as PreviousWorld,require as previous_require
from .mujoco_active_rows_fixed_runtime import FixedDeviceActiveRows


def require():
    previous_require()
    from .mujoco_active_rows_status import status
    s=status(DATA/'decplm/mujoco-adaptive/active-rows-v1')
    if not s['pack_native_verified'] or not s['newton_native_verified']:
        raise ValueError('Exact physical packing, tracked Newton and independent full-row audits required')


class MujocoActiveRowsWorld(PreviousWorld):
    def __init__(self):
        require();self.active_installed=False;self.active_prepared=False;self.force_original_newton=False
        self.active_solves=0;self.active_fallbacks=0;self.last_active=None
        super().__init__()

    def prepare_contact_assembly(self):
        super().prepare_contact_assembly()
        if not self.active_installed:
            self.active_packer=FixedDeviceActiveRows(self.device,self.utils)
            self.active_solver=Program(DATA/'decplm/mujoco-adaptive/active-rows-v1/newton/codegen/graph_0',self.utils)
            self.active_installed=True

    def capture_programs(self):
        if not self.active_prepared:
            with device_only(self.utils):
                jac,weight,target=self.full_compact.programs['constraints'].output_slots
                packed=self.active_packer.pack(jac,weight,target,self.full_compact.friction)
                self.active_packer.fallback_flag()
                self.active_solver.prepare_trace([self.get('qacc_smooth'),self.get('qM'),self.get('qfrc_smooth'),self.get('qacc_smooth'),*packed],self.device)
                self.active_packer.expand(self.active_solver.output_slots[1])
            self.trace_programs.append(self.active_solver);self.active_prepared=True
        return super().capture_programs()

    def solve_standard(self,friction,jac,weight,target):
        if tuple(jac.shape)!=(37521,54) or self.force_original_newton:
            return super().solve_standard(friction,jac,weight,target)
        packed=self.active_packer.pack(jac,weight,target,friction);self.program_calls+=1
        if self.utils.get_scalar_from_tensor(self.active_packer.fallback_flag()):
            self.active_fallbacks+=1
            return super().solve_standard(friction,jac,weight,target)
        self.active_solves+=1
        acceleration=self.acceleration_buffer
        Program.copy_into(self.active_solver,self.get('qacc_smooth'),acceleration)
        for count in range(50):
            outputs=self.active_solver([acceleration,self.get('qM'),self.get('qfrc_smooth'),self.get('qacc_smooth'),*packed])
            self.program_calls+=1;Program.copy_into(self.active_solver,outputs[0],acceleration)
            if self.utils.get_scalar_from_tensor(outputs[3]):break
        else:raise RuntimeError('Packed full-scene Newton failed within unchanged50iterations')
        self.assign(self.names['qacc'],acceleration);self.assign(self.names['qacc_warmstart'],acceleration)
        force=self.active_packer.expand(outputs[1]);self.program_calls+=1
        self.assign(self.names['efc_force'],force);self.assign(self.names['qfrc_constraint'],outputs[2])
        self.last_active=(jac,weight,target,friction,packed,outputs[1])
        self.stage('implicit')
        return count+1

    def step(self):
        self.last_active=None
        result=super().step()
        result.update(newton_storage='packed64' if self.last_active is not None else 'original',
            newton_constraint_rows=228 if self.last_active is not None else result['constraint_rows'])
        return result

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['active_row_storage']=dict(capacity=64,newton_rows=228,full_observer_rows=37521,
            original_contact_slots=12495,all_36_limit_rows_preserved=True,overflow_full_npu_fallback=True,
            compact_solves=self.active_solves,full_fallbacks=self.active_fallbacks,physics_cpu_fallback=False,
            trace_allocation_tracking_retained=True,persistent_public_slots=True,
            exact_row_audit_sha256=digest(DATA/'decplm/mujoco-adaptive/active-rows-v1/audit-pack.json'),
            newton_audit_sha256=digest(DATA/'decplm/mujoco-adaptive/active-rows-v1/audit-newton-fixed.json'))
        return result
