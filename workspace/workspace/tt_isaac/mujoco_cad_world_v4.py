"""Exact-C CAD world with device FP64 accumulation of position and velocity."""
import numpy as np
from .storage import DATA, read_json
from .decplm_parameter_world import digest
from .decplm_world import Program
from .generated_runtime import device_only
from .mujoco_cbox_world import BoxProgram
from .mujoco_cad_world_v3 import MujocoCADWorld as PreviousWorld, require as require_previous
from .mujoco_precision_integrator import directory
from .mujoco_precision_runtime import DeviceIntegrator


def require():
    require_previous()
    from .mujoco_precision_integrator_device import checked
    from .mujoco_precision_integrator_status import status
    checked()
    if not status(directory())['native_verified']:
        raise ValueError('Completed current physical integration and independent C proof required')


class PrecisionAdvance(BoxProgram):
    def __init__(self, world, initial):
        with np.load(directory() / 'metadata.npz') as a:
            joints = a['joints'].copy()
        self.detector = DeviceIntegrator(world.device, world.utils, joints, initial)
        self.ttnn = world.ttnn
        self.trace = None
        self.replays = self.captures = 0
        self.retain_activations = True
        self.fixed_slots_ready = False
        from types import SimpleNamespace
        self.module = SimpleNamespace()
        from .storage import ROOT
        self.graph_sha256 = digest(ROOT / 'tt_isaac/kernels/mujoco_precision_integrator_reader.cpp')


class MujocoCADWorld(PreviousWorld):
    def __init__(self):
        require()
        self.precision_prepared = False
        self.precision_installed = False
        super().__init__()

    def prepare_contact_assembly(self):
        super().prepare_contact_assembly()
        if not self.precision_installed:
            self.integration_outputs = list(self.stages['implicit'][1]['output_leaves'])
            c = read_json(directory() / 'contract.json')
            if self.stages['implicit'][1]['input_leaves'] != c['input_leaves']:
                raise ValueError('Original implicit input ABI required')
            self.stages['implicit'] = (Program(directory() / 'acceleration/codegen/graph_0', self.utils), self.stages['implicit'][1])
            with np.load(DATA / 'decplm/mujoco-adaptive/cbox-scene-v1/initial-expanded.npz') as a:
                self.precision_initial = np.r_[a[str(self.names['qpos'])], a[str(self.names['qvel'])], a[str(self.names['time'])]].astype('float64')
            self.precision_advance = PrecisionAdvance(self, self.precision_initial)
            self.precision_zero = self.upload(np.zeros(54, dtype='float32'))
            self.precision_installed = True

    def capture_programs(self):
        if not self.precision_prepared:
            with device_only(self.utils):
                self.precision_advance.prepare_trace([self.precision_zero], self.device)
            self.trace_programs.append(self.precision_advance)
            self.precision_advance.detector.reset(self.precision_initial)
            self.precision_prepared = True
        return super().capture_programs()

    def stage(self, name):
        if name != 'implicit':
            return super().stage(name)
        program, info = self.stages[name]
        acceleration = program([self.state[i] for i in info['input_leaves']])[0]
        outputs = self.precision_advance([acceleration])
        for index, value in zip(self.integration_outputs, outputs, strict=True):
            self.assign(index, value)
        self.program_calls += 2

    def reset(self, qpos, qvel, ctrl):
        super().reset(qpos, qvel, ctrl)
        # Visible reset state is identical FP32 input; only exact accumulation
        # starts in the private device buffer. No CPU forward/dynamics runs.
        initial = np.r_[np.asarray(qpos, dtype='float32').astype('float64'),
                        np.asarray(qvel, dtype='float32').astype('float64'), 0.]
        self.precision_advance.detector.reset(initial)

    def runtime_metadata(self):
        result = super().runtime_metadata()
        result['device_integration_precision'] = dict(accumulation='FP64 software on device RISC', visible_state='FP32',
            raw_state_doubles=112, private_state_on_device=True, host_state_correction=False, physics_cpu_fallback=False,
            native_component_sha256=digest(directory() / 'native.json'), independent_c_audit_sha256=digest(directory() / 'audit.json'),
            scope='Original integration equations; dynamics, geometry and all observers retain original dimensions; complete trajectory proof separate')
        return result
