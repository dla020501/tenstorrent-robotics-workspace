"""Original task adapter with persistent, body-local interval force events."""
import numpy as np

from .storage import DATA,read_json
from .decplm_parameter_world import digest
from .decplm_parameter_env import ParameterizedTrainingNpuEnv
from .decplm_interval_events import specification,IntervalWrenchEvents
from .decplm_wrench_runtime import WrenchWorld,checked_native
from .decplm_rsl import OriginalRslVecEnv

PROFILE='mass-gains-events'


def checked_connected(root=None):
    from pathlib import Path
    if root is None:checked_native()
    directory=(Path(root) if root is not None else DATA/'decplm')/'interval-wrenches'
    if root is not None:
        # The API uses the parent data directory; workers select source_nominal
        # before importing any physics modules. Validate that explicit profile
        # without importing TTNN or changing process-global DATA.
        reference=read_json(directory/'reference.json',{})
        force=read_json(directory/'native.json',{})
        if not (reference.get('passed') and len(reference.get('cases',[]))==12
                and reference.get('model_sha256')==digest(directory.parent/'scene-mjx.mjb')
                and reference.get('core_contract_sha256')==digest(directory.parent/'parameterized-core/batch1/contract.json')
                and force.get('passed') and force.get('npu_wrench_transport_and_forward_dynamics_verified')
                and len(force.get('cases',[]))==12 and force.get('reference_sha256')==digest(directory/'reference.json')
                and force.get('graph_sha256')==digest(directory/'codegen/graph_0/main.py')
                and force.get('core_graph_sha256')==digest(directory.parent/'parameterized-core/batch1/fwd_acceleration/codegen/graph_0/main.py')):
            raise ValueError('Interval forces need current full-scene native transport/acceleration gates')
        for path,sha in reference['source_sha256'].items():
            if digest(path)!=sha:raise ValueError('Interval-force source changed: '+path)
        for name,sha in reference['fixtures_sha256'].items():
            if Path(name).name!=name or digest(directory/name)!=sha:raise ValueError('Interval-force fixture changed')
    native=read_json(directory/'connected/native.json',{})
    validation=read_json(directory/'connected/validation.json',{})
    scheduler=read_json(directory/'scheduler-audit.json',{})
    if not (validation.get('passed') and validation.get('independent_forced_full_scene_verified')
            and validation.get('native_report_sha256')==digest(directory/'connected/native.json')
            and native.get('source_sha256')==digest(Path(__file__).with_name('decplm_wrench_connected.py'))
            and native.get('runtime_sha256')==digest(Path(__file__).with_name('decplm_wrench_runtime.py'))
            and scheduler.get('passed') and scheduler.get('controls')==1200
            and scheduler.get('source_sha256',{}).get('scheduler')==digest(Path(__file__).with_name('decplm_interval_events.py'))):
        raise ValueError('Interval-force task needs current independently verified connected physics and original event scheduling')
    return validation


class IntervalTrainingNpuEnv(ParameterizedTrainingNpuEnv):
    def __init__(self,**kwargs):
        checked_connected()
        self.wrench_events=None;self.defer_interval_events=False
        super().__init__(**kwargs)
        self.world=WrenchWorld(self.world)
        seed=np.random.SeedSequence([kwargs.get('seed',42),8123])
        self.wrench_events=IntervalWrenchEvents(self.model.nbody,specification(self.model),seed=seed)
        self.physics_profile=PROFILE
        self.physics_config.update(interval_wrenches='CPU event sampling/timers, persistent local buffers; rotation/force response native TTNN',
            material_randomization_integrated=False,original_domain_randomization_verified=False)

    def advance_interval_events(self):
        events=self.wrench_events.advance(.02)
        if events:self.world.set_local_wrench(self.wrench_events.local)
        return events

    def step(self,*args,**kwargs):
        result=super().step(*args,**kwargs)
        if not self.defer_interval_events:result[-1]['interval_events']=self.advance_interval_events()
        return result

    def reset(self,indices=None):
        result=super().reset(indices)
        if self.wrench_events is not None and (indices is None or len(indices)):
            self.wrench_events.reset();self.world.set_local_wrench(self.wrench_events.local)
        return result

    def property_metadata(self):
        data=super().property_metadata()
        if self.wrench_events is not None:
            data['interval_events']=self.wrench_events.snapshot()
            data['external_wrench_runtime']=self.world.runtime_metadata()['external_wrenches']
        return data


class IntervalRslVecEnv(OriginalRslVecEnv):
    def step(self,actions):
        # Original Isaac Lab resets ended scenes before advancing interval
        # timers. Defer until the unchanged original wrapper has reset them.
        self.env.defer_interval_events=True
        try:result=super().step(actions)
        finally:self.env.defer_interval_events=False
        result[-1]['interval_events']=self.env.advance_interval_events()
        return result


from .decplm_learned_env import LearnedPolicyNpuEnv


class LearnedIntervalNpuEnv(LearnedPolicyNpuEnv,IntervalTrainingNpuEnv):
    """The existing exact-checkpoint actor attachment over the interval world."""
