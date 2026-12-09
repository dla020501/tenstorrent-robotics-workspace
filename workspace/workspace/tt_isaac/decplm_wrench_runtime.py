"""Persistent external forces applied at the native acceleration boundary.

Decorates the existing acceleration program after kinematics, so rotation uses
the current substep's body frame without a CPU pose read or duplicate FK.
"""
import numpy as np

from .storage import read_json
from .decplm_world import Program
from .decplm_parameter_world import digest
from .generated_runtime import device_only


def checked_native():
    from .decplm_wrenches import checked_reference
    directory,reference=checked_reference()
    native=read_json(directory/'native.json',{})
    if not (native.get('passed') and native.get('npu_wrench_transport_and_forward_dynamics_verified')
            and len(native.get('cases',[]))==12
            and native.get('reference_sha256')==digest(directory/'reference.json')
            and native.get('graph_sha256')==digest(directory/'codegen/graph_0/main.py')
            and native.get('core_graph_sha256')==digest(directory.parent/'parameterized-core/batch1/fwd_acceleration/codegen/graph_0/main.py')):
        raise ValueError('Persistent wrench runtime requires current complete native force/acceleration gates')
    return directory,reference,native


class ForceAcceleration:
    def __init__(self,original,system,index):
        self.original=original;self.system=system;self.index=index

    def __getattr__(self,name):return getattr(self.original,name)

    def __call__(self,values):
        system=self.system;world=system.base
        applied=system.program([world.get('xmat'),system.local])[0]
        world.assign(world.names['xfrc_applied'],applied)
        arguments=list(values);arguments[self.index]=world.get('xfrc_applied')
        world.program_calls+=1;system.transport_calls+=1
        return self.original(arguments)


class WrenchWorld:
    def __init__(self,base):
        directory,_,_=checked_native()
        if not base.tracing:raise ValueError('Persistent wrench integration currently requires validated trace mode')
        self.base=base;self.transport_calls=0;self.buffer_updates=0
        self.original_acceleration=base.stages['fwd_acceleration']
        self.local_host=np.zeros((54,6),dtype='float32')
        self.local=base.upload(self.local_host)
        self.program=None
        before=base.read(('time','qpos','qvel'));steps=base.steps
        base.release_traces()
        try:
            self.program=Program(directory/'codegen/graph_0',base.utils)
            with device_only(base.utils):self.program.prepare_trace([base.get('xmat'),self.local],base.device)
            base.trace_programs.append(self.program)
            base.capture_programs()
            program,info=self.original_acceleration
            index=info['input_leaves'].index(base.names['xfrc_applied'])
            base.stages['fwd_acceleration']=(ForceAcceleration(program,self,index),info)
            after=base.read(('time','qpos','qvel'))
            if steps!=base.steps or any(not np.array_equal(v,after[k]) for k,v in before.items()):
                raise RuntimeError('Persistent force attachment changed physical state')
        except BaseException:
            base.release_traces();base.stages['fwd_acceleration']=self.original_acceleration
            base.close();raise

    def __getattr__(self,name):return getattr(self.base,name)

    def set_local_wrench(self,value):
        value=np.asarray(value,dtype='float32')
        if value.shape!=(54,6) or not np.isfinite(value).all() or np.any(value[0]):
            raise ValueError('Require finite full-scene body wrenches and a zero world-body wrench')
        self.base.ttnn.synchronize_device(self.base.device)
        Program.copy_into(self.program,self.base.upload(value),self.local)
        self.local_host=value.copy();self.buffer_updates+=1

    def reset(self,*args,**kwargs):
        self.set_local_wrench(np.zeros_like(self.local_host))
        return self.base.reset(*args,**kwargs)

    def runtime_metadata(self):
        data=self.base.runtime_metadata()
        data['graphs_sha256']['external-wrench-transport']=self.program.graph_sha256
        data['trace_captures_by_program']['external-wrench-transport']=self.program.captures
        data['trace_replays_by_program']['external-wrench-transport']=self.program.replays
        data['trace_replays']+=self.program.replays
        data['external_wrenches']={'transport_calls':self.transport_calls,'host_buffer_updates':self.buffer_updates,
            'local_to_world_each_physics_substep':True,'center_of_mass_application':True,
            'runtime_adapter_sha256':digest(__file__),'graph_sha256':self.program.graph_sha256,
            'physics_state_unchanged_during_attachment':True,'physics_cpu_fallback':False,
            'original_interval_event_execution_verified':False}
        return data

    def close(self):
        self.base.release_traces()
        self.base.stages['fwd_acceleration']=self.original_acceleration
        self.base.close()
