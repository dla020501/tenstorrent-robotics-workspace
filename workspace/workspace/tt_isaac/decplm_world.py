"""Persistent full-model NPU state and connected articulated physics stages.

All dynamics/contact math stays on device. The host reads bounded binary
broadphase/iteration flags for dispatch. Missing narrow phases fail explicitly.
"""
import argparse
import fcntl
import importlib.util
import hashlib
import os
import sys
import time
import traceback

import numpy as np

from .generated_runtime import device_only,initialize_constants,RUNTIME_AUDIT_VERSION
from .storage import DATA,now,read_json,write_json, device_lock_path


class MissingCollisionProgram(RuntimeError):
    def __init__(self,groups):
        self.groups=groups
        super().__init__('Active original-model collision groups need compilation/validation: '+','.join(groups))


class Program:
    def __init__(self,graph,utils,retain_activations=False):
        import ttnn
        graph=str(graph)
        if not os.path.isfile(graph+'/main.py'):raise FileNotFoundError(graph+'/main.py')
        spec=importlib.util.spec_from_file_location('decplm_program_'+str(id(self)),graph+'/main.py')
        self.module=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.module)
        initialize_constants(self.module,utils)
        self.retain_activations=retain_activations
        self.module.ttnn.retain_activations=retain_activations
        self.graph_sha256=hashlib.sha256(open(graph+'/main.py','rb').read()).hexdigest()
        self.ttnn=ttnn
        self.trace=None;self.replays=0;self.captures=0;self.fixed_slots_ready=False

    def __call__(self,values):
        ttnn=self.ttnn
        if self.fixed_slots_ready:
            for source,target in zip(values,self.input_slots):
                if source is not target:self.copy_into(source,target)
            if self.trace is None:
                self._run_into_slots()
                return self.output_slots
            # Uncaptured copy/assembly commands retain temporary MeshBuffers
            # until completion. Release those before the trace scratch reuses
            # their addresses; do not acknowledge them as corruptible.
            ttnn.synchronize_device(self.device)
            # Eager commands can allocate from the trace's temporary address
            # range. Finish the replay before those addresses may be reused.
            ttnn.execute_trace(self.device,self.trace,cq_id=0,blocking=True)
            self.replays+=1
            return self.output_slots
        # Emitted programs consume activations and may return borrowed constants
        # or aliased outputs. Each live Data leaf owns an independent buffer.
        inputs=[ttnn.to_layout(ttnn.clone(x),ttnn.ROW_MAJOR_LAYOUT) for x in values]
        outputs=self.module._main(inputs)
        return [ttnn.clone(x) for x in outputs]

    def copy_into(self,source,target):
        tt=self.ttnn
        if tuple(source.shape)!=tuple(target.shape):source=tt.reshape(source,target.shape)
        source=tt.to_layout(source,target.layout)
        tt.copy(source,target)

    def prepare_trace(self,values,device):
        # All persistent slots for ALL programs are prepared before any capture.
        # Captured scratch is ephemeral; the allocator tracker remains enabled.
        tt=self.ttnn;self.device=device
        self.input_slots=[tt.clone(tt.to_layout(value,tt.ROW_MAJOR_LAYOUT)) for value in values]
        output=self.module._main([tt.clone(x) for x in self.input_slots])
        self.output_slots=[tt.clone(tt.to_layout(value,tt.ROW_MAJOR_LAYOUT)) for value in output]
        self._run_into_slots()
        for source,target in zip(values,self.input_slots):self.copy_into(source,target)
        self.fixed_slots_ready=True

    def _run_into_slots(self):
        output=self.module._main([self.ttnn.clone(x) for x in self.input_slots])
        for source,target in zip(output,self.output_slots):self.copy_into(source,target)

    def capture(self):
        tt=self.ttnn;tt.synchronize_device(self.device)
        trace=tt.begin_trace_capture(self.device,cq_id=0)
        try:self._run_into_slots()
        finally:tt.end_trace_capture(self.device,trace,cq_id=0)
        self.trace=trace
        self.captures+=1

    def host_input(self,index,value,torch):
        host=self.ttnn.from_torch(torch.from_numpy(np.asarray(value,dtype='float32')),
                                 dtype=self.ttnn.float32,layout=self.ttnn.ROW_MAJOR_LAYOUT)
        self.ttnn.copy_host_to_device_tensor(host,self.input_slots[index])
        return self.input_slots[index]


class NpuWorld:
    def __init__(self):
        os.environ['TT_VISIBLE_DEVICES']='0'
        self.tracing=os.environ.get('TT_ISAAC_GRAPH_TRACE')=='1'
        # With the larger real mesh graphs, an integrated trace still produces
        # a false distant-pair bit while eager native recomputation is exact.
        # Keep the complete broadphase on NPU, uncaptured by default. Trace is
        # an explicit diagnostic until long integrated ownership checks pass.
        self.trace_broadphase=os.environ.get('TT_ISAAC_TRACE_BROADPHASE','0')=='1'
        self.trace_region_bytes=int(os.environ.get('TT_ISAAC_TRACE_REGION_MB','1024'))*1024*1024
        self.fixed_contact_assembly=os.environ.get('TT_ISAAC_FIXED_CONTACT_ASSEMBLY','1')=='1'
        self.broadphase_variant=os.environ.get('TT_ISAAC_BROADPHASE_VARIANT','default')
        self.dynamics_variant=os.environ.get('TT_ISAAC_DYNAMICS_VARIANT','default')
        self.velocity_limits_enabled=os.environ.get('TT_ISAAC_JOINT_SPEED_LIMITS','0')=='1'
        self.velocity_limiter=None
        self.coupled_drive_enabled=os.environ.get('TT_ISAAC_COUPLED_DRIVES','0')=='1'
        self.coupled_solver=None
        if self.coupled_drive_enabled and not self.velocity_limits_enabled:
            raise ValueError('Coupled implicit drives require the authored joint-speed bounds')
        if self.velocity_limits_enabled and self.dynamics_variant!='flat2d':
            raise ValueError('Joint-speed integration requires the validated flat2d dynamics')
        from .decplm_pipeline import graph_directory as pipeline_graph_directory
        pipeline_directory=pipeline_graph_directory(self.dynamics_variant)
        from .decplm_broadphase import graph_directory
        broadphase_directory=graph_directory(self.broadphase_variant)
        self.broadphase_audit=os.environ.get('TT_ISAAC_AUDIT_BROADPHASE','0')=='1'
        self.broadphase_audit_steps=0
        if self.broadphase_audit:
            from .decplm_replay_probe import BroadphaseOracle
            self.broadphase_oracle=BroadphaseOracle(DATA/'decplm')
        self.compact_requested=os.environ.get('TT_ISAAC_COMPACT_CONTACTS')=='1';self.compact=None
        if self.tracing:os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1'
        import torch
        torch.set_num_threads(1)
        import ttnn
        self.torch=torch;self.ttnn=ttnn
        self.directory=DATA/'decplm';self.schema=read_json(self.directory/'runtime'/'schema.json')
        self.names=self.schema['names'];self.groups=self.schema['groups'];self.steps=0
        self.lock=device_lock_path().open('w');fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.path.insert(0,str(self.directory/'pipeline'/'kinematics'/'graph_0'))
        import utils
        self.utils=utils;self.device=None
        try:
            if self.tracing:
                from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
                if not TRACE_ALLOC_TRACKING:raise RuntimeError('Trace allocation tracking must be enabled before importing TTNN')
                utils.DeviceGetter._instance=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),
                    l1_small_size=32768,trace_region_size=self.trace_region_bytes)
                utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            self.device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            self.state={int(k):self.upload(v) for k,v in np.load(self.directory/'runtime'/'initial.npz').items()}
            self.stages={}
            for info in read_json(pipeline_directory/'export-contract.json')['stages']:
                self.stages[info['name']]=(Program(pipeline_directory/info['name']/'graph_0',utils),info)
            if self.dynamics_variant!='default':
                model_hash=hashlib.sha256((self.directory/'scene-mjx.mjb').read_bytes()).hexdigest()
                for case in range(3):
                    validation=read_json(pipeline_directory/f'native-case{case}.json',{})
                    validated={item['name']:item for item in validation.get('stages',[])}
                    if (not validation.get('passed') or validation.get('isolated_stage') is not None
                        or validation.get('model_sha256')!=model_hash
                        or any(validated.get(name,{}).get('graph_sha256')!=program.graph_sha256
                               for name,(program,_) in self.stages.items())):
                        raise RuntimeError(f'Dynamics variant needs connected native case {case} validation')
            for name in ('constraints','implicit'):
                if name=='constraints' and self.compact_requested:continue
                if name=='implicit' and self.velocity_limits_enabled:continue
                directory=self.directory/name
                if name=='implicit' and self.dynamics_variant!='default':directory=directory/self.dynamics_variant
                program=Program(directory/'codegen'/'graph_0',utils)
                if name=='implicit' and self.dynamics_variant!='default':
                    validation=read_json(directory/'native.json',{})
                    if (not validation.get('passed') or validation.get('graph_sha256')!=program.graph_sha256
                        or validation.get('model_sha256')!=model_hash):
                        raise RuntimeError('Implicit dynamics variant needs native validation')
                self.stages[name]=(program,read_json(directory/'contract.json'))
            # Explicit deallocation can invalidate emitted aliases even with
            # force=False when inputs originate in device kinematics. Keep this
            # graph's Python activations until return; Tensor ownership then
            # releases them. The all-program kinematic replay verifies this.
            self.broadphase=Program(broadphase_directory/'codegen'/'graph_0',utils,retain_activations=True)
            broad_validation=read_json(self.directory/'component-broadphase-metal.json' if self.broadphase_variant=='default'
                                       else broadphase_directory/'native.json',{})
            if not broad_validation.get('passed') or broad_validation.get('graph_sha256')!=self.broadphase.graph_sha256:
                raise RuntimeError('Broadphase graph needs native revalidation')
            if not broad_validation.get('retained_activations'):
                raise RuntimeError('Broadphase ownership policy needs native revalidation')
            if broad_validation.get('model_sha256')!=hashlib.sha256((self.directory/'scene-mjx.mjb').read_bytes()).hexdigest():
                raise RuntimeError('Broadphase model needs native revalidation')
            self.newton=None if self.compact_requested else Program(self.directory/'newton'/'codegen'/'graph_0',utils)
            self.actions=None
            self.control=None
            control_path=self.directory/'control'/'controller'/'codegen'/'graph_0'
            if (control_path/'main.py').exists():self.control=Program(control_path,utils)
            self.policies={}
            for part in ('high','low'):
                graph=self.directory/'control'/part/'codegen'/'graph_0'
                if (graph/'main.py').exists():self.policies[part]=Program(graph,utils)
            self.collisions={};self.defaults={}
            count=self.schema['shapes'][str(self.names['contact.dist'])][0]
            self.default_full=[ttnn.to_layout(self.upload(x),ttnn.TILE_LAYOUT) for x in (
                np.ones(count,dtype='float32'),np.zeros((count,3),dtype='float32'),np.broadcast_to(np.eye(3,dtype='float32'),(count,3,3)).copy())]
            aliases={'g0':'g0','g5':'plane-sphere','g14':'box-box'}
            reused=read_json(self.directory/'reused-narrowphases.json',{})
            for group in self.groups:
                identifier=group['id']
                alias=aliases.get(identifier,identifier)
                directory=self.directory/'contacts'/alias/'codegen'/'graph_0'
                validation=read_json(self.directory/f'component-contact-{alias}-metal.json',{})
                trusted=validation.get('passed',False)
                if 7 in group['types']:
                    from .convex_geometry import POLICY
                    from .jax_manifold import POLICY as MANIFOLD_POLICY
                    trusted=trusted and validation.get('convex_geometry_policy')==POLICY
                if group['slots_per_pair']>1 and (7 in group['types'] or group['types']==[6,6]):
                    from .jax_manifold import POLICY as MANIFOLD_POLICY
                    trusted=trusted and validation.get('manifold_policy')==MANIFOLD_POLICY
                if trusted and validation.get('graph_sha256'):
                    trusted=hashlib.sha256((directory/'main.py').read_bytes()).hexdigest()==validation['graph_sha256']
                trusted=trusted or (reused.get('matched_geometry_pairs') and alias in reused.get('groups',[]))
                if trusted and (directory/'main.py').is_file():
                    contract=read_json(directory.parent.parent/'contract-tt.json',{})
                    if contract.get('geometry_pairs')!=group['pair_count']:
                        raise ValueError(f'{identifier}: collision program pair count does not match model')
                    self.collisions[identifier]=Program(directory,utils)
            if self.compact_requested:
                from .decplm_compact import CompactSystem
                self.compact=CompactSystem(self,Program);self.newton=self.compact.programs['newton']
            if self.coupled_drive_enabled:
                from .coupled_runtime import CoupledDriveSystem
                self.coupled_solver=CoupledDriveSystem(self,Program)
            elif self.velocity_limits_enabled:
                from .decplm_velocity_limits import VelocityLimitSystem
                self.velocity_limiter=VelocityLimitSystem(self,Program)
            self.control_flag_words=0;self.program_calls=0
            if self.fixed_contact_assembly:self.prepare_contact_assembly()
            if self.tracing:self.prepare_traces()
        except BaseException:
            self.close();raise

    def upload(self,value):
        value=np.array(value)
        dtype=self.ttnn.int32 if value.dtype.kind in 'iu' else self.ttnn.float32
        return self.ttnn.from_torch(self.torch.from_numpy(value),dtype=dtype,layout=self.ttnn.ROW_MAJOR_LAYOUT,device=self.device)

    def get(self,name):return self.state[self.names[name]]

    def assign(self,index,value):
        old=self.state.get(index)
        if self.tracing and old is not None:
            Program.copy_into(self.broadphase,value,old)
            return
        self.state[index]=value
        if old is not None:self.ttnn.deallocate(old)

    def stage(self,name):
        program,info=self.stages[name]
        result=program([self.state[i] for i in info['input_leaves']]);self.program_calls+=1
        for index,value in zip(info['output_leaves'],result):self.assign(index,value)

    def concatenate(self,values):
        # Bound the per-command argument list and use one layout for defaults
        # and live collision outputs, including non-tile-aligned manifolds.
        values=[self.ttnn.to_layout(x,self.ttnn.TILE_LAYOUT) for x in values]
        while len(values)>1:
            values=[self.ttnn.concat(values[start:start+8],dim=0) if len(values[start:start+8])>1 else values[start]
                    for start in range(0,len(values),8)]
        return self.ttnn.clone(values[0])

    def default_segment(self,start,stop):
        output=[]
        for value in self.default_full:
            begin=[0]*len(value.shape);end=list(value.shape);begin[0]=start;end[0]=stop
            output.append(self.ttnn.slice(value,begin,end,[1]*len(begin)))
        return output

    def prepare_contact_assembly(self):
        # Fixed segment boundaries depend on compiled shape groups, never on
        # which ones happen to be active. Cache all defaults before capture.
        segments=[];cursor=0
        for index,group in enumerate(self.groups):
            if group['id'] not in self.collisions:continue
            start,stop=group['contact_start'],group['contact_stop']
            if cursor<start:segments.append((None,None,self.default_segment(cursor,start)))
            segments.append((index,group['id'],self.default_segment(start,stop)))
            cursor=stop
        total=self.schema['shapes'][str(self.names['contact.dist'])][0]
        if cursor<total:segments.append((None,None,self.default_segment(cursor,total)))
        self.assembly_segments=[(index,identifier,[self.ttnn.to_layout(value,self.ttnn.TILE_LAYOUT) for value in defaults])
                                for index,identifier,defaults in segments]

    def prepare_traces(self):
        self.action_buffers=[self.upload(np.zeros(shape,dtype='float32')) for shape in ((2,9),(2,12))]
        self.acceleration_buffer=self.ttnn.clone(self.get('qacc_smooth'))
        jobs=[]
        for program,info in self.stages.values():jobs.append((program,[self.state[i] for i in info['input_leaves']]))
        jobs.append((self.broadphase,[self.get('geom_xpos'),self.get('geom_xmat')]))
        if self.compact is not None:
            jobs.extend((program,values) for program,values in self.compact.jobs(self)
                        if not (self.coupled_solver is not None and program is self.compact.programs['newton']))
        else:jobs.append((self.newton,[self.acceleration_buffer,*[self.get(name) for name in (
            'qM','qfrc_smooth','qacc_smooth','contact.friction','efc_J','efc_D','efc_aref')]]))
        for program in self.collisions.values():jobs.append((program,[self.get('geom_xpos'),self.get('geom_xmat')]))
        if self.control is not None:jobs.append((self.control,[self.get('qpos'),self.get('qvel'),*self.action_buffers]))
        for part,size in (('high',52),('low',45)):
            if part in self.policies:jobs.append((self.policies[part],[self.upload(np.zeros((2,size),dtype='float32'))]))
        if self.velocity_limiter is not None:jobs.extend(self.velocity_limiter.jobs())
        if self.coupled_solver is not None:jobs.extend(self.coupled_solver.jobs())
        with device_only(self.utils):
            for index,(program,values) in enumerate(jobs):
                program.prepare_trace(values,self.device);print('TRACE_PREPARED',index,flush=True)
            # No scratch tensor or newly uploaded sample may survive a replay.
            jobs=[program for program,values in jobs];del values
            self.trace_programs=jobs;self.contact_patterns=set()
            if self.fixed_contact_assembly:
                # Inactive programs may later supply live outputs. Warm every
                # output layout conversion now so no new persistent cache
                # buffers are allocated inside captured scratch addresses.
                for program in self.collisions.values():
                    for value in program.output_slots:self.ttnn.to_layout(value,self.ttnn.TILE_LAYOUT)
            # Program-cache work-distribution buffers are persistent too. Warm
            # the uncaptured copies and actual initial contact assembly before
            # reserving trace scratch, with all allocation tracking retained.
            for value in self.state.values():Program.copy_into(self.broadphase,self.ttnn.clone(value),value)
            for name in ('kinematics','com_pos','crb','factor_m','transmission'):self.stage(name)
            for program,info in self.stages.values():
                for source,target in zip([self.state[i] for i in info['input_leaves']],program.input_slots):
                    program.copy_into(source,target)
            broad=self.broadphase([self.get('geom_xpos'),self.get('geom_xmat')])
            del broad
        # These flags only choose programs, like the runtime broadphase flags.
        with device_only(self.utils,allow_control_vector=len(self.groups)):
            broad=self.broadphase([self.get('geom_xpos'),self.get('geom_xmat')])
            flags=self.utils.get_control_flags(broad[1])
            del broad
            missing=[g['id'] for g,flag in zip(self.groups,flags) if flag and g['id'] not in self.collisions]
            if missing:raise MissingCollisionProgram(missing)
            self.assemble_contacts(flags)
        self.capture_programs()

    def capture_programs(self):
        with device_only(self.utils):
            for index,program in enumerate(self.trace_programs):
                if program is self.broadphase and not self.trace_broadphase:continue
                program.capture();print('TRACE_CAPTURED',index,flush=True)

    def release_traces(self):
        self.ttnn.synchronize_device(self.device)
        for program in getattr(self,'trace_programs',[]):
            if program.trace is not None:
                self.ttnn.release_trace(self.device,program.trace);program.trace=None

    def assemble_contacts(self,flags):
        if self.fixed_contact_assembly:return self.assemble_fixed_contacts(flags)
        pattern=tuple(g['id'] for g,flag in zip(self.groups,flags) if flag)
        if self.tracing and pattern not in self.contact_patterns and any(p.trace is not None for p in self.trace_programs):
            # A new assembly shape can allocate new persistent program-cache
            # metadata. Release traces, warm it, then capture around that memory.
            self.release_traces()
            active=self.assemble_contacts(flags)
            self.capture_programs()
            return active
        contact=[[],[],[]];active=[];cursor=0
        # Finish all trace replays before allocating any assembly scratch.
        collision_outputs={group['id']:self.collisions[group['id']]([self.get('geom_xpos'),self.get('geom_xmat')])
                           for group,flag in zip(self.groups,flags) if flag}
        for group,flag in zip(self.groups,flags):
            if not flag:continue
            if cursor<group['contact_start']:
                for target,value in zip(contact,self.default_segment(cursor,group['contact_start'])):target.append(value)
            outputs=collision_outputs[group['id']]
            self.program_calls+=1;active.append(group['id'])
            for target,value in zip(contact,outputs):target.append(value)
            cursor=group['contact_stop']
        total=self.schema['shapes'][str(self.names['contact.dist'])][0]
        if cursor<total:
            for target,value in zip(contact,self.default_segment(cursor,total)):target.append(value)
        for name,values in zip(('contact.dist','contact.pos','contact.frame'),contact):
            self.assign(self.names[name],self.concatenate(values))
        if self.tracing:self.contact_patterns.add(pattern)
        return active

    def assemble_fixed_contacts(self,flags):
        # Only active narrowphases execute; all other original slots retain
        # their exact inactive defaults. Concat arities/shapes are invariant.
        outputs={}
        for group,flag in zip(self.groups,flags):
            if flag:
                outputs[group['id']]=self.collisions[group['id']]([self.get('geom_xpos'),self.get('geom_xmat')])
                self.program_calls+=1
        contact=[[],[],[]]
        for index,identifier,defaults in self.assembly_segments:
            values=outputs[identifier] if index is not None and flags[index] else defaults
            for target,value in zip(contact,values):target.append(value)
        for name,values in zip(('contact.dist','contact.pos','contact.frame'),contact):
            self.assign(self.names[name],self.concatenate(values))
        if self.tracing:self.contact_patterns.add(tuple(outputs))
        return list(outputs)

    def step(self):
        ttnn=self.ttnn
        with device_only(self.utils,allow_control_scalars=True,allow_control_vector=len(self.groups)) as pre_reads:
            if self.actions is not None:
                control=self.control([self.get('qpos'),self.get('qvel'),*self.actions])[0]
                self.assign(self.names['ctrl'],control);self.program_calls+=1
            for name in ('kinematics','com_pos','crb','factor_m','transmission'):self.stage(name)
            broad=self.broadphase([self.get('geom_xpos'),self.get('geom_xmat')]);self.program_calls+=1
            self.last_broadphase=broad
            flags=self.utils.get_control_flags(broad[1])
        # Explicit diagnostic reads happen outside the no-readback physics
        # regions. This oracle can only reject a run; its bits never replace
        # native results or choose collision programs.
        if self.broadphase_audit:self.audit_broadphase(broad)
        missing=[group['id'] for group,flag in zip(self.groups,flags) if flag and group['id'] not in self.collisions]
        if missing:raise MissingCollisionProgram(missing)
        with device_only(self.utils,allow_control_scalars=True,allow_control_vector=len(self.groups)) as reads:
            active=self.assemble_contacts(flags)
            if self.compact is None:
                self.stage('constraints')
                friction,jac,weight,target=[self.get(name) for name in ('contact.friction','efc_J','efc_D','efc_aref')]
            else:
                jac,weight,target=self.compact.constraints(self,active)
                friction=self.compact.friction;self.program_calls+=1
            for name in ('fwd_velocity','fwd_actuation','fwd_acceleration'):self.stage(name)
            if self.coupled_solver is not None:iterations=self.coupled_solver.advance(jac,weight,target,friction)
            else:iterations=self.solve_standard(friction,jac,weight,target)
        self.steps+=1;self.control_flag_words+=sum(len(x) if isinstance(x,list) else 1 for x in pre_reads+reads)
        return {'step':self.steps,'active_groups':active,'newton_iterations':iterations,'control_reads':len(pre_reads)+len(reads)}

    def solve_standard(self,friction,jac,weight,target):
        tt=self.ttnn
        if self.tracing:
            acceleration=self.acceleration_buffer
            Program.copy_into(self.newton,self.get('qacc_smooth'),acceleration)
        else:acceleration=tt.clone(self.get('qacc_smooth'))
        for count in range(50):
            outputs=self.newton([acceleration,self.get('qM'),self.get('qfrc_smooth'),self.get('qacc_smooth'),
                                 friction,jac,weight,target]);self.program_calls+=1
            if self.tracing:Program.copy_into(self.newton,outputs[0],acceleration)
            else:tt.deallocate(acceleration);acceleration=outputs[0]
            if self.utils.get_scalar_from_tensor(outputs[3]):break
        else:raise RuntimeError('NPU contact solve did not converge in model limit of50 iterations')
        self.assign(self.names['qacc'],acceleration)
        self.assign(self.names['qacc_warmstart'],acceleration if self.tracing else tt.clone(acceleration))
        force=outputs[1]
        if self.compact is not None:
            force=self.compact.programs['expand']([force])[0];self.program_calls+=1
        self.assign(self.names['efc_force'],force);self.assign(self.names['qfrc_constraint'],outputs[2])
        if self.velocity_limiter is None:self.stage('implicit')
        else:self.velocity_limiter.advance()
        return count+1

    def audit_broadphase(self,broad):
        """Fail before contact assembly on any wrong native candidate bit."""
        geometry=self.read(('geom_xpos','geom_xmat'))
        expected=self.broadphase_oracle.evaluate(geometry['geom_xpos'],geometry['geom_xmat'])
        actual=[self.ttnn.to_torch(x).numpy().reshape(-1) for x in broad]
        errors={name:np.flatnonzero(a!=e).tolist() for name,a,e in zip(('pairs','groups'),actual,expected)}
        if any(errors.values()):
            self.broadphase_audit_failure={'physics_step':self.steps+1,'mismatches':errors}
            raise RuntimeError('Native broadphase differs from independent diagnostic AABBs: '+str(self.broadphase_audit_failure))
        self.broadphase_audit_steps+=1

    def set_actions(self,high,low):
        if self.control is None:raise RuntimeError('Original NPU motor controller is not compiled')
        if self.tracing:
            for index,value in enumerate((high,low)):
                if isinstance(value,self.ttnn.Tensor):Program.copy_into(self.control,value,self.action_buffers[index])
                else:self.action_tensor(value,index)
            self.actions=self.action_buffers;return
        if self.actions is not None:
            for x in self.actions:self.ttnn.deallocate(x)
        self.actions=[self.ttnn.clone(x) if isinstance(x,self.ttnn.Tensor) else self.upload(x) for x in (high,low)]

    def action_tensor(self,value,index=0):
        value=np.asarray(value,dtype='float32').reshape((2,9) if index==0 else (2,12))
        if not self.tracing:return self.upload(value)
        host=self.ttnn.from_torch(self.torch.from_numpy(value),dtype=self.ttnn.float32,layout=self.ttnn.ROW_MAJOR_LAYOUT)
        self.ttnn.copy_host_to_device_tensor(host,self.action_buffers[index])
        return self.action_buffers[index]

    def policy(self,part,observations):
        if part not in self.policies:raise RuntimeError('Original NPU policy is not compiled: '+part)
        value=(self.policies[part].host_input(0,observations,self.torch) if self.tracing else
               self.upload(np.asarray(observations,dtype='float32')))
        with device_only(self.utils):output=self.policies[part]([value])[0]
        return output

    def synchronize_observations(self):
        with device_only(self.utils):
            for name in ('kinematics','com_pos','transmission','fwd_velocity'):self.stage(name)

    def reset(self,qpos,qvel,ctrl):
        for key,value in np.load(self.directory/'runtime'/'initial.npz').items():self.assign(int(key),self.upload(value))
        for name,value in (('qpos',qpos),('qvel',qvel),('ctrl',ctrl)):self.assign(self.names[name],self.upload(np.asarray(value,dtype='float32')))
        if self.actions is not None:
            if not self.tracing:
                for value in self.actions:self.ttnn.deallocate(value)
        self.actions=None;self.steps=0
        self.synchronize_observations()

    def read(self,names):
        if self.compact is not None and set(names)&{'efc_J','efc_D','efc_aref','efc_pos','efc_margin','efc_frictionloss'}:
            raise ValueError('Constraint diagnostics use compact storage; full padded arrays are not materialized')
        return {name:self.ttnn.to_torch(self.get(name)).numpy().copy() for name in names}

    def runtime_metadata(self):
        from .jax_manifold import POLICY as MANIFOLD_POLICY
        from .jax_newton import POLICY as SOLVER_POLICY
        programs={name:program for name,(program,_) in self.stages.items()}
        programs.update(broadphase=self.broadphase,newton=self.newton)
        programs.update({'collision-'+name:program for name,program in self.collisions.items()})
        programs.update({'policy-'+name:program for name,program in self.policies.items()})
        if self.compact is not None:programs.update({'compact-'+name:program for name,program in self.compact.programs.items()})
        if self.control is not None:programs['controller']=self.control
        if self.velocity_limiter is not None:
            programs.update({'joint-speed-'+name:p for name,p in self.velocity_limiter.programs.items()})
        if self.coupled_solver is not None:
            programs.update({'coupled-drive-'+name:p for name,p in self.coupled_solver.programs.items()})
        unique={id(program):program for program in programs.values()}.values()
        return {'graph_trace':self.tracing,'trace_allocation_tracking':self.tracing,
                'contact_manifold_policy':MANIFOLD_POLICY,
                'contact_solver_policy':self.coupled_solver.metadata()['policy'] if self.coupled_solver is not None else SOLVER_POLICY if self.compact is not None else 'legacy-newton',
                'coupled_implicit_drives':self.coupled_solver.metadata() if self.coupled_solver is not None else None,
                'broadphase_variant':self.broadphase_variant,'broadphase_trace':self.trace_broadphase,
                'dynamics_variant':self.dynamics_variant,
                'joint_speed_limits':self.velocity_limiter.metadata() if self.velocity_limiter is not None else None,
                'broadphase_diagnostic_audit':self.broadphase_audit,
                'broadphase_audited_steps':self.broadphase_audit_steps,
                'broadphase_audit_failure':getattr(self,'broadphase_audit_failure',None),
                'trace_region_bytes':self.trace_region_bytes if self.tracing else 0,
                'compact_contacts':self.compact is not None,
                'solver_contact_slots':self.compact.contract['contact_slots'] if self.compact is not None else
                    self.schema['shapes'][str(self.names['contact.dist'])][0],
                'trace_replays':sum(program.replays for program in unique),
                'trace_replays_by_program':{name:program.replays for name,program in programs.items()},
                'trace_captures_by_program':{name:program.captures for name,program in programs.items()},
                'fixed_contact_assembly':self.fixed_contact_assembly,
                'retained_activation_programs':[name for name,program in programs.items() if program.retain_activations],
                'runtime_audit_version':RUNTIME_AUDIT_VERSION,'tensor_index_slice_readback_blocked':True,'view_safe_deallocation':True,
                'python_tensor_lifetimes':True,
                'python_lifetime_releases':sum(getattr(program.module,'python_lifetime_releases',0)+
                    getattr(program.module,'consteval_lifetime_releases',0) for program in unique),
                'logical_operand_dtypes_normalized':True,'select_mask_dtype_normalized':True,
                'broadphase_trace':self.broadphase.trace is not None,'trace_replay_blocking':True,
                'frozen_static_slice_arguments':sum(getattr(program.module,'frozen_slice_index_arguments',0) for program in unique),
                'graphs_sha256':{name:program.graph_sha256 for name,program in programs.items()}}

    def close(self):
        if self.device is not None:
            self.ttnn.synchronize_device(self.device)
            for program in [p for p,_ in getattr(self,'stages',{}).values()]+[
                getattr(self,'broadphase',None),getattr(self,'newton',None),getattr(self,'control',None),
                *getattr(self,'collisions',{}).values(),*getattr(self,'policies',{}).values(),
                *(self.compact.programs.values() if self.compact is not None else [])]:
                if program is not None and program.trace is not None:
                    self.ttnn.release_trace(self.device,program.trace);program.trace=None
            if self.velocity_limiter is not None:
                for program in self.velocity_limiter.programs.values():
                    if program.trace is not None:self.ttnn.release_trace(self.device,program.trace);program.trace=None
            if self.coupled_solver is not None:
                for program in self.coupled_solver.programs.values():
                    if program.trace is not None:self.ttnn.release_trace(self.device,program.trace);program.trace=None
            self.ttnn.close_mesh_device(self.device);self.device=None
        self.lock.close()


def verify(steps):
    if os.environ.get('TT_ISAAC_COUPLED_DRIVES','0')=='1':
        raise ValueError('Coupled endpoint drives need their own connected reference; the legacy implicit integrator is a different force law')
    import mujoco
    report={'component':'connected-world','passed':False,'state':'running','task_success':False,'steps':[],
            'scope':'Connected real-model NPU physics with initial controls; original-policy results are recorded separately','checked_at':now()}
    suffix=('-compact' if os.environ.get('TT_ISAAC_COMPACT_CONTACTS')=='1' else '')+('-trace' if os.environ.get('TT_ISAAC_GRAPH_TRACE')=='1' else '')
    variants=[os.environ.get(key,'default') for key in ('TT_ISAAC_BROADPHASE_VARIANT','TT_ISAAC_DYNAMICS_VARIANT')]
    if any(v not in ('default','flat2d') for v in variants):raise ValueError('Unknown physics variant')
    if variants!=['default','default']:suffix+='-'+('-'.join(variants))
    if os.environ.get('TT_ISAAC_JOINT_SPEED_LIMITS','0')=='1':suffix+='-speedlimits'
    path=DATA/'decplm'/f'component-world{suffix}-metal.json';write_json(path,report)
    world=None;started=time.perf_counter()
    try:
        world=NpuWorld();report['prepare_seconds']=time.perf_counter()-started
        print('WORLD_READY',report['prepare_seconds'],flush=True)
        m=mujoco.MjModel.from_binary_path(str(DATA/'decplm'/'scene-mjx.mjb'));d=mujoco.MjData(m)
        initial=np.load(DATA/'decplm'/'initial.npz')
        for name in ('qpos','qvel','ctrl'):getattr(d,name)[:]=initial[name].astype('float32')
        snapshots=[];loop_started=time.perf_counter()
        for step in range(steps):
            # Independent CPU reference is stepped outside the NPU engine.
            mujoco.mj_step(m,d)
            info=world.step()
            actual=world.read(('time','qpos','qvel','qacc','qfrc_constraint'))
            finite=all(np.isfinite(x).all() for x in actual.values())
            q_error=float(abs(actual['qpos']-d.qpos).max()) if finite else None
            v_error=float(abs(actual['qvel']-d.qvel).max()) if finite else None
            info.update(finite=finite,max_c_qpos_error=q_error,max_c_qvel_error=v_error)
            report['steps'].append(info);write_json(path,report)
            print('STEP',info,flush=True)
            snapshots.append(actual)
            assert finite and q_error<1e-4 and v_error<1e-3,info
        np.savez(DATA/'decplm'/f'connected-world{suffix}.npz',**{name:np.stack([x[name] for x in snapshots]) for name in snapshots[0]})
        report.update(passed=True,state='passed',control_flag_words=world.control_flag_words,
                      physics_cpu_fallback=False,physics_state_on_device=True,program_calls=world.program_calls,
                      loop_seconds=time.perf_counter()-loop_started,**world.runtime_metadata())
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');traceback.print_exc();raise
    finally:
        report.update(checked_at=now(),wall_seconds=time.perf_counter()-started);write_json(path,report)
        if world is not None:world.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=8);args=parser.parse_args()
    if args.steps<1:parser.error('steps must be positive')
    verify(args.steps)
