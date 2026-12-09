"""Device-only coupled implicit-drive runtime, gated by actual native tests.

NpuWorld selects this backend after native graph, independent connected-world
and loaded trace gates. Code generation alone does not approve a task launch.
"""
import hashlib
from pathlib import Path

import numpy as np

from .storage import read_json
from .jax_coupled_drive import POLICY


class CoupledDriveSystem:
    def __init__(self,world,program_class):
        self.world=world;self.directory=world.directory/'coupled-drive'
        self.contract=read_json(self.directory/'contract.json',{})
        validation=read_json(self.directory/'native.json',{})
        if not validation.get('passed') or validation.get('policy')!=POLICY or self.contract.get('policy')!=POLICY:
            raise ValueError('Coupled contact/drive/speed graphs need actual-model native validation')
        digest=hashlib.sha256((world.directory/'scene-mjx.mjb').read_bytes()).hexdigest()
        if validation.get('model_sha256')!=digest or self.contract.get('model_sha256')!=digest:
            raise ValueError('Coupled native model contract changed')
        for name,recorded in self.contract['source_sha256'].items():
            if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()!=recorded:
                raise ValueError('Coupled source needs native revalidation: '+name)
        if world.compact is None:raise ValueError('Coupled drive graphs require the original compact contact layout')
        self.programs={}
        for name in self.contract['programs']:
            graph=self.directory/name/'codegen/graph_0'
            if hashlib.sha256((graph/'main.py').read_bytes()).hexdigest()!=validation['graphs_sha256'].get(name):
                raise ValueError('Coupled native graph changed: '+name)
            self.programs[name]=program_class(graph,world.utils)
        self.nv=world.schema['shapes'][str(world.names['qvel'])][0]
        self.zero=world.upload(np.zeros(self.nv,dtype='float32'))
        self.warm_mass=world.upload(np.eye(self.nv,dtype='float32'))
        self.warm_intercept=world.upload(np.zeros(12,dtype='float32'))
        rows=world.compact.contract['constraint_rows']
        self.warm_jac=world.upload(np.zeros((rows,self.nv),dtype='float32'))
        self.warm_weight=world.upload(np.ones(rows,dtype='float32'))
        self.warm_target=world.upload(np.zeros(rows,dtype='float32'))
        self.steps=0;self.outer_iterations=0;self.projection_iterations=0;self.maximum_projection_iterations=0

    def jobs(self):
        world=self.world
        common=[self.warm_mass,self.zero,self.zero,self.warm_intercept,world.compact.friction,
                self.warm_jac,self.warm_weight,self.warm_target,self.zero]
        arguments=[self.zero,*common]
        return [(self.programs['prepare'],[self.warm_mass,self.zero,world.get('qpos'),self.zero,world.get('ctrl')]),
                (self.programs['proposal'],[arguments[i] for i in self.contract['input_selection']['proposal']]),
                (self.programs['line'],[self.zero,self.zero,*common]),
                (self.programs['project_initial'],[self.zero]),
                (self.programs['project_step'],[self.zero,self.warm_mass,self.zero,self.zero]),
                (self.programs['advance'],[world.get('time'),world.get('qpos'),self.zero,self.zero,self.zero,self.zero,self.zero])]

    def advance(self,jac,weight,target,friction):
        world=self.world;programs=self.programs
        without,intercept,free=programs['prepare']([world.get(name) for name in ('qM','qfrc_smooth','qpos','qvel','ctrl')])
        world.program_calls+=1
        common=[world.get('qM'),without,free,intercept,friction,jac,weight,target,world.get('qvel')]
        acceleration=self.zero
        for outer in range(50):
            arguments=[acceleration,*common]
            proposed,metric=programs['proposal']([arguments[i] for i in self.contract['input_selection']['proposal']])
            projected,active=programs['project_initial']([proposed]);world.program_calls+=2
            for inner in range(256):
                projected,active,done,_=programs['project_step']([proposed,metric,projected,active])
                world.program_calls+=1;self.projection_iterations+=1
                if world.utils.get_scalar_from_tensor(done):break
            else:raise RuntimeError('Native coupled speed-constrained Newton subproblem did not converge')
            self.maximum_projection_iterations=max(self.maximum_projection_iterations,inner+1)
            outputs=programs['line']([acceleration,projected,*common]);world.program_calls+=1
            acceleration=outputs[0]
            if world.utils.get_scalar_from_tensor(outputs[4]):break
        else:raise RuntimeError('Native coupled contact/drive/speed forces did not balance in50 iterations')
        expanded=world.compact.programs['expand']([outputs[1]])[0];world.program_calls+=1
        world.assign(world.names['efc_force'],expanded)
        advanced=programs['advance']([world.get('time'),world.get('qpos'),world.get('qvel'),acceleration,
                                      world.get('qfrc_actuator'),outputs[2],outputs[3]])
        world.program_calls+=1
        for name,value in zip(self.contract['advance_outputs'],advanced):world.assign(world.names[name],value)
        self.steps+=1;self.outer_iterations+=outer+1
        return outer+1

    def metadata(self):
        return {'policy':POLICY,'steps':self.steps,'newton_iterations':self.outer_iterations,
                'projection_iterations':self.projection_iterations,'maximum_projection_iterations':self.maximum_projection_iterations,
                'implicit_endpoint_motor_force_bounded':True,'contacts_drives_and_speed_constraints_solved_together':True,
                'source_joint_speed_limits_rad_s':self.contract['limits_rad_s'],
                'physx_tgs_equivalence':False,'physics_cpu_fallback':False}
