"""Private FP64 state to complete nominal articulated quantities on device.

Reuses validated original-equation batch graphs; their preliminary FP32 inverse
acceleration is replaced by the verified-form FP64 triangular mass solve.
"""
import numpy as np
from .storage import ROOT,DATA,read_json
from .decplm_world import Program
from .mujoco_batch_kinematics_runtime import DeviceBatchKinematics
from .mujoco_batch_mass_solve_runtime import DeviceBatchMassSolve
from .mujoco_precision_kinematics import OUTPUTS
from .mujoco_batch16_actuation_runtime import DeviceBatchActuation


class BatchDynamics:
    def __init__(self,device,utils,private_state,parameters):
        import torch,ttnn
        self.tt,self.device,self.utils,self.private=ttnn,device,utils,private_state
        if tuple(private_state.shape)!=(16,224):raise ValueError('Sixteen complete private FP64 states required')
        root=DATA/'decplm';self.names=read_json(root/'runtime/schema.json')['names']
        self.contract=read_json(root/'parameterized-core/batch16-opt-v1/contract.json')
        from .mujoco_g29_status import closed
        proof=read_json(root/'parameterized-core/batch16-opt-v1/prepare.json');assert proof['passed'] and closed(proof['sources_sha256']) and closed(proof['outputs_sha256'])
        self.parameters={k:self.upload(np.stack([v]*16)) for k,v in parameters.items()}
        self.programs={s['name']:Program(root/'parameterized-core/batch16-opt-v1'/s['name']/'codegen/graph_0',utils) for s in self.contract['stages'] if not s.get('device_kernel')}
        with np.load(root/'mujoco-adaptive/precision-kinematics-v1/metadata.npz') as a:self.fk=DeviceBatchKinematics(device,utils,a['real'],a['integer'],private_state)
        with np.load(root/'mujoco-adaptive/batch-dynamics-v1/actuation-metadata.npz') as a:self.actuation=DeviceBatchActuation(device,utils,a['real'],a['flags'],16)
        self.mass=DeviceBatchMassSolve(device,utils,16);self.velocity=self.upload(np.zeros((16,64),dtype='float32'));self.state={}

    def upload(self,v):
        import torch
        return self.tt.from_torch(torch.from_numpy(v.copy()),dtype=self.tt.float32,layout=self.tt.ROW_MAJOR_LAYOUT,device=self.device)

    def read_velocity(self):
        tt=self.tt;cores=tt.CoreRangeSet([tt.CoreRange(c,c) for c in self.fk.cores]);tensors=[self.private,self.velocity];args=tt.RuntimeArgs()
        for e,c in enumerate(self.fk.cores):args[c.x][c.y]=[*[t.buffer_address() for t in tensors],e]
        accessors=[v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel=tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_batch_state_velocity_reader.cpp'),core_ranges=cores,compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb=tt.CBDescriptor(total_size=4096,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        return tt.slice(self.velocity,[0,0],[16,54],[1,1])

    def __call__(self,ctrl,qfrc_applied,xfrc_applied):
        names=self.names;state={names[k]:v for k,v in zip(('ctrl','qfrc_applied','xfrc_applied'),(ctrl,qfrc_applied,xfrc_applied),strict=True)}
        state[names['qvel']]=self.read_velocity()
        state.update({names[name]:v for (name,_),v in zip(OUTPUTS,self.fk(),strict=True)})
        for info in self.contract['stages']:
            name=info['name']
            if name=='kinematics':continue
            if name=='fwd_actuation':
                force,generalized=self.actuation(*[state[names[k]] for k in ('ctrl','actuator_length','actuator_velocity','actuator_moment')])
                state[names['actuator_force']]=force;state[names['qfrc_actuator']]=generalized;continue
            args=[self.parameters[i['parameter']] if 'parameter' in i else state[i['data_leaf']] for i in info['inputs']]
            out=self.programs[name](args);state.update(zip(info['output_leaves'],out,strict=True))
        state[names['qacc_smooth']]=self.mass(state[names['qLD']],state[names['qfrc_smooth']]);self.state=state
        return {k:state[i] for k,i in names.items() if i in state}
