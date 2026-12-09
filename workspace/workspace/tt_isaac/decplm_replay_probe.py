"""Check all-model trace interactions without advancing a task trajectory.

Alternates actual saved geometry with a reference pose, replays every prepared
program between checks, and compares every broadphase bit to independent AABBs.
This is a numerical diagnostic, never pinch/lift/move evidence.
"""
import argparse
import os
import re
import numpy as np
from .storage import DATA,read_json,write_json,now


class BroadphaseOracle:
    """Read-only independent AABBs; never supplies physics/dispatch outputs."""
    def __init__(self,root):
        import mujoco
        schema=read_json(root/'runtime/schema.json');initial=np.load(root/'runtime/initial.npz')
        all_pairs=initial[str(schema['names']['contact.geom'])]
        pairs=np.concatenate([all_pairs[g['contact_start']:g['contact_stop']:g['slots_per_pair']] for g in schema['groups']])
        self.first,self.second=pairs.T
        self.starts=np.r_[0,np.cumsum([g['pair_count'] for g in schema['groups']])[:-1]]
        model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
        self.bounds=model.geom_aabb.copy();self.plane=model.geom_type==0;self.bounds[self.plane]=0
        self.margin=schema['margin']

    def evaluate(self,position,rotation):
        bounds=self.bounds;first,second=self.first,self.second
        center=position+np.einsum('nij,nj->ni',rotation,bounds[:,:3])
        extent=np.einsum('nij,nj->ni',abs(rotation),bounds[:,3:])
        gap=abs(center[first]-center[second])-extent[first]-extent[second]
        possible=(gap<=self.margin).all(1)
        normal=rotation[first,:,2]
        plane_gap=((center[second]-position[first])*normal).sum(1)-(extent[second]*abs(normal)).sum(1)
        possible=np.where(self.plane[first],plane_gap<=self.margin,possible)
        return possible,np.add.reduceat(possible.astype(int),self.starts)>0


def expected_flags(root,position,rotation):
    return BroadphaseOracle(root).evaluate(position,rotation)


def run(run_id,cycles,kinematic_inputs=False,retain_broadphase=False):
    os.environ.update(TT_ISAAC_GRAPH_TRACE='1',TT_ISAAC_COMPACT_CONTACTS='1',TT_METAL_TRACE_ALLOC_TRACKING='1',
                      TT_ISAAC_TRACE_BROADPHASE='1')
    from .decplm_world import NpuWorld
    from .generated_runtime import device_only
    root=DATA/'decplm';saved=np.load(root/'rollouts'/run_id/'error-state.npz');initial=np.load(root/'broadphase/case-0.npz')
    poses=[(saved['geom_xpos'],saved['geom_xmat']),(initial['position'],initial['rotation'])]
    references=[expected_flags(root,*pose) for pose in poses]
    qpositions=[saved['qpos'],np.load(root/'initial.npz')['qpos']]
    report={'passed':False,'scope':'All-program trace interaction diagnostic; no physical trajectory or task success',
            'task_success':False,'source_run':run_id,'kinematic_inputs':kinematic_inputs,
            'broadphase_variant':os.environ.get('TT_ISAAC_BROADPHASE_VARIANT','default'),
            'retain_broadphase':retain_broadphase,'cases':[]};world=None
    try:
        world=NpuWorld();tt=world.ttnn
        world.release_traces()
        world.broadphase.module.ttnn.retain_activations=retain_broadphase
        world.broadphase.retain_activations=retain_broadphase
        world.capture_programs()
        for cycle in range(cycles):
            for program in world.trace_programs:
                if program is world.broadphase:continue
                with device_only(world.utils):tt.execute_trace(world.device,program.trace,cq_id=0,blocking=True)
            choice=cycle%len(poses);program=world.broadphase
            if kinematic_inputs:
                host=tt.from_torch(world.torch.from_numpy(qpositions[choice].astype('float32')),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT)
                tt.copy_host_to_device_tensor(host,world.get('qpos'))
                with device_only(world.utils):
                    world.stage('kinematics')
                    program([world.get('geom_xpos'),world.get('geom_xmat')])
            else:
                for i,value in enumerate(poses[choice]):program.host_input(i,value,world.torch)
                with device_only(world.utils):tt.execute_trace(world.device,program.trace,cq_id=0,blocking=True)
            actual=[tt.to_torch(x).numpy().reshape(-1) for x in program.output_slots]
            errors=[np.flatnonzero(value!=expected).tolist() for value,expected in zip(actual,references[choice])]
            case={'cycle':cycle,'pose':choice,'bad_pairs':errors[0],'bad_groups':errors[1]};report['cases'].append(case)
            if any(errors):
                with device_only(world.utils):program._run_into_slots()
                eager=[tt.to_torch(x).numpy().reshape(-1) for x in program.output_slots]
                case['eager_bad_pairs']=np.flatnonzero(eager[0]!=references[choice][0]).tolist()
                case['eager_bad_groups']=np.flatnonzero(eager[1]!=references[choice][1]).tolist()
                print('MISMATCH',case,flush=True);break
            if cycle%10==0:print('EXACT',cycle,flush=True)
        else:report['passed']=True
    finally:
        if world is not None:report['runtime']=world.runtime_metadata();world.close()
        suffix='-kinematic' if kinematic_inputs else ''
        if retain_broadphase:suffix+='-retained'
        if report['broadphase_variant']!='default':suffix+='-'+report['broadphase_variant']
        write_json(root/f'broadphase/all-program-replay{suffix}-probe.json',{**report,'checked_at':now()})
    if not report['passed']:raise AssertionError(report['cases'][-1])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='policy-d1a8218a13c84448');parser.add_argument('--cycles',type=int,default=100)
    parser.add_argument('--kinematic-inputs',action='store_true')
    parser.add_argument('--retain-broadphase',action='store_true',help='Diagnostic: retain Python activations until graph return')
    args=parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',args.run) or not 1<=args.cycles<=1000:parser.error('Invalid diagnostic parameters')
    run(args.run,args.cycles,args.kinematic_inputs,args.retain_broadphase)
