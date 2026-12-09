"""Native fixed-layout assembly at actual task geometry across contact patterns.

Checks every original contact slot against the native narrowphase output buffers
and inactive defaults. No task integration or success is inferred from this test.
"""
import argparse
import os
import re
import time
import numpy as np
from .storage import DATA,read_json,write_json,now


def run(source_run,training=False):
    os.environ.update(TT_ISAAC_GRAPH_TRACE='1',TT_ISAAC_COMPACT_CONTACTS='1',
                      TT_METAL_TRACE_ALLOC_TRACKING='1',TT_ISAAC_TRACE_BROADPHASE='0',
                      TT_ISAAC_FIXED_CONTACT_ASSEMBLY='1')
    from .decplm_world import NpuWorld
    from .generated_runtime import device_only
    from .decplm_replay_probe import expected_flags
    root=DATA/'decplm';source=root/('training' if training else 'rollouts')/source_run/'error-state.npz'
    report={'component':'fixed-contact-assembly','source_run':source_run,'passed':False,'task_success':False,'state':'running','cases':[],
            'scope':'Native slot/default assembly and capture-count diagnostic at actual saved geometry; no task integration or success'}
    world=None;started=time.perf_counter()
    try:
        saved=np.load(source);expected=expected_flags(root,saved['geom_xpos'],saved['geom_xmat'])[1]
        world=NpuWorld();tt=world.ttnn
        defaults=[tt.to_torch(value).numpy().copy() for value in world.default_full]
        for name in ('geom_xpos','geom_xmat'):world.assign(world.names[name],world.upload(saved[name]))
        supported={group['id']:index for index,group in enumerate(world.groups) if group['id'] in world.collisions}
        if any(flag and group['id'] not in supported for group,flag in zip(world.groups,expected)):
            raise ValueError('Actual geometry still needs another native narrowphase')
        before={name:program.captures for name,program in world.collisions.items()}
        patterns=[('none',[]),('actual',np.flatnonzero(expected).tolist()),('all_supported',list(supported.values()))]
        patterns.extend((name,[index]) for name,index in supported.items())
        patterns.extend([('alternating_a',list(supported.values())[::2]),('alternating_b',list(supported.values())[1::2]),
                         ('none_again',[]),('actual_again',np.flatnonzero(expected).tolist())])
        for label,indices in patterns:
            flags=[int(i in indices) for i in range(len(world.groups))]
            with device_only(world.utils):active=world.assemble_contacts(flags)
            expected_arrays=[value.copy() for value in defaults]
            for group in world.groups:
                if group['id'] not in active:continue
                begin,end=group['contact_start'],group['contact_stop']
                for target,tensor in zip(expected_arrays,world.collisions[group['id']].output_slots):
                    target[begin:end]=tt.to_torch(tensor).numpy()
            errors=[]
            for name,expected_array in zip(('contact.dist','contact.pos','contact.frame'),expected_arrays):
                actual=world.read((name,))[name]
                np.testing.assert_array_equal(actual,expected_array,err_msg=label+' '+name)
                errors.append(float(abs(actual-expected_array).max()))
            assert before=={name:program.captures for name,program in world.collisions.items()},'Unexpected recapture'
            case={'pattern':label,'active_groups':active,'max_errors':errors,'all_original_slots_exact':True,
                  'dynamic_cpu_readback_blocked_during_assembly':True}
            report['cases'].append(case);print('EXACT',label,active,flush=True)
        report.update(passed=True,state='passed',runtime=world.runtime_metadata(),captures_unchanged=True,
                      original_contact_slots=len(defaults[0]),layout_segments=len(world.assembly_segments))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        write_json(root/'component-fixed-assembly-metal.json',{**report,'checked_at':now(),'wall_seconds':time.perf_counter()-started})
        if world is not None:world.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    parser.add_argument('--training',action='store_true');args=parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',args.run):parser.error('Invalid actual source run')
    run(args.run,args.training)
