"""Loaded coupled-solver fixtures inside the complete captured world context.

Recorded NPU input systems are replayed only as numeric diagnostics. This is
not a task trajectory and cannot grant pinch/lift/move success.
"""
import os
import time
import numpy as np
from .storage import DATA,read_json,write_json,now


def run():
    if os.environ.get('TT_ISAAC_COUPLED_DRIVES')!='1' or os.environ.get('TT_ISAAC_GRAPH_TRACE')!='1':
        raise ValueError('Require the complete captured coupled-world configuration')
    from .decplm_world import NpuWorld
    from .generated_runtime import device_only
    import mujoco
    root=DATA/'decplm';directory=root/'coupled-drive';world=None;started=time.perf_counter()
    report={'state':'running','pid':os.getpid(),'passed':False,'task_success':False,'cases':[],
            'scope':'Fixed actual native contact matrices in the full captured model context; no policy trajectory or task success'}
    path=directory/'world-trace.json';write_json(path,report)
    try:
        world=NpuWorld();report['prepare_seconds']=time.perf_counter()-started
        reference=read_json(directory/'reference.json');m=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
        spec=reference['drive_specification'];dofs=np.asarray(world.coupled_solver.contract['dofs'])
        limits=np.asarray(world.coupled_solver.contract['limits_rad_s']);arm=np.asarray(spec['dofs']);maximum=np.asarray(spec['maximum'])
        # Fixture inputs must be persistent before capture, just like the live
        # world's stage output slots. Post-capture uploads can occupy scratch
        # addresses and are correctly rejected by allocation tracking.
        world.release_traces()
        fixture_inputs={}
        for case in reference['cases']:
            with np.load(directory/f'case-{case["case"]}-inputs.npz') as source:
                fixture_inputs[case['case']]={key:world.upload(source[key]) for key in
                    ('mass','smooth','qpos','qvel','ctrl','old_actuator','jac','weight','target','friction')}
        world.ttnn.synchronize_device(world.device)
        world.capture_programs()
        for case in reference['cases']:
            number=case['case'];source=np.load(directory/f'case-{number}-inputs.npz')
            device_values=fixture_inputs[number]
            for field,key in (('qM','mass'),('qfrc_smooth','smooth'),('qpos','qpos'),('qvel','qvel'),
                              ('ctrl','ctrl'),('qfrc_actuator','old_actuator')):
                world.assign(world.names[field],device_values[key])
            jac,weight,target,friction=[device_values[key] for key in ('jac','weight','target','friction')]
            with device_only(world.utils,allow_control_scalars=True):
                iterations=world.coupled_solver.advance(jac,weight,target,friction)
            outputs=[world.ttnn.to_torch(x).numpy().copy() for x in world.coupled_solver.programs['line'].output_slots]
            actual=world.read(('qpos','qvel','qacc','qfrc_actuator','qfrc_constraint'))
            expected=np.load(directory/f'case-{number}-reference.npz')
            matches=all(np.allclose(outputs[i],expected[str(i)],rtol=3e-4,atol=1e-2) for i in (0,1,2,3,6))
            without=world.ttnn.to_torch(world.coupled_solver.programs['prepare'].output_slots[0]).numpy().copy()
            inertial=source['mass'].astype('float64')@actual['qacc']
            residual=inertial-without-outputs[2]-outputs[3]
            balance=float(np.linalg.norm(residual)/max(1.,np.linalg.norm(inertial),np.linalg.norm(without),np.linalg.norm(outputs[2]),np.linalg.norm(outputs[3])))
            torque=float(np.max(abs(actual['qfrc_actuator'][arm])-maximum));speed=float(np.max(abs(actual['qvel'][dofs])-limits))
            qpos=source['qpos'].astype('float64').copy();mujoco.mj_integratePos(m,qpos,actual['qvel'].astype('float64'),m.opt.timestep)
            q_error=float(np.max(abs(actual['qpos']-qpos)))
            entry={'case':number,'iterations':iterations,'arrays_match':matches,
                   'force_balance_relative_residual':balance,'max_torque_excess_Nm':torque,
                   'max_speed_excess_rad_s':speed,'max_independent_position_error':q_error,
                   'passed':matches and balance<1e-4 and torque<1e-5 and speed<5e-6 and q_error<1e-5}
            report['cases'].append(entry);write_json(path,report);print('LOADED_WORLD_COUPLED_TRACE',entry,flush=True)
            if not entry['passed']:raise AssertionError(entry)
        report.update(state='checked',passed=True,runtime=world.runtime_metadata(),physics_cpu_fallback=False)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        write_json(path,{**report,'checked_at':now(),'wall_seconds':time.perf_counter()-started})
        if world is not None:world.close()


if __name__=='__main__':run()
