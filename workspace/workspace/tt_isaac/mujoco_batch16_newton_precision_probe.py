"""CPU-only Newton precision probes at identical recorded NPU constraint inputs."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_implicit import effective


def main():
    import jax,mujoco
    jax.config.update('jax_enable_x64',True)
    from mujoco import mjx
    from .mujoco_newton_split import programs
    assert mujoco.__version__=='3.3.2'
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-control-stage-v2';path=folder/'precision-probe.json';n=read_json(folder/'native.json');reference=root/'batch16-control-stage-v1'
    if path.exists():raise FileExistsError('Preserve precision probe')
    assert n['passed'] and closed(n['sources_sha256'])
    sources={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(Path(__file__)):digest(__file__)}
    for name in ('mujoco_newton_split.py','jax_newton.py','jax_contact_solver.py','mujoco_precision_implicit.py'):
        p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
    model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')));linear,search=programs(model);linear=jax.jit(linear,backend='cpu');search=jax.jit(search,backend='cpu')
    with np.load(root/'precision-implicit-v1/metadata.npz') as z:metadata=z['real'].copy()
    report=dict(passed=False,state='running',sources_sha256=sources,records=[],trajectory_accuracy_verified=False,physics_cpu_fallback=False)
    try:
        for row in n['records']:
            p=folder/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
            with np.load(p) as z:v={k:z[k].copy() for k in z.files}
            p=reference/f"case-{row['step']}.npz";sources[str(p)]=digest(p)
            with np.load(p) as z:c={k:z[k].copy() for k in z.files}
            output={}
            for lane in range(16):
                values=[v[k][lane].astype('float64') for k in ('field_qacc_smooth','field_qM','field_qfrc_smooth','field_qacc_smooth','friction','efc_J','efc_D','efc_aref')]
                inputs=[x.copy() for x in values];original=inputs[0].copy();iterations=0
                for iteration in range(50):
                    matrix,gradient=[np.asarray(x) for x in linear(*inputs)]
                    symmetric=(matrix+matrix.T)*.5;factor=np.linalg.cholesky(symmetric);direction=-np.linalg.solve(factor.T,np.linalg.solve(factor,gradient))
                    result=[np.asarray(x) for x in search(direction,*inputs)];assert result[0].dtype==np.float64
                    inputs[0]=result[0];iterations=iteration+1
                    if result[3]:break
                else:raise RuntimeError(f'Original 50-iteration bound exceeded at {row["step"]}/{lane}')
                model_inputs={k:v['field_'+k][lane].astype('float64') for k in ('qM','actuator_moment','qfrc_smooth')}
                def acceleration(reaction):
                    matrix,rhs=effective(dict(**model_inputs,qfrc_constraint=reaction),metadata);return np.linalg.solve(matrix,rhs)
                expected=c['c_implicit_acceleration'][lane];native=v['implicit_raw'][lane,:54]
                reaction_only=v['efc_J'][lane].astype('float64').T@v['compact_force'][lane].astype('float64')
                # Re-evaluate the same final acceleration with FP64 cone/force arithmetic.
                final=[np.asarray(x) for x in search(np.zeros(54),v['solved_0'][lane].astype('float64'),*values[1:])]
                candidates={'native':native,'native_force_double_reaction':acceleration(reaction_only),'native_acceleration_double_force':acceleration(final[2]),'double_newton':acceleration(result[2]),'double_newton_rounded_reaction':acceleration(result[2].astype('float32'))}
                errors={k:float(abs((a-expected)*.005).max()) for k,a in candidates.items()}
                record=dict(step=row['step'],lane=lane,iterations=iterations,native_iterations=int(v['iterations'][lane]),velocity_errors=errors,reaction_error_native=float(abs(v['solved_2'][lane]-c['c_qfrc_constraint'][lane]).max()),reaction_error_double=float(abs(result[2]-c['c_qfrc_constraint'][lane]).max()),gradient_norm=float(result[5]));report['records'].append(record)
                output[f'acceleration-{lane}']=result[0];output[f'force-{lane}']=result[1];output[f'reaction-{lane}']=result[2]
            p=folder/f"precision-{row['step']}.npz";np.savez_compressed(p,**output);sources[str(p)]=digest(p);write_json(path,report)
            print('NEWTON_PRECISION_STEP',row['step'],[r for r in report['records'] if r['step']==row['step'] and r['lane'] in (2,6)],flush=True)
        report.update(passed=True,state='checked',environments=80,scope='CPU diagnostic probes only; same NPU input arrays, unchanged iteration bounds/cone equations. No results feed production physics and no trajectory accuracy credit.')
    except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
