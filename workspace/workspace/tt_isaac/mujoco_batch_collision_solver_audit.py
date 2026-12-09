"""Independent original C geometry/contact and full MJX solver bridge audit."""
import ctypes
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .decplm_replay_probe import BroadphaseOracle
from .mujoco_cbox_layout import expanded_layout


def audit():
    import jax
    import mujoco
    from .mujoco_allrows_solver_device import build
    assert mujoco.__version__=='3.3.2'
    root=DATA/'decplm/mujoco-adaptive';folder=root/'batch-collision-solver-v1';path=folder/'audit.json'
    if path.exists():raise FileExistsError('Preserve independent bridge audit')
    n=read_json(folder/'native.json');assert n['passed'] and n['state']=='checked' and n['physics_cpu_fallback'] is False and closed(n['sources_sha256'])
    expected=[(f'normal-{s}',[(s+e)%18 for e in range(4)],None) for s in range(0,18,4)]+[('forced-one',[0,1,2,3],[0,1,0,0]),('forced-all',[0,1,2,3],[1,1,1,1])]
    assert [(r['name'],r['cases'],r['force_full']) for r in n['scenarios']]==expected
    full=root/'allrows-solver-v2';contract=read_json(full/'contract.json');reference=read_json(full/'reference.json')
    programs=build();make=jax.jit(programs['constraints'][0],backend='cpu',compiler_options={'xla_disable_hlo_passes':'constant_folding'});newton=jax.jit(programs['newton'][0],backend='cpu');friction=programs['newton'][1][4]
    original=read_json(DATA/'decplm/runtime/schema.json');schema,indices,*_=expanded_layout(original)
    with np.load(DATA/'decplm/runtime/initial.npz') as a:geom=a[str(original['names']['contact.geom'])][indices].copy()
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));model.geom_size[:]=model.geom_size.astype('float32').astype('float64');d=mujoco.MjData(model)
    oracle=ctypes.CDLL(str(root/'cad-additional-v1/oracle.so')).cad_oracle;ptr=ctypes.POINTER(ctypes.c_double);oracle.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ptr];oracle.restype=ctypes.c_int
    broadphase=BroadphaseOracle(DATA/'decplm');sources={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json'),str(Path(__file__)):digest(__file__)}
    report=dict(state='running',passed=False,scenarios=[],complete_batched_physics_verified=False,cpu_speedup_verified=False);contacts=preserved=full_solves=0;normal=None
    try:
        for row in n['scenarios']:
            p=folder/row['file'];assert row['passed'] and digest(p)==row['output_sha256'];sources[str(p)]=digest(p)
            with np.load(p) as a:v={k:a[k].copy() for k in a.files}
            assert v['0'].shape==(4,54) and v['1'].shape==(4,37521) and v['2'].shape==(4,54)
            for k in range(6):assert np.isfinite(v[str(k)]).all()
            np.testing.assert_array_equal(v['3'],1);np.testing.assert_array_equal(v['iterations'],row['iterations']);assert ((v['iterations']>=1)&(v['iterations']<=50)).all()
            errors=[];budgets=[]
            for e,case in enumerate(row['cases']):
                with np.load(full/f'case-{case}-constraint-inputs.npz') as a:
                    inputs=[a[str(i)].copy() for i in contract['input_leaves'][:4]]
                for k in range(4):np.testing.assert_array_equal(v['input_'+str(k)][e],inputs[k])
                with np.load(full/f'case-{case}-newton-inputs.npz') as a:
                    for k in range(4):np.testing.assert_array_equal(v['core_'+str(k)][e],a[str(k)])
                d.qpos[:]=inputs[0];mujoco.mj_kinematics(model,d)
                np.testing.assert_allclose(v['position'][e],d.geom_xpos,rtol=1e-6,atol=2e-7);np.testing.assert_allclose(v['rotation'][e].reshape(-1,9),d.geom_xmat,rtol=1e-6,atol=2e-7)
                _,flags=broadphase.evaluate(v['position'][e],v['rotation'][e]);np.testing.assert_array_equal(v['groups'][e],flags)
                wanted=[np.ones(12495,dtype='float32'),np.zeros((12495,3),dtype='float32'),np.broadcast_to(np.eye(3,dtype='float32'),(12495,3,3)).copy()]
                d.geom_xpos[:]=v['position'][e];d.geom_xmat[:]=v['rotation'][e].reshape(-1,9)
                for g,flag in zip(schema['groups'],flags,strict=True):
                    if not flag:continue
                    slots=g['slots_per_pair']
                    for start in range(g['contact_start'],g['contact_stop'],slots):
                        first,second=geom[start];out=np.full((50,13),np.nan);count=oracle(model._address,d._address,int(first),int(second),out.ctypes.data_as(ptr));assert 0<=count<=slots;contacts+=count
                        if count:wanted[0][start:start+count]=out[:count,0];wanted[1][start:start+count]=out[:count,1:4];wanted[2][start:start+count]=out[:count,4:].reshape(count,3,3)
                for k in range(3):np.testing.assert_allclose(v['input_'+str(k+4)][e],wanted[k],rtol=1e-6,atol=2e-7)
                mask=bool(np.count_nonzero(v['input_4'][e]<0)>64 or (row['force_full'] and row['force_full'][e]));assert bool(v['full_mask'][e])==mask==row['full_mask'][e];full_solves+=mask
                constraints=make(*[v['input_'+str(k)][e] for k in range(7)]);args=[v['core_'+str(k)][e] for k in range(4)]+[friction,*constraints]
                for iteration in range(50):
                    out=newton(*args);args[0]=out[0]
                    if bool(out[3]):break
                assert bool(out[3])
                for k in range(3):np.testing.assert_allclose(v[str(k)][e],np.asarray(out[k]),rtol=1e-4,atol=1e-2)
                errors.append(float(abs(v['0'][e]-np.asarray(out[0])).max()))
                with np.load(full/f'case-{case}-newton-reference.npz') as a:error=float(abs(v['0'][e]-a['0']).max())
                budget=(error+reference['cases'][case]['max_c_qacc_error'])*.005;assert budget<1e-3;budgets.append(budget)
                if row['name']=='forced-one' and not mask:
                    for k in range(6):np.testing.assert_array_equal(v[str(k)][e],normal[str(k)][e])
                    preserved+=1
            if row['name']=='normal-0':normal=v
            report['scenarios'].append(dict(name=row['name'],passed=True,acceleration_errors=errors,conservative_velocity_bounds=budgets));print('BATCH_COLLISION_SOLVER_AUDIT',row['name'],errors,flush=True)
        assert n['full_replays']==full_solves==5 and n['compact_replays']==6 and preserved==3
        report.update(state='checked',passed=True,sources_sha256=sources,environments=28,distinct_original_states=18,contact_slots=12495,constraint_rows=37521,contacts=contacts,full_solves=full_solves,unaffected_lane_checks=preserved,independent_original_c_contacts_verified=True,independent_full_solver_verified=True,original_c_budget_preserved=True,scope='Private pose to actual FK/collision/constraints/mixed solver; articulated dynamics inputs remain original fixtures')
    except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_COLLISION_SOLVER_AUDIT_PASS',report['environments'],contacts,flush=True)

if __name__=='__main__':audit()
